"""RAG question-answering workflow using ChromaDB retrieval and Groq LLM."""

from pathlib import Path
from typing import Any, Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from src import config
from src.config import CHROMA_COLLECTION_NAME, CHROMA_DIR, GROQ_API_KEY, GROQ_MODEL
from src.logging_utils import get_logger
from src.vector_store import similarity_search

_logger = get_logger("opspilot.rag_chain")

NO_CONTEXT_MESSAGE = (
    "The uploaded documents do not contain enough information to answer this question."
)
_PLACEHOLDER_API_KEY = "your_groq_api_key_here"
_DEFAULT_GROQ_MAX_RETRIES = 2

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are OpsPilot AI, an IT support assistant. "
            "Answer the user's question using ONLY the provided context. "
            "If the context does not contain enough information to answer the question, "
            f"respond clearly with: \"{NO_CONTEXT_MESSAGE}\" "
            "Do not guess or invent facts outside the context. "
            "Mention the supporting source file names (and page numbers if available).",
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion:\n{question}",
        ),
    ]
)


def _extract_http_status(exc: Exception) -> int | None:
    """Return a valid HTTP status code from provider or HTTP client exceptions."""
    for candidate in (
        getattr(exc, "status_code", None),
        getattr(exc, "status", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    ):
        if (
            isinstance(candidate, int)
            and not isinstance(candidate, bool)
            and 100 <= candidate <= 599
        ):
            return candidate
    return None


def _format_groq_error(
    exc: Exception,
    fallback: str = "Groq AI service failed to respond. Please try again.",
) -> str:
    """Map Groq/LLM provider errors to safe user-facing messages without leaking details."""
    status = _extract_http_status(exc)
    error_name = type(exc).__name__.strip().lower()
    raw_code = str(getattr(exc, "code", "") or "").strip().lower()
    raw_message = str(getattr(exc, "message", None) or exc or "").strip().lower()

    if (
        status == 429
        or raw_code in {"rate_limit_exceeded", "tokens_per_minute_limit_exceeded"}
        or error_name == "ratelimiterror"
        or "rate limit" in raw_message
        or "rate_limit" in raw_message
        or "too many requests" in raw_message
    ):
        return "Groq API rate limit reached. Please wait a moment and try again."

    if (
        status in {401, 403}
        or raw_code in {"invalid_api_key", "unauthorized", "permission_denied"}
        or error_name in {"authenticationerror", "permissiondeniederror"}
        or any(
            term in raw_message
            for term in (
                "invalid api key",
                "invalid_api_key",
                "incorrect api key",
                "expired api key",
                "authentication failed",
                "unauthorized",
                "forbidden",
            )
        )
    ):
        return "Groq API authentication failed. Please check your GROQ_API_KEY configuration."

    if (
        isinstance(exc, TimeoutError)
        or status in {408, 504}
        or error_name in {"apitimeouterror", "timeouterror", "readtimeout", "connecttimeout"}
        or "timed out" in raw_message
        or "timeout" in raw_message
    ):
        return "The Groq AI request timed out. Please try again shortly."

    if (
        isinstance(exc, ConnectionError)
        or error_name in {"apiconnectionerror", "connecterror", "connectionerror"}
        or any(
            term in raw_message
            for term in (
                "connection error",
                "connection refused",
                "failed to resolve",
                "name resolution",
                "network",
                "unreachable",
            )
        )
    ):
        return "Unable to reach the Groq AI service right now. Please try again shortly."

    if (
        (status is not None and status >= 500)
        or error_name in {"internalservererror", "serviceunavailableerror"}
        or any(
            term in raw_message
            for term in (
                "service unavailable",
                "bad gateway",
                "internal server error",
                "overloaded",
                "temporarily unavailable",
                "unavailable",
            )
        )
    ):
        return "Groq API unavailable: the service is temporarily unavailable. Please try again in a moment."

    if (
        status == 404
        or raw_code == "model_not_found"
        or any(
            term in raw_message
            for term in ("model_not_found", "does not exist", "invalid model")
        )
    ):
        return "The configured Groq model is unavailable or invalid. Please check GROQ_MODEL."

    return fallback


def get_llm(
    model_name: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.0,
) -> ChatGroq:
    """Initialize the configured Groq chat model from env variables or Streamlit secrets."""
    resolved_key = (
        api_key
        if api_key is not None
        else config.get_config_value("GROQ_API_KEY", GROQ_API_KEY)
    ).strip()
    if not resolved_key or resolved_key == _PLACEHOLDER_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. Please set a valid key in .streamlit/secrets.toml or .env."
        )

    resolved_model = (
        model_name
        if model_name is not None
        else config.get_config_value("GROQ_MODEL", GROQ_MODEL)
    ).strip()
    if not resolved_model:
        raise ValueError("Groq model name cannot be empty.")

    try:
        return ChatGroq(
            model_name=resolved_model,
            groq_api_key=resolved_key,
            temperature=temperature,
            timeout=config.GROQ_TIMEOUT_SECONDS,
            max_retries=_DEFAULT_GROQ_MAX_RETRIES,
        )
    except Exception as exc:
        _logger.error("Failed to initialize Groq model '%s': %s", resolved_model, exc)
        raise RuntimeError(
            _format_groq_error(
                exc,
                fallback="Unable to initialize the Groq AI model right now. Please try again.",
            )
        ) from exc


def format_context(documents: Sequence[Document]) -> str:
    """Format retrieved Document chunks with source and page headers for prompting."""
    blocks: list[str] = []
    for doc in documents:
        content = (doc.page_content or "").strip()
        if not content:
            continue

        metadata = doc.metadata or {}
        source = metadata.get("source", "Unknown")
        page = metadata.get("page")
        header = f"[Source: {source}, Page {page}]" if page is not None else f"[Source: {source}]"
        blocks.append(f"{header}\n{content}")

    return "\n\n---\n\n".join(blocks)


def extract_sources(documents: Sequence[Document]) -> list[dict[str, Any]]:
    """Extract unique, ordered source metadata entries from retrieved Documents."""
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, Any]] = set()

    for doc in documents:
        metadata = doc.metadata or {}
        source_name = str(metadata.get("source", "Unknown"))
        page = metadata.get("page")
        key = (source_name, page)
        if key in seen:
            continue
        seen.add(key)

        entry: dict[str, Any] = {"source": source_name}
        if page is not None:
            entry["page"] = page
        if metadata.get("file_type") is not None:
            entry["file_type"] = metadata["file_type"]
        sources.append(entry)

    return sources


def _extract_response_text(response: Any) -> str:
    """Extract plain text from a LangChain chat model response."""
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part).strip()
    return str(content or "").strip()


def answer_question(
    question: str,
    k: int = 4,
    vector_store: Chroma | None = None,
    llm: BaseChatModel | None = None,
    persist_directory: str | Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    workspace_id: str | None = None,
    require_workspace: bool = False,
) -> dict[str, Any]:
    """Retrieve relevant chunks from ChromaDB and generate a grounded answer via Groq."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if require_workspace and (not isinstance(workspace_id, str) or not workspace_id.strip()):
        raise ValueError("Workspace ID is required for workspace-scoped retrieval.")
    if workspace_id is not None and (not isinstance(workspace_id, str) or not workspace_id.strip()):
        raise ValueError("Workspace ID cannot be empty.")

    clean_ws = workspace_id.strip() if workspace_id is not None else None
    clean_question = question.strip()
    retrieved_docs = similarity_search(
        query=clean_question,
        k=k,
        vector_store=vector_store,
        persist_directory=persist_directory,
        collection_name=collection_name,
        workspace_id=clean_ws,
        require_workspace=require_workspace,
    )

    context = format_context(retrieved_docs)
    if not retrieved_docs or not context:
        return {
            "question": clean_question,
            "answer": NO_CONTEXT_MESSAGE,
            "sources": [],
            "retrieved_docs": [],
        }

    chat_model = llm if llm is not None else get_llm()
    messages = RAG_PROMPT.format_messages(context=context, question=clean_question)

    try:
        response = chat_model.invoke(messages)
    except Exception as exc:
        _logger.error("Groq answer generation failed: %s", exc)
        raise RuntimeError(
            _format_groq_error(
                exc,
                fallback="Unable to generate an answer right now. Please try again.",
            )
        ) from exc

    answer_text = _extract_response_text(response) or NO_CONTEXT_MESSAGE
    return {
        "question": clean_question,
        "answer": answer_text,
        "sources": extract_sources(retrieved_docs),
        "retrieved_docs": retrieved_docs,
    }
