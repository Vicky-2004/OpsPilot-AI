"""RAG question-answering workflow using ChromaDB retrieval and Groq LLM."""

import os
from pathlib import Path
from typing import Any, Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from src.config import CHROMA_COLLECTION_NAME, CHROMA_DIR, GROQ_API_KEY, GROQ_MODEL
from src.vector_store import similarity_search

NO_CONTEXT_MESSAGE = (
    "The uploaded documents do not contain enough information to answer this question."
)
_PLACEHOLDER_API_KEY = "your_groq_api_key_here"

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


def get_llm(
    model_name: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.0,
) -> ChatGroq:
    """Initialize the configured Groq chat model from environment variables."""
    resolved_key = (
        api_key if api_key is not None else os.getenv("GROQ_API_KEY") or GROQ_API_KEY
    ).strip()
    if not resolved_key or resolved_key == _PLACEHOLDER_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. Please set a valid key in your .env file."
        )

    resolved_model = (
        model_name if model_name is not None else os.getenv("GROQ_MODEL") or GROQ_MODEL
    ).strip()
    if not resolved_model:
        raise ValueError("Groq model name cannot be empty.")

    try:
        return ChatGroq(
            model_name=resolved_model,
            groq_api_key=resolved_key,
            temperature=temperature,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialize Groq model '{resolved_model}': {exc}"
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
        raise RuntimeError(f"Groq API call failed: {exc}") from exc

    answer_text = _extract_response_text(response) or NO_CONTEXT_MESSAGE
    return {
        "question": clean_question,
        "answer": answer_text,
        "sources": extract_sources(retrieved_docs),
        "retrieved_docs": retrieved_docs,
    }
