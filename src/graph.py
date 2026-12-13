"""Minimal LangGraph workflow for routing OpsPilot AI support queries."""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.auth import SessionExpiredError
from src.logging_utils import get_logger, redact_sensitive_text
from src.rag_chain import _format_groq_error, answer_question, get_llm

_logger = get_logger("opspilot.graph")

MCP_SERVER_PATH = Path(__file__).resolve().parent / "mcp_server.py"

# Prompt used by the classification node to choose between RAG QA and ticket creation.
CLASSIFIER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an intent classifier for an IT support assistant. "
            "Classify the user's message into exactly one of these two labels:\n"
            "- create_ticket: ONLY when the user explicitly asks to create, open, "
            "log, raise, submit, or file an IT support ticket or escalate an issue.\n"
            "- rag_qa: For all other IT support questions, troubleshooting help, "
            "how-to requests, or policy lookups.\n"
            "Reply with only one word: rag_qa or create_ticket.",
        ),
        ("human", "{question}"),
    ]
)


class AgentState(TypedDict, total=False):
    """Shared state dictionary passed between LangGraph nodes."""

    question: str
    intent: Literal["rag_qa", "create_ticket"]
    answer: str
    sources: list[dict[str, Any]]
    retrieved_docs: list[Document]
    needs_ticket: bool
    ticket_details: dict[str, Any]


def classify_question(
    state: AgentState,
    llm: BaseChatModel | None = None,
) -> AgentState:
    """Classify the user question as either 'rag_qa' or 'create_ticket'."""
    question = (state.get("question") or "").strip()
    if not question:
        raise ValueError("Question cannot be empty.")

    chat_model = llm if llm is not None else get_llm()
    messages = CLASSIFIER_PROMPT.format_messages(question=question)

    try:
        response = chat_model.invoke(messages)
    except Exception as exc:
        _logger.error("Groq question classification failed: %s", exc)
        raise RuntimeError(
            _format_groq_error(
                exc,
                fallback="Unable to classify your request right now. Please try again.",
            )
        ) from exc

    # ChatGroq returns a text string in response.content; default safely to rag_qa.
    reply = str(response.content).strip().lower()
    if "create_ticket" in reply:
        intent: Literal["rag_qa", "create_ticket"] = "create_ticket"
    else:
        intent = "rag_qa"

    return {"intent": intent}


def route_question(state: AgentState) -> Literal["rag_node", "ticket_node"]:
    """Conditional edge function that selects the next node from state['intent']."""
    if state.get("intent") == "create_ticket":
        return "ticket_node"
    return "rag_node"


def rag_node(
    state: AgentState,
    k: int = 4,
    vector_store: Chroma | None = None,
    llm: BaseChatModel | None = None,
    workspace_id: str | None = None,
    require_workspace: bool = False,
) -> AgentState:
    """Reuse existing rag_chain.answer_question() to answer from ChromaDB."""
    result = answer_question(
        question=state["question"],
        k=k,
        vector_store=vector_store,
        llm=llm,
        workspace_id=workspace_id,
        require_workspace=require_workspace,
    )
    return {
        "answer": result["answer"],
        "sources": result.get("sources", []),
        "retrieved_docs": result.get("retrieved_docs", []),
        "needs_ticket": False,
        "ticket_details": {},
    }


def _build_ticket_fields(question: str) -> tuple[str, str]:
    """Derive a short ticket title and full description from the user's request."""
    description = question.strip()
    cleaned = description

    # Strip polite openers and common ticket-creation phrases for a cleaner title.
    for prefix in (
        "please ",
        "can you ",
        "could you ",
        "i need to ",
        "create an it support ticket for ",
        "open an it support ticket for ",
        "create a support ticket for ",
        "open a support ticket for ",
        "create a ticket for ",
        "open a ticket for ",
        "log a ticket for ",
        "raise a ticket for ",
        "submit a ticket for ",
        "file a ticket for ",
        "create a ticket about ",
        "open a ticket about ",
        "create a ticket: ",
        "open a ticket: ",
    ):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()

    title = cleaned if cleaned else description
    title = title[0].upper() + title[1:]
    if len(title) > 80:
        title = title[:77].rstrip() + "..."
    return title, description


async def _call_create_ticket_async(title: str, description: str) -> dict[str, Any]:
    """Call create_support_ticket on the local MCP server via stdio transport."""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(MCP_SERVER_PATH)],
        env=os.environ.copy(),
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(
                "create_support_ticket",
                arguments={"title": title, "description": description},
            )

    # Check for MCP tool errors before treating the response as a success.
    if result.is_error:
        error_parts = [
            item.text
            for item in (result.content or [])
            if hasattr(item, "text") and item.text
        ]
        raise RuntimeError(" ".join(error_parts) or "MCP ticket tool returned an error.")

    payload: dict[str, Any] | None = result.structured_content
    if payload is None:
        for item in result.content or []:
            if hasattr(item, "text") and item.text:
                parsed = json.loads(item.text)
                if isinstance(parsed, dict):
                    payload = parsed
                    break

    if not isinstance(payload, dict) or not str(payload.get("ticket_id", "")).strip():
        raise RuntimeError("MCP server did not return a valid ticket ID.")

    return payload


def create_ticket_via_mcp(title: str, description: str) -> dict[str, Any]:
    """Run the async MCP ticket tool call synchronously for LangGraph."""
    return asyncio.run(_call_create_ticket_async(title, description))


def _contains_unsafe_error_details(text: str) -> bool:
    """Detect filesystem paths, URLs, credentials, or stack traces in raw error strings."""
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in (
            "\\",
            "/",
            "traceback",
            "http://",
            "https://",
            "gsk_",
            "lsv2_",
            "sb_",
            "bearer ",
            "eyj",
        )
    )


def _format_ticket_node_error(exc: Exception) -> str:
    """Convert MCP or database ticket creation exceptions into safe user messages."""
    if isinstance(exc, SessionExpiredError):
        return str(exc)

    raw_message = str(exc or "").strip()
    lowered = raw_message.lower()

    if any(term in lowered for term in ("timeout", "timed out")):
        return "The support ticket service timed out. Please try again shortly."
    if any(
        term in lowered
        for term in ("connection error", "connection refused", "network", "unreachable", "failed to resolve")
    ):
        return "Unable to reach the support ticket service right now. Please try again shortly."
    if any(
        term in lowered
        for term in ("session has expired", "pgrst301", "pgrst302", "invalid jwt", "unauthorized")
    ):
        return "Your session has expired or is unauthorized. Please sign in again."
    if any(
        term in lowered
        for term in ("row-level security", "permission denied", "do not have permission")
    ) or ("permission" in lowered and not _contains_unsafe_error_details(raw_message)):
        return "You do not have permission to access this workspace or create support tickets."

    if raw_message and not _contains_unsafe_error_details(raw_message) and (
        isinstance(exc, ValueError)
        or any(
            term in lowered
            for term in (
                "ticket title",
                "ticket description",
                "ticket database",
                "did not return a valid ticket id",
                "mcp server",
                "mcp ticket tool",
                "a ticket with that id already exists",
                "ticket details or workspace reference",
            )
        )
    ):
        return redact_sensitive_text(raw_message)

    return "The support ticket service encountered an error. Please try again."


def ticket_node(
    state: AgentState,
    ticket_creator: Callable[[str, str], dict[str, Any]] | None = None,
) -> AgentState:
    """Create a support ticket via the injected creator or MCP and store confirmation."""
    title, description = _build_ticket_fields(state["question"])

    try:
        creator = ticket_creator if ticket_creator is not None else create_ticket_via_mcp
        ticket_info = creator(title=title, description=description)
        ticket_id = str(ticket_info.get("ticket_id", "")).strip()
        if not ticket_id:
            raise RuntimeError("Ticket service did not return a valid ticket ID.")

        confirmation = str(
            ticket_info.get("message")
            or f"Support ticket {ticket_id} created successfully."
        )
        return {
            "answer": f"{confirmation}\n\nTitle: {ticket_info.get('title', title)}",
            "sources": [],
            "retrieved_docs": [],
            "needs_ticket": True,
            "ticket_details": ticket_info,
        }
    except Exception as exc:
        is_expired = isinstance(exc, SessionExpiredError)
        _logger.error("Support ticket creation failed: %s", exc)
        safe_error = _format_ticket_node_error(exc)
        ticket_details: dict[str, Any] = {
            "status": "error",
            "title": title,
            "error": safe_error,
        }
        if is_expired:
            ticket_details["session_expired"] = True
        return {
            "answer": (
                "Sorry, I could not create the support ticket right now because "
                f"the ticket service encountered an error: {safe_error}"
            ),
            "sources": [],
            "retrieved_docs": [],
            "needs_ticket": True,
            "ticket_details": ticket_details,
        }


def build_graph(
    k: int = 4,
    vector_store: Chroma | None = None,
    llm: BaseChatModel | None = None,
    ticket_creator: Callable[[str, str], dict[str, Any]] | None = None,
    workspace_id: str | None = None,
    require_workspace: bool = False,
):
    """Build and compile the minimal LangGraph IT support workflow."""

    # Thin node wrappers let LangGraph call each step with only (state)
    # while still allowing us to pass dependencies without putting tokens in AgentState.
    def _classify_step(state: AgentState) -> AgentState:
        return classify_question(state, llm=llm)

    def _rag_step(state: AgentState) -> AgentState:
        return rag_node(
            state,
            k=k,
            vector_store=vector_store,
            llm=llm,
            workspace_id=workspace_id,
            require_workspace=require_workspace,
        )

    def _ticket_step(state: AgentState) -> AgentState:
        return ticket_node(state, ticket_creator=ticket_creator)

    workflow = StateGraph(AgentState)

    # 1. Register workflow nodes
    workflow.add_node("classify_question", _classify_step)
    workflow.add_node("rag_node", _rag_step)
    workflow.add_node("ticket_node", _ticket_step)

    # 2. Define entry edge and conditional routing after classification
    workflow.add_edge(START, "classify_question")
    workflow.add_conditional_edges(
        "classify_question",
        route_question,
        {
            "rag_node": "rag_node",
            "ticket_node": "ticket_node",
        },
    )

    # 3. Both branches terminate cleanly at END
    workflow.add_edge("rag_node", END)
    workflow.add_edge("ticket_node", END)

    return workflow.compile()


def run_assistant(
    question: str,
    k: int = 4,
    vector_store: Chroma | None = None,
    llm: BaseChatModel | None = None,
    ticket_creator: Callable[[str, str], dict[str, Any]] | None = None,
    workspace_id: str | None = None,
    require_workspace: bool = False,
) -> AgentState:
    """Validate input, run the compiled LangGraph workflow, and return final state."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if require_workspace and (not isinstance(workspace_id, str) or not workspace_id.strip()):
        raise ValueError("Workspace ID is required for workspace-scoped retrieval.")
    if workspace_id is not None and (not isinstance(workspace_id, str) or not workspace_id.strip()):
        raise ValueError("Workspace ID cannot be empty.")

    clean_ws = workspace_id.strip() if workspace_id is not None else None
    graph = build_graph(
        k=k,
        vector_store=vector_store,
        llm=llm,
        ticket_creator=ticket_creator,
        workspace_id=clean_ws,
        require_workspace=require_workspace,
    )
    return graph.invoke({"question": question.strip()})
