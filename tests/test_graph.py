"""Unit tests for the LangGraph workflow (Day 2 - Task 2)."""

import gc
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from chromadb.api.client import SharedSystemClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from src.auth import SessionExpiredError
from src.graph import (
    _build_ticket_fields,
    classify_question,
    route_question,
    run_assistant,
    ticket_node,
)
from src.rag_chain import NO_CONTEXT_MESSAGE
from src.vector_store import add_documents, get_vector_store


class _KeywordEmbeddings(Embeddings):
    """Deterministic embeddings for repeatable ChromaDB retrieval in unit tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if ("vpn" in lower or "anyconnect" in lower) else 0.0,
            1.0 if "printer" in lower else 0.0,
        ]


class TestLangGraphWorkflow(unittest.TestCase):
    """Verify state classification, conditional routing, RAG reuse, and ticket routing."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.chroma_dir = Path(self.temp_dir.name) / "chroma_db"
        self.store = get_vector_store(
            persist_directory=self.chroma_dir,
            collection_name="test_graph_collection",
            embeddings=_KeywordEmbeddings(),
        )

    def tearDown(self) -> None:
        del self.store
        SharedSystemClient.clear_system_cache()
        gc.collect()
        self.temp_dir.cleanup()

    def test_question_and_k_validation(self) -> None:
        for bad_question in ("", "   \n"):
            with self.assertRaises(ValueError):
                run_assistant(bad_question, vector_store=self.store)

        with self.assertRaises(ValueError):
            run_assistant("How do I reset VPN?", k=0, vector_store=self.store)

    def test_classify_question_labels_and_fallback(self) -> None:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="create_ticket")
        self.assertEqual(
            classify_question({"question": "Open a ticket for laptop issue"}, llm=mock_llm),
            {"intent": "create_ticket"},
        )

        mock_llm.invoke.return_value = AIMessage(content="rag_qa")
        self.assertEqual(
            classify_question({"question": "How do I connect to VPN?"}, llm=mock_llm),
            {"intent": "rag_qa"},
        )

        # Ambiguous output falls back safely to rag_qa.
        mock_llm.invoke.return_value = AIMessage(content="unsure")
        self.assertEqual(
            classify_question({"question": "VPN guide"}, llm=mock_llm),
            {"intent": "rag_qa"},
        )

    def test_classify_question_error_handling(self) -> None:
        with self.assertRaises(ValueError):
            classify_question({"question": "  "})

        with patch("src.rag_chain.GROQ_API_KEY", ""), patch.dict(
            os.environ, {"GROQ_API_KEY": ""}, clear=False
        ):
            with self.assertRaises(ValueError):
                classify_question({"question": "Open a ticket"})

        failing_llm = MagicMock()
        failing_llm.invoke.side_effect = RuntimeError("Groq timeout")
        with self.assertRaises(RuntimeError):
            classify_question({"question": "How do I reset MFA?"}, llm=failing_llm)

    def test_route_question_conditional_edge(self) -> None:
        self.assertEqual(route_question({"intent": "rag_qa"}), "rag_node")
        self.assertEqual(route_question({"intent": "create_ticket"}), "ticket_node")
        self.assertEqual(route_question({}), "rag_node")

    def test_graph_routes_to_rag_and_preserves_citations(self) -> None:
        add_documents(
            [
                Document(
                    page_content="Open Cisco AnyConnect and enter vpn.company.com.",
                    metadata={"source": "vpn_guide.pdf", "page": 2, "file_type": "pdf"},
                ),
                Document(
                    page_content="Install printer drivers from IT Software Center.",
                    metadata={"source": "printer.txt", "file_type": "txt"},
                ),
            ],
            vector_store=self.store,
        )

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = [
            AIMessage(content="rag_qa"),
            AIMessage(content="Use Cisco AnyConnect and enter vpn.company.com (vpn_guide.pdf, Page 2)."),
        ]

        result = run_assistant(
            "How do I connect to the office VPN?",
            k=1,
            vector_store=self.store,
            llm=mock_llm,
        )

        self.assertEqual(result["intent"], "rag_qa")
        self.assertFalse(result["needs_ticket"])
        self.assertEqual(result["ticket_details"], {})
        self.assertIn("Cisco AnyConnect", result["answer"])
        self.assertEqual(
            result["sources"],
            [{"source": "vpn_guide.pdf", "page": 2, "file_type": "pdf"}],
        )
        self.assertEqual(mock_llm.invoke.call_count, 2)

    def test_graph_routes_to_ticket_node_and_creates_mcp_ticket(self) -> None:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="create_ticket")
        tickets_file = Path(self.temp_dir.name) / "tickets.json"

        with patch.dict(
            os.environ, {"OPSPILOT_TICKETS_FILE": str(tickets_file)}, clear=False
        ), patch("src.graph.answer_question") as mock_answer_fn:
            result = run_assistant(
                "Please create a ticket for my broken monitor",
                vector_store=self.store,
                llm=mock_llm,
            )

        mock_answer_fn.assert_not_called()
        self.assertEqual(result["intent"], "create_ticket")
        self.assertTrue(result["needs_ticket"])
        self.assertEqual(result["sources"], [])
        ticket_id = result["ticket_details"]["ticket_id"]
        self.assertTrue(ticket_id.startswith("TKT-"))
        self.assertEqual(result["ticket_details"]["title"], "My broken monitor")
        self.assertEqual(result["ticket_details"]["status"], "open")
        self.assertIn(ticket_id, result["answer"])
        self.assertIn("created successfully", result["answer"])
        self.assertEqual(mock_llm.invoke.call_count, 1)

        # Verify the ticket was actually persisted to the temporary JSON file.
        self.assertTrue(tickets_file.exists())
        saved = json.loads(tickets_file.read_text(encoding="utf-8"))
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["ticket_id"], ticket_id)
        self.assertEqual(saved[0]["title"], "My broken monitor")
        self.assertEqual(
            saved[0]["description"],
            "Please create a ticket for my broken monitor",
        )

    def test_ticket_node_handles_mcp_errors_gracefully(self) -> None:
        with patch(
            "src.graph.create_ticket_via_mcp",
            side_effect=RuntimeError("MCP server unavailable"),
        ):
            result = ticket_node({"question": "Open a ticket for Outlook crash"})

        self.assertTrue(result["needs_ticket"])
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["ticket_details"]["status"], "error")
        self.assertIn("could not create the support ticket", result["answer"])
        self.assertNotIn("created successfully", result["answer"])

        # Missing ticket_id must never be reported as a success.
        with patch("src.graph.create_ticket_via_mcp", return_value={"status": "open"}):
            missing_id_result = ticket_node({"question": "Open a ticket for VPN issue"})

        self.assertEqual(missing_id_result["ticket_details"]["status"], "error")
        self.assertNotIn("created successfully", missing_id_result["answer"])

        # An MCP CallToolResult with is_error=True must not be treated as success.
        fake_error_result = SimpleNamespace(
            is_error=True,
            content=[SimpleNamespace(text="Ticket title cannot be empty.")],
            structured_content=None,
        )
        fake_session = MagicMock()
        fake_session.initialize = AsyncMock()
        fake_session.call_tool = AsyncMock(return_value=fake_error_result)
        fake_session_cm = MagicMock()
        fake_session_cm.__aenter__ = AsyncMock(return_value=fake_session)
        fake_session_cm.__aexit__ = AsyncMock(return_value=False)

        fake_stdio_cm = MagicMock()
        fake_stdio_cm.__aenter__ = AsyncMock(return_value=(MagicMock(), MagicMock()))
        fake_stdio_cm.__aexit__ = AsyncMock(return_value=False)

        with patch("src.graph.stdio_client", return_value=fake_stdio_cm), patch(
            "src.graph.ClientSession", return_value=fake_session_cm
        ):
            tool_error_result = ticket_node({"question": "Open a ticket for printer"})

        self.assertEqual(tool_error_result["ticket_details"]["status"], "error")
        self.assertIn("Ticket title cannot be empty.", tool_error_result["answer"])
        self.assertNotIn("created successfully", tool_error_result["answer"])

    def test_build_ticket_fields_derives_clean_title(self) -> None:
        title, description = _build_ticket_fields(
            "Please create a ticket for my broken monitor"
        )
        self.assertEqual(title, "My broken monitor")
        self.assertEqual(description, "Please create a ticket for my broken monitor")

        long_request = "VPN disconnects repeatedly " + ("x" * 100)
        long_title, long_desc = _build_ticket_fields(long_request)
        self.assertLessEqual(len(long_title), 80)
        self.assertTrue(long_title.endswith("..."))
        self.assertEqual(long_desc, long_request)

    def test_graph_rag_branch_handles_empty_vector_store(self) -> None:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="rag_qa")

        result = run_assistant(
            "What is the guest Wi-Fi password?",
            vector_store=self.store,
            llm=mock_llm,
        )

        self.assertEqual(result["intent"], "rag_qa")
        self.assertFalse(result["needs_ticket"])
        self.assertEqual(result["answer"], NO_CONTEXT_MESSAGE)
        self.assertEqual(result["sources"], [])
        self.assertEqual(mock_llm.invoke.call_count, 1)

    def test_graph_uses_injected_ticket_creator_without_storing_tokens_in_state(self) -> None:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="create_ticket")

        def _fake_creator(title: str, description: str) -> dict[str, str]:
            return {
                "ticket_id": "TKT-SUPA1234",
                "title": title,
                "description": description,
                "status": "open",
                "message": "Support ticket TKT-SUPA1234 created successfully.",
            }

        with patch("src.graph.create_ticket_via_mcp") as mock_mcp:
            result = run_assistant(
                "Please open a ticket for VPN timeout",
                vector_store=self.store,
                llm=mock_llm,
                ticket_creator=_fake_creator,
            )

        mock_mcp.assert_not_called()
        self.assertTrue(result["needs_ticket"])
        self.assertEqual(result["ticket_details"]["ticket_id"], "TKT-SUPA1234")
        self.assertEqual(result["ticket_details"]["title"], "VPN timeout")
        self.assertNotIn("access_token", repr(result))
        self.assertNotIn("refresh_token", repr(result))

        def _failing_creator(title: str, description: str) -> dict[str, str]:
            raise RuntimeError("You do not have permission to access this workspace.")

        err_state = ticket_node(
            {"question": "Open a ticket for outlook sync"},
            ticket_creator=_failing_creator,
        )
        self.assertEqual(err_state["ticket_details"]["status"], "error")
        self.assertIn("permission", err_state["answer"].lower())
        self.assertNotIn("created successfully", err_state["answer"])

    def test_graph_rag_enforces_workspace_isolation_and_keeps_tickets_working(self) -> None:
        add_documents(
            [
                Document(
                    page_content="Legacy untagged AnyConnect VPN instructions.",
                    metadata={"source": "legacy.txt", "file_type": "txt"},
                )
            ],
            vector_store=self.store,
        )
        add_documents(
            [
                Document(
                    page_content="Workspace A uses AnyConnect gateway alpha-gw.local.",
                    metadata={"source": "alpha.pdf", "page": 1, "file_type": "pdf"},
                )
            ],
            vector_store=self.store,
            workspace_id="ws-a",
        )
        add_documents(
            [
                Document(
                    page_content="Workspace B uses AnyConnect gateway beta-gw.local.",
                    metadata={"source": "beta.pdf", "page": 2, "file_type": "pdf"},
                )
            ],
            vector_store=self.store,
            workspace_id="ws-b",
        )

        # Missing or blank workspace fails closed when require_workspace=True.
        mock_llm_unused = MagicMock()
        for bad_ws in (None, "", "  "):
            with self.assertRaises(ValueError):
                run_assistant(
                    "How do I connect to VPN?",
                    vector_store=self.store,
                    llm=mock_llm_unused,
                    workspace_id=bad_ws,
                    require_workspace=True,
                )
        mock_llm_unused.invoke.assert_not_called()

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = [
            AIMessage(content="rag_qa"),
            AIMessage(content="Connect via alpha-gw.local (alpha.pdf, Page 1)."),
        ]
        ws_a_result = run_assistant(
            "How do I connect to VPN?",
            k=4,
            vector_store=self.store,
            llm=mock_llm,
            workspace_id="ws-a",
            require_workspace=True,
        )
        self.assertEqual(
            ws_a_result["sources"],
            [{"source": "alpha.pdf", "page": 1, "file_type": "pdf"}],
        )
        rag_prompt_text = "\n".join(m.content for m in mock_llm.invoke.call_args_list[1][0][0])
        self.assertIn("alpha-gw.local", rag_prompt_text)
        self.assertNotIn("beta-gw.local", rag_prompt_text)
        self.assertNotIn("Legacy untagged", rag_prompt_text)

        mock_llm_empty = MagicMock()
        mock_llm_empty.invoke.return_value = AIMessage(content="rag_qa")
        ws_empty_result = run_assistant(
            "How do I connect to VPN?",
            k=4,
            vector_store=self.store,
            llm=mock_llm_empty,
            workspace_id="ws-c",
            require_workspace=True,
        )
        self.assertEqual(ws_empty_result["answer"], NO_CONTEXT_MESSAGE)
        self.assertEqual(ws_empty_result["sources"], [])

        mock_llm_ticket = MagicMock()
        mock_llm_ticket.invoke.return_value = AIMessage(content="create_ticket")
        ticket_result = run_assistant(
            "Open a ticket for VPN issue",
            vector_store=self.store,
            llm=mock_llm_ticket,
            workspace_id="ws-a",
            require_workspace=True,
            ticket_creator=lambda title, description: {
                "ticket_id": "TKT-WS123",
                "title": title,
                "status": "open",
                "message": "Support ticket TKT-WS123 created successfully.",
            },
        )
        self.assertTrue(ticket_result["needs_ticket"])
        self.assertEqual(ticket_result["ticket_details"]["ticket_id"], "TKT-WS123")

    def test_graph_sanitizes_groq_classification_and_ticket_errors(self) -> None:
        class _StatusError(Exception):
            def __init__(self, message: str, status_code: int) -> None:
                super().__init__(message)
                self.status_code = status_code

        failing_llm = MagicMock()
        failing_llm.invoke.side_effect = _StatusError(
            "Too many requests with gsk_secret_leak_777", 429
        )
        with self.assertRaises(RuntimeError) as ctx:
            classify_question({"question": "Reset my password"}, llm=failing_llm)
        self.assertIn("rate limit", str(ctx.exception).lower())
        self.assertNotIn("gsk_secret_leak_777", str(ctx.exception))

        # Raw paths and secrets in ticket_node failures must never reach user output.
        leaky_result = ticket_node(
            {"question": "Open a ticket for Outlook"},
            ticket_creator=lambda **_kw: (_ for _ in ()).throw(
                RuntimeError("OSError at C:\\secret\\data\\tickets.json using gsk_secret_abc")
            ),
        )
        self.assertEqual(leaky_result["ticket_details"]["status"], "error")
        self.assertNotIn("C:\\secret", leaky_result["answer"])
        self.assertNotIn("gsk_secret_abc", leaky_result["answer"])
        self.assertNotIn("C:\\secret", leaky_result["ticket_details"]["error"])

        expired_result = ticket_node(
            {"question": "Open a ticket for Outlook"},
            ticket_creator=lambda **_kw: (_ for _ in ()).throw(
                SessionExpiredError("Your session has expired or is unauthorized. Please sign in again.")
            ),
        )
        self.assertTrue(expired_result["ticket_details"].get("session_expired"))
        self.assertIn("session has expired", expired_result["answer"].lower())


if __name__ == "__main__":
    unittest.main()
