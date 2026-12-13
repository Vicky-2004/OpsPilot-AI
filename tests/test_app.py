"""UI integration tests for app.py using Streamlit AppTest (Day 2 - Task 2)."""

import gc
import hashlib
import io
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import streamlit as st
from chromadb.api.client import SharedSystemClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

from src import auth, documents, rag_chain, ui_helpers, vector_store

_REAL_LIST_DOCUMENT_METADATA = documents.list_document_metadata
_REAL_HYDRATE_WORKSPACE_DOCUMENTS = documents.hydrate_workspace_documents

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

TEST_USER_ID = "00000000-0000-4000-8000-000000000001"
TEST_WS_ID = "11111111-1111-4111-8111-111111111111"
ALPHA_WS_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
BETA_WS_ID = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
GAMMA_WS_ID = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create a minimal valid multi-page PDF byte payload offline."""
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=400, height=400)
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font_dict)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 40 360 Td ({escaped}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class _FakeAppStorageBucket:
    def __init__(self, backend: "_FakeAppSupabaseBackend", bucket_id: str) -> None:
        self._backend = backend
        self._bucket_id = bucket_id

    def upload(self, path: str, file: bytes, file_options: dict | None = None) -> dict:
        key = (self._bucket_id, path)
        if key in self._backend.objects:
            raise RuntimeError("Duplicate object")
        self._backend.objects[key] = bytes(file)
        return {"Key": f"{self._bucket_id}/{path}"}

    def download(self, path: str) -> bytes:
        key = (self._bucket_id, path)
        self._backend.download_calls.append(path)
        if key not in self._backend.objects:
            raise RuntimeError("Object not found")
        return bytes(self._backend.objects[key])

    def remove(self, paths: list[str]) -> list[dict]:
        removed = []
        for path in paths:
            key = (self._bucket_id, path)
            if key in self._backend.objects:
                del self._backend.objects[key]
                removed.append({"name": path})
        return removed


class _FakeAppTableQuery:
    def __init__(self, backend: "_FakeAppSupabaseBackend", table_name: str) -> None:
        self._backend = backend
        self._table_name = table_name
        self._op = "select"
        self._payload: dict | None = None
        self._filters: list[tuple[str, object]] = []
        self._order_col: str | None = None
        self._order_desc = False
        self._limit: int | None = None

    def select(self, *_cols: str):
        self._op = "select"
        return self

    def insert(self, payload: dict):
        self._op = "insert"
        self._payload = dict(payload)
        return self

    def delete(self):
        self._op = "delete"
        return self

    def eq(self, col: str, val: object):
        self._filters.append((col, val))
        return self

    def order(self, col: str, desc: bool = False):
        self._order_col = col
        self._order_desc = desc
        return self

    def limit(self, count: int):
        self._limit = count
        return self

    def execute(self):
        if self._table_name != "workspace_documents":
            return SimpleNamespace(data=[])
        if self._op == "insert":
            row = dict(self._payload or {})
            row.setdefault("id", str(uuid.uuid4()))
            self._backend.counter += 1
            row.setdefault("created_at", f"2026-12-13T10:{self._backend.counter:02d}:00+00:00")
            for existing in self._backend.rows:
                if (
                    existing["workspace_id"] == row["workspace_id"]
                    and existing["sha256_hash"] == row["sha256_hash"]
                ):
                    err = RuntimeError("duplicate key value violates unique constraint (23505)")
                    setattr(err, "code", "23505")
                    raise err
            self._backend.rows.append(row)
            return SimpleNamespace(data=[dict(row)])

        matched = [
            row
            for row in self._backend.rows
            if all(str(row.get(col)) == str(val) for col, val in self._filters)
        ]
        if self._op == "delete":
            deleted = [dict(row) for row in matched]
            self._backend.rows = [row for row in self._backend.rows if row not in matched]
            return SimpleNamespace(data=deleted)

        if self._order_col:
            matched = sorted(
                matched,
                key=lambda item: str(item.get(self._order_col) or ""),
                reverse=self._order_desc,
            )
        if self._limit is not None:
            matched = matched[: self._limit]
        return SimpleNamespace(data=[dict(row) for row in matched])


class _FakeAppSupabaseBackend:
    """Offline Storage + workspace_documents backend for AppTest integration suites."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.rows: list[dict] = []
        self.download_calls: list[str] = []
        self.counter = 0

    def client_factory(self) -> SimpleNamespace:
        backend = self
        return SimpleNamespace(
            options=SimpleNamespace(headers={}),
            postgrest=MagicMock(),
            auth=MagicMock(),
            _postgrest=None,
            _storage=None,
            _functions=None,
            storage=SimpleNamespace(from_=lambda bucket: _FakeAppStorageBucket(backend, bucket)),
            table=lambda name: _FakeAppTableQuery(backend, name),
        )


class TestStreamlitApp(unittest.TestCase):
    """Verify OpsPilot AI Streamlit UI rendering, uploads, QA, citations, and errors."""

    def setUp(self) -> None:
        st.cache_resource.clear()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.upload_dir = Path(self.temp_dir.name) / "uploads"
        self.chroma_dir = Path(self.temp_dir.name) / "chroma_db"
        self.auth_session = {
            "access_token": "tok_test_dashboard",
            "refresh_token": "ref_test_dashboard",
            "expires_at": 9999999999,
            "user": {"id": TEST_USER_ID, "email": "support@company.com"},
        }
        self.auth_patcher = patch(
            "src.auth.restore_or_verify_session",
            return_value=(self.auth_session, None),
        )
        self.workspace_patcher = patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": TEST_WS_ID, "name": "Default Workspace"},
        )
        self.list_docs_patcher = patch(
            "src.documents.list_document_metadata",
            return_value=[],
        )
        self.hydrate_docs_patcher = patch(
            "src.documents.hydrate_workspace_documents",
            return_value={
                "workspace_id": TEST_WS_ID,
                "total_documents": 0,
                "already_indexed_ids": [],
                "hydrated_ids": [],
                "missing_storage_ids": [],
                "failed_documents": [],
                "indexed_chunks": 0,
            },
        )
        self.auth_patcher.start()
        self.workspace_patcher.start()
        self.list_docs_patcher.start()
        self.hydrate_docs_patcher.start()

    def tearDown(self) -> None:
        self.hydrate_docs_patcher.stop()
        self.list_docs_patcher.stop()
        self.workspace_patcher.stop()
        self.auth_patcher.stop()
        st.cache_resource.clear()
        SharedSystemClient.clear_system_cache()
        gc.collect()
        self.temp_dir.cleanup()

    def test_initial_render_and_missing_api_key_warning(self) -> None:
        with patch("src.config.GROQ_API_KEY", ""), patch.dict(
            os.environ, {"GROQ_API_KEY": ""}, clear=False
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()

        self.assertFalse(at.exception)
        self.assertEqual(at.title[0].value, "OpsPilot AI")
        self.assertTrue(any("GROQ_API_KEY" in w.value for w in at.sidebar.warning))

    def test_document_upload_deduplication_and_qa_with_citations(self) -> None:
        fake_store = MagicMock()
        backend = _FakeAppSupabaseBackend()
        call_order: list[str] = []
        mock_graph_result = {
            "question": "How do I connect to VPN?",
            "intent": "rag_qa",
            "answer": "Open Cisco AnyConnect and log in with SSO.",
            "sources": [
                {"source": "vpn_guide.pdf", "page": 2, "file_type": "pdf"},
                {"source": "faq.txt", "file_type": "txt"},
            ],
            "retrieved_docs": [],
            "needs_ticket": False,
            "ticket_details": {},
        }

        def _fake_hydrate(*_args, **_kwargs):
            call_order.append("hydrate")
            return {
                "workspace_id": TEST_WS_ID,
                "total_documents": len(backend.rows),
                "already_indexed_ids": [r["id"] for r in backend.rows],
                "hydrated_ids": [],
                "missing_storage_ids": [],
                "failed_documents": [],
                "indexed_chunks": 0,
            }

        def _fake_run_assistant(**_kwargs):
            call_order.append("run_assistant")
            return mock_graph_result

        with patch("src.config.UPLOAD_DIR", self.upload_dir), patch(
            "src.config.CHROMA_DIR", self.chroma_dir
        ), patch("src.config.GROQ_API_KEY", "gsk_test_key"), patch.dict(
            os.environ, {"GROQ_API_KEY": "gsk_test_key"}, clear=False
        ), patch(
            "src.supabase_client.create_supabase_client", side_effect=backend.client_factory
        ), patch(
            "src.documents.list_document_metadata",
            side_effect=_REAL_LIST_DOCUMENT_METADATA,
        ), patch(
            "src.documents.hydrate_workspace_documents", side_effect=_fake_hydrate
        ) as mock_hydrate, patch(
            "src.vector_store.get_vector_store", return_value=fake_store
        ) as mock_get_store, patch(
            "src.vector_store.add_documents", return_value=["id-1"]
        ) as mock_add_docs, patch(
            "src.graph.run_assistant", side_effect=_fake_run_assistant
        ) as mock_run_assistant:
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)

            # Upload a valid TXT file and click Process Documents.
            txt_bytes = b"Open Cisco AnyConnect and enter vpn.company.com."
            expected_hash = hashlib.sha256(txt_bytes).hexdigest()
            at.sidebar.file_uploader(key="doc_uploader").upload(
                "faq.txt",
                txt_bytes,
                "text/plain",
            )
            at.sidebar.button(key="process_docs_btn").click().run()

            self.assertFalse(at.exception)
            self.assertEqual(mock_add_docs.call_count, 1)
            self.assertEqual(mock_add_docs.call_args.kwargs.get("workspace_id"), TEST_WS_ID)
            self.assertEqual(mock_add_docs.call_args.kwargs.get("sha256_hash"), expected_hash)
            self.assertEqual(len(backend.rows), 1)
            self.assertEqual(
                mock_add_docs.call_args.kwargs.get("document_id"), backend.rows[0]["id"]
            )
            self.assertEqual(
                list(self.upload_dir.rglob("*")) if self.upload_dir.exists() else [],
                [],
            )
            self.assertTrue(any("Added 1 chunk(s)" in s.value for s in at.sidebar.success))
            sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
            sidebar_captions = "\n".join(c.value for c in at.sidebar.caption)
            self.assertIn("faq.txt", sidebar_md)
            self.assertIn("Workspace Documents (1)", sidebar_captions)
            self.assertIn("TXT", sidebar_captions)

            # Clicking Process Documents again with the same file skips via SHA-256 deduplication.
            at.sidebar.button(key="process_docs_btn").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(mock_add_docs.call_count, 1)
            self.assertEqual(len(backend.rows), 1)
            self.assertTrue(
                any("Skipped 1 already-indexed file(s)" in i.value for i in at.sidebar.info)
            )

            # Submit chat question 1: must hydrate active workspace BEFORE run_assistant.
            at.chat_input[0].set_value("How do I connect to VPN?").run()
            self.assertFalse(at.exception)
            self.assertEqual(call_order, ["hydrate", "run_assistant"])
            mock_hydrate.assert_called_once_with(
                self.auth_session, TEST_WS_ID, vector_store=fake_store
            )
            mock_run_assistant.assert_called_once_with(
                question="How do I connect to VPN?",
                vector_store=fake_store,
                workspace_id=TEST_WS_ID,
                require_workspace=True,
                ticket_creator=ANY,
            )
            self.assertGreaterEqual(mock_get_store.call_count, 1)

            markdown_values = "\n".join(m.value for m in at.main.markdown)
            self.assertIn("Open Cisco AnyConnect and log in with SSO.", markdown_values)
            self.assertIn("vpn_guide.pdf", markdown_values)
            self.assertIn("Page 2", markdown_values)
            self.assertIn("faq.txt", markdown_values)

            # Submit chat question 2 in the same workspace: must NOT repeatedly re-hydrate.
            at.chat_input[0].set_value("Repeat VPN question").run()
            self.assertFalse(at.exception)
            self.assertEqual(mock_hydrate.call_count, 1)
            self.assertEqual(mock_run_assistant.call_count, 2)

            # Clear chat button clears rendered messages.
            at.sidebar.button(key="clear_chat_btn").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["messages"], [])

    def test_ticket_request_displays_confirmation_without_sources(self) -> None:
        fake_store = MagicMock()
        confirmation_text = (
            "Support ticket TKT-1234ABCD created successfully.\n\nTitle: My broken monitor"
        )
        mock_ticket_result = {
            "question": "Open a ticket for my broken monitor",
            "intent": "create_ticket",
            "answer": confirmation_text,
            "sources": [],
            "retrieved_docs": [],
            "needs_ticket": True,
            "ticket_details": {
                "ticket_id": "TKT-1234ABCD",
                "title": "My broken monitor",
                "status": "open",
                "message": "Support ticket TKT-1234ABCD created successfully.",
            },
        }

        with patch("src.config.UPLOAD_DIR", self.upload_dir), patch(
            "src.config.CHROMA_DIR", self.chroma_dir
        ), patch("src.vector_store.get_vector_store", return_value=fake_store), patch(
            "src.graph.run_assistant", return_value=mock_ticket_result
        ) as mock_run_assistant:
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.chat_input[0].set_value("Open a ticket for my broken monitor").run()

        self.assertFalse(at.exception)
        mock_run_assistant.assert_called_once_with(
            question="Open a ticket for my broken monitor",
            vector_store=fake_store,
            workspace_id=TEST_WS_ID,
            require_workspace=True,
            ticket_creator=ANY,
        )
        markdown_values = "\n".join(m.value for m in at.main.markdown)
        self.assertIn("TKT-1234ABCD", markdown_values)
        self.assertIn("My broken monitor", markdown_values)
        self.assertIn("Support ticket TKT-1234ABCD created successfully.", markdown_values)
        self.assertIn("green-badge", markdown_values)
        self.assertIn("OPEN", markdown_values)
        self.assertFalse(any(c.value == "Sources" for c in at.main.caption))

    def test_qa_errors_displayed_gracefully(self) -> None:
        fake_store = MagicMock()
        with patch("src.config.UPLOAD_DIR", self.upload_dir), patch(
            "src.config.CHROMA_DIR", self.chroma_dir
        ), patch("src.vector_store.get_vector_store", return_value=fake_store), patch(
            "src.graph.run_assistant",
            side_effect=ValueError("GROQ_API_KEY is missing. Please set a valid key in your .env file."),
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.chat_input[0].set_value("How do I reset MFA?").run()

        self.assertFalse(at.exception)
        self.assertTrue(any("GROQ_API_KEY is missing" in e.value for e in at.main.error))

    def test_sidebar_navigation_and_theme_toggle_preserve_session_state(self) -> None:
        fake_store = MagicMock()
        mock_graph_result = {
            "question": "How do I connect to VPN?",
            "intent": "rag_qa",
            "answer": "Open Cisco AnyConnect and log in with SSO.",
            "sources": [{"source": "faq.txt", "file_type": "txt"}],
            "retrieved_docs": [],
            "needs_ticket": False,
            "ticket_details": {},
        }

        backend = _FakeAppSupabaseBackend()
        with patch("src.config.UPLOAD_DIR", self.upload_dir), patch(
            "src.config.CHROMA_DIR", self.chroma_dir
        ), patch("src.config.GROQ_API_KEY", "gsk_test_key"), patch.dict(
            os.environ, {"GROQ_API_KEY": "gsk_test_key"}, clear=False
        ), patch(
            "src.supabase_client.create_supabase_client", side_effect=backend.client_factory
        ), patch(
            "src.documents.list_document_metadata",
            side_effect=_REAL_LIST_DOCUMENT_METADATA,
        ), patch(
            "src.vector_store.get_vector_store", return_value=fake_store
        ), patch(
            "src.vector_store.add_documents", return_value=["id-1"]
        ), patch(
            "src.graph.run_assistant", return_value=mock_graph_result
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)

            # Default state: AI Assistant page + Dark theme active (Moon icon shown)
            self.assertEqual(at.session_state["active_page"], "AI Assistant")
            self.assertTrue(at.session_state["dark_mode"])
            self.assertEqual(at.title[0].value, "OpsPilot AI")
            theme_btn = at.sidebar.button(key="theme_toggle_btn")
            self.assertEqual(theme_btn.icon, ":material/dark_mode:")
            self.assertEqual(theme_btn.proto.help, "Switch to Light Mode")
            html_bundle = "\n".join(h.value for h in at.html)
            self.assertIn("--opspilot-bg: #0B1020;", html_bundle)

            # Upload a document and send one chat message
            at.sidebar.file_uploader(key="doc_uploader").upload(
                "faq.txt",
                b"Open Cisco AnyConnect and enter vpn.company.com.",
                "text/plain",
            )
            at.sidebar.button(key="process_docs_btn").click().run()
            at.chat_input[0].set_value("How do I connect to VPN?").run()

            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["messages"]), 2)
            self.assertEqual(len(at.session_state["indexed_files"]), 1)

            # Click Moon button -> switches immediately to Light Mode (Sun icon) and preserves state
            at.sidebar.button(key="theme_toggle_btn").click().run()
            self.assertFalse(at.exception)
            self.assertFalse(at.session_state["dark_mode"])
            light_btn = at.sidebar.button(key="theme_toggle_btn")
            self.assertEqual(light_btn.icon, ":material/light_mode:")
            self.assertEqual(light_btn.proto.help, "Switch to Dark Mode")
            self.assertIn("--opspilot-bg: #F8FAFC;", "\n".join(h.value for h in at.html))
            self.assertEqual(len(at.session_state["messages"]), 2)
            self.assertEqual(len(at.session_state["indexed_files"]), 1)

            # Switch to Support Tickets page -> Light mode & state remain preserved
            at.sidebar.radio(key="active_page").set_value("Support Tickets").run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["active_page"], "Support Tickets")
            self.assertEqual(at.title[0].value, "Support Tickets")
            self.assertEqual(len(at.chat_input), 0)
            self.assertFalse(at.session_state["dark_mode"])
            self.assertIn("--opspilot-bg: #F8FAFC;", "\n".join(h.value for h in at.html))
            self.assertEqual(len(at.session_state["messages"]), 2)
            self.assertEqual(len(at.session_state["indexed_files"]), 1)
            self.assertEqual(at.sidebar.file_uploader(key="doc_uploader").key, "doc_uploader")

            # Switch back to AI Assistant and click Sun button -> returns to Dark Mode (Moon icon)
            at.sidebar.radio(key="active_page").set_value("AI Assistant").run()
            self.assertFalse(at.exception)
            self.assertEqual(at.title[0].value, "OpsPilot AI")
            markdown_values = "\n".join(m.value for m in at.main.markdown)
            self.assertIn("Open Cisco AnyConnect and log in with SSO.", markdown_values)

            at.sidebar.button(key="theme_toggle_btn").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(at.session_state["dark_mode"])
            self.assertEqual(at.sidebar.button(key="theme_toggle_btn").icon, ":material/dark_mode:")
            self.assertIn("--opspilot-bg: #0B1020;", "\n".join(h.value for h in at.html))
            self.assertEqual(len(at.session_state["messages"]), 2)
            self.assertEqual(len(at.session_state["indexed_files"]), 1)

    def test_chat_header_badges_citation_cards_and_ticket_error_card_guard(self) -> None:
        fake_store = MagicMock()
        mock_rag_result = {
            "question": "What is the Wi-Fi password?",
            "intent": "rag_qa",
            "answer": "Guest Wi-Fi credentials are listed in office_guide.pdf.",
            "sources": [
                {"source": "office_guide.pdf", "page": 4, "file_type": "pdf"},
                {"source": "notes.txt", "file_type": "txt"},
            ],
            "retrieved_docs": [],
            "needs_ticket": False,
            "ticket_details": {},
        }
        mock_ticket_error = {
            "question": "Open a ticket for laptop screen",
            "intent": "create_ticket",
            "answer": "Sorry, I could not create the support ticket right now because the ticket service encountered an error: connection failed",
            "sources": [],
            "retrieved_docs": [],
            "needs_ticket": True,
            "ticket_details": {
                "status": "error",
                "title": "Laptop screen",
                "error": "connection failed",
            },
        }

        with patch("src.config.UPLOAD_DIR", self.upload_dir), patch(
            "src.config.CHROMA_DIR", self.chroma_dir
        ), patch("src.vector_store.get_vector_store", return_value=fake_store), patch(
            "src.graph.run_assistant", side_effect=[mock_rag_result, mock_ticket_error]
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)

            header_markdown = "\n".join(m.value for m in at.main.markdown)
            self.assertIn("Knowledge Base RAG", header_markdown)
            self.assertIn("MCP Ticket Tool", header_markdown)

            # Submit RAG question -> renders citation cards with filename and page/type
            at.chat_input[0].set_value("What is the Wi-Fi password?").run()
            self.assertFalse(at.exception)
            markdown_values = "\n".join(m.value for m in at.main.markdown)
            self.assertIn("office_guide.pdf", markdown_values)
            self.assertIn("Page 4", markdown_values)
            self.assertIn("notes.txt", markdown_values)
            self.assertIn("TXT document", markdown_values)

            # Verify Light and Dark CSS modes both work with chat cards intact
            at.sidebar.button(key="theme_toggle_btn").click().run()
            self.assertFalse(at.exception)
            self.assertIn("--opspilot-bg: #F8FAFC;", "\n".join(h.value for h in at.html))
            light_markdown = "\n".join(m.value for m in at.main.markdown)
            self.assertIn("office_guide.pdf", light_markdown)

            at.sidebar.button(key="theme_toggle_btn").click().run()
            self.assertFalse(at.exception)
            self.assertIn("--opspilot-bg: #0B1020;", "\n".join(h.value for h in at.html))

            # Submit failed ticket request -> never shows green OPEN ticket confirmation card
            at.chat_input[0].set_value("Open a ticket for laptop screen").run()
            self.assertFalse(at.exception)
            markdown_after_error = "\n".join(m.value for m in at.main.markdown)
            self.assertNotIn("green-badge", markdown_after_error)
            self.assertIn("could not create the support ticket", markdown_after_error)

    def test_multiple_rag_and_ticket_turns_have_unique_card_keys(self) -> None:
        fake_store = MagicMock()
        rag_turn = {
            "question": "VPN setup?",
            "intent": "rag_qa",
            "answer": "Install Cisco AnyConnect.",
            "sources": [{"source": "vpn.pdf", "page": 1, "file_type": "pdf"}],
            "retrieved_docs": [],
            "needs_ticket": False,
            "ticket_details": {},
        }
        ticket_turn = {
            "question": "Open a ticket",
            "intent": "create_ticket",
            "answer": "Support ticket TKT-5555 created successfully.\n\nTitle: Issue",
            "sources": [],
            "retrieved_docs": [],
            "needs_ticket": True,
            "ticket_details": {
                "ticket_id": "TKT-5555",
                "title": "Issue",
                "status": "open",
                "message": "Support ticket TKT-5555 created successfully.",
            },
        }

        with patch("src.config.UPLOAD_DIR", self.upload_dir), patch(
            "src.config.CHROMA_DIR", self.chroma_dir
        ), patch("src.vector_store.get_vector_store", return_value=fake_store), patch(
            "src.graph.run_assistant", side_effect=[rag_turn, rag_turn, ticket_turn, ticket_turn]
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.chat_input[0].set_value("VPN setup?").run()
            at.chat_input[0].set_value("VPN again?").run()
            at.chat_input[0].set_value("Open ticket 1").run()
            at.chat_input[0].set_value("Open ticket 2").run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["messages"]), 8)

    def test_chat_export_empty_and_populated_conversation(self) -> None:
        fake_store = MagicMock()
        mock_graph_result = {
            "question": "How do I connect to VPN?",
            "intent": "rag_qa",
            "answer": "Open Cisco AnyConnect and log in with SSO.",
            "sources": [{"source": "vpn_guide.pdf", "page": 2, "file_type": "pdf"}],
            "retrieved_docs": [],
            "needs_ticket": False,
            "ticket_details": {},
        }

        with patch("src.config.UPLOAD_DIR", self.upload_dir), patch(
            "src.config.CHROMA_DIR", self.chroma_dir
        ), patch("src.vector_store.get_vector_store", return_value=fake_store), patch(
            "src.graph.run_assistant", return_value=mock_graph_result
        ), patch(
            "src.ui_helpers.format_chat_export", wraps=ui_helpers.format_chat_export
        ) as mock_export:
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)

            export_btn = at.download_button(key="export_chat_btn")
            self.assertEqual(export_btn.label, "Export Chat")
            self.assertTrue(export_btn.proto.disabled)
            mock_export.assert_called_with([])

            # Send a question -> export button enables immediately with formatted TXT data
            at.chat_input[0].set_value("How do I connect to VPN?").run()
            self.assertFalse(at.exception)
            export_btn_after = at.download_button(key="export_chat_btn")
            self.assertFalse(export_btn_after.proto.disabled)

            exported_messages = mock_export.call_args[0][0]
            self.assertEqual(len(exported_messages), 2)
            exported_text = ui_helpers.format_chat_export(exported_messages)
            self.assertIn("How do I connect to VPN?", exported_text)
            self.assertIn("Open Cisco AnyConnect and log in with SSO.", exported_text)
            self.assertIn("vpn_guide.pdf (Page 2)", exported_text)

            # Preserved chat history & source citations still visible in UI
            markdown_values = "\n".join(m.value for m in at.main.markdown)
            self.assertIn("vpn_guide.pdf", markdown_values)
            self.assertIn("Page 2", markdown_values)

            # Clearing chat disables Export Chat again cleanly
            at.sidebar.button(key="clear_chat_btn").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(at.download_button(key="export_chat_btn").proto.disabled)

    def test_support_ticket_dashboard_empty_populated_filtering_and_themes(self) -> None:
        ticket_store: list[dict[str, object]] = []
        sample_tickets = [
            {
                "ticket_id": "TKT-1001",
                "workspace_id": "ws-1",
                "title": "Laptop battery issue",
                "description": "Battery drains quickly on unplugged use.",
                "status": "open",
                "created_at": "2026-12-08T10:00:00+00:00",
            },
            {
                "ticket_id": "TKT-2002",
                "workspace_id": "ws-1",
                "title": "VPN password reset",
                "description": "Need Cisco AnyConnect password unlock.",
                "status": "closed",
                "created_at": "2026-12-09T09:15:00+00:00",
            },
            {
                "ticket_id": "TKT-3003",
                "workspace_id": "ws-1",
                "title": "Monitor flickering on dock",
                "description": "External monitor disconnects intermittently.",
                "status": "open",
                "created_at": "2026-12-09T14:30:00+00:00",
            },
        ]

        with patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": "ws-1", "name": "Default Workspace"},
        ), patch(
            "src.tickets.list_tickets",
            side_effect=lambda *_args, **_kwargs: [dict(item) for item in ticket_store],
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.sidebar.radio(key="active_page").set_value("Support Tickets").run()
            self.assertFalse(at.exception)
            self.assertEqual(at.title[0].value, "Support Tickets")
            self.assertEqual(at.session_state["active_workspace_id"], "ws-1")

            # Empty ticket storage state
            metric_values = {m.label: m.value for m in at.main.metric}
            self.assertEqual(metric_values["Total Tickets"], "0")
            self.assertEqual(metric_values["Open Tickets"], "0")
            self.assertEqual(metric_values["Latest Ticket ID"], "N/A")
            self.assertTrue(any("No support tickets found yet" in i.value for i in at.main.info))

            # Populate Supabase ticket store and click Refresh to reload tickets
            ticket_store.extend(sample_tickets)
            at.main.button(key="refresh_tickets_btn").click().run()
            self.assertFalse(at.exception)

            metric_values = {m.label: m.value for m in at.main.metric}
            self.assertEqual(metric_values["Total Tickets"], "3")
            self.assertEqual(metric_values["Open Tickets"], "2")
            self.assertEqual(metric_values["Latest Ticket ID"], "TKT-3003")

            card_markdown = "\n".join(m.value for m in at.main.markdown)
            self.assertIn("TKT-1001", card_markdown)
            self.assertIn("TKT-2002", card_markdown)
            self.assertIn("TKT-3003", card_markdown)
            self.assertIn("Monitor flickering on dock", card_markdown)
            self.assertTrue(any("2026-12-09 14:30 UTC" in c.value for c in at.main.caption))

            # Search filter narrows visible ticket cards
            at.main.text_input(key="ticket_search").set_value("VPN").run()
            self.assertFalse(at.exception)
            search_markdown = "\n".join(m.value for m in at.main.markdown)
            self.assertIn("TKT-2002", search_markdown)
            self.assertNotIn("TKT-1001", search_markdown)
            self.assertNotIn("TKT-3003", search_markdown)

            # Status filter narrows by open status after clearing search
            at.main.text_input(key="ticket_search").set_value("")
            at.main.selectbox(key="ticket_status_filter").select("Open").run()
            self.assertFalse(at.exception)
            open_markdown = "\n".join(m.value for m in at.main.markdown)
            self.assertIn("TKT-1001", open_markdown)
            self.assertIn("TKT-3003", open_markdown)
            self.assertNotIn("TKT-2002", open_markdown)

            # Toggle Light and Dark themes on the Dashboard page cleanly
            at.sidebar.button(key="theme_toggle_btn").click().run()
            self.assertFalse(at.exception)
            self.assertIn("--opspilot-bg: #F8FAFC;", "\n".join(h.value for h in at.html))
            self.assertIn("TKT-3003", "\n".join(m.value for m in at.main.markdown))

            at.sidebar.button(key="theme_toggle_btn").click().run()
            self.assertFalse(at.exception)
            self.assertIn("--opspilot-bg: #0B1020;", "\n".join(h.value for h in at.html))

    def test_welcome_screen_and_clickable_suggested_questions(self) -> None:
        fake_store = MagicMock()
        mock_graph_result = {
            "question": "How can I troubleshoot network issues?",
            "intent": "rag_qa",
            "answer": "Check Wi-Fi connection and reconnect to Cisco AnyConnect.",
            "sources": [{"source": "network_faq.pdf", "page": 1, "file_type": "pdf"}],
            "retrieved_docs": [],
            "needs_ticket": False,
            "ticket_details": {},
        }

        with patch("src.config.UPLOAD_DIR", self.upload_dir), patch(
            "src.config.CHROMA_DIR", self.chroma_dir
        ), patch("src.vector_store.get_vector_store", return_value=fake_store), patch(
            "src.graph.run_assistant", return_value=mock_graph_result
        ) as mock_run_assistant:
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)

            # Welcome screen + all 3 suggested question cards render while chat is empty
            self.assertIn("Welcome to OpsPilot AI!", "\n".join(h.value for h in at.html))
            self.assertEqual(
                at.main.button(key="suggestion_btn_0").label,
                "How do I reset my password?",
            )
            self.assertEqual(
                at.main.button(key="suggestion_btn_1").label,
                "How can I troubleshoot network issues?",
            )
            self.assertEqual(
                at.main.button(key="suggestion_btn_2").label,
                "How do I request IT support?",
            )

            # Clicking a suggestion card runs the existing LangGraph workflow once with no duplicates
            at.main.button(key="suggestion_btn_1").click().run()
            self.assertFalse(at.exception)
            mock_run_assistant.assert_called_once_with(
                question="How can I troubleshoot network issues?",
                vector_store=fake_store,
                workspace_id=TEST_WS_ID,
                require_workspace=True,
                ticket_creator=ANY,
            )
            self.assertEqual(len(at.session_state["messages"]), 2)
            self.assertEqual(
                at.session_state["messages"][0]["content"],
                "How can I troubleshoot network issues?",
            )

            markdown_values = "\n".join(m.value for m in at.main.markdown)
            self.assertIn(
                "Check Wi-Fi connection and reconnect to Cisco AnyConnect.",
                markdown_values,
            )
            self.assertIn("network_faq.pdf", markdown_values)
            self.assertIn("Page 1", markdown_values)
            self.assertFalse(at.download_button(key="export_chat_btn").proto.disabled)

    def test_dashboard_handles_malformed_entries_and_no_match_state(self) -> None:
        raw_rows = [
            None,
            "corrupted_entry",
            {
                "ticket_id": "TKT-9001",
                "title": "Keyboard replacement needed",
                "status": "open",
                "created_at": "2026-12-10T09:00:00+00:00",
            },
        ]

        with patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": "ws-1", "name": "Default Workspace"},
        ), patch("src.tickets.list_tickets", return_value=raw_rows):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.sidebar.radio(key="active_page").set_value("Support Tickets").run()
            self.assertFalse(at.exception)

            metric_values = {m.label: m.value for m in at.main.metric}
            self.assertEqual(metric_values["Total Tickets"], "1")
            self.assertEqual(metric_values["Open Tickets"], "1")
            self.assertEqual(metric_values["Latest Ticket ID"], "TKT-9001")

            at.main.text_input(key="ticket_search").set_value("no_such_ticket_xyz").run()
            self.assertFalse(at.exception)
            self.assertTrue(
                any(
                    "No support tickets match your current search or status filter." in i.value
                    for i in at.main.info
                )
            )

    def test_hero_sections_are_left_aligned_in_dark_and_light_modes(self) -> None:
        with patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": "ws-1", "name": "Default Workspace"},
        ), patch("src.tickets.list_tickets", return_value=[]):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)

            # AI Assistant hero elements render cleanly without the right-side tagline
            self.assertEqual(at.title[0].value, "OpsPilot AI")
            main_md = "\n".join(m.value for m in at.main.markdown)
            main_captions = "\n".join(c.value for c in at.main.caption)
            main_html = "\n".join(h.value for h in at.main.html)
            self.assertIn("Your Intelligent IT Support Assistant", main_md)
            self.assertIn("Knowledge Base RAG", main_md)
            self.assertIn("MCP Ticket Tool", main_md)
            self.assertIn("Ask questions, get grounded answers with source citations", main_captions)
            self.assertNotIn("opspilot-hero-tagline", main_html)

            # Switch to Light Mode and verify AI Assistant hero CSS remains applied
            at.sidebar.button(key="theme_toggle_btn").click().run()
            self.assertFalse(at.exception)
            light_css = "\n".join(h.value for h in at.html)
            self.assertIn("--opspilot-bg: #F8FAFC;", light_css)
            self.assertIn(".stApp .st-key-hero_banner,", light_css)
            self.assertIn("text-align: left;", light_css)

            # Navigate to Support Tickets and verify hero content in Light & Dark modes
            at.sidebar.radio(key="active_page").set_value("Support Tickets").run()
            self.assertFalse(at.exception)
            self.assertEqual(at.title[0].value, "Support Tickets")
            self.assertTrue(
                any(
                    "View, search, filter, and manage IT support tickets in your workspace."
                    in c.value
                    for c in at.main.caption
                )
            )
            self.assertIn("--opspilot-bg: #F8FAFC;", "\n".join(h.value for h in at.html))

            at.sidebar.button(key="theme_toggle_btn").click().run()
            self.assertFalse(at.exception)
            self.assertIn("--opspilot-bg: #0B1020;", "\n".join(h.value for h in at.html))

    def test_ticket_delete_confirmation_cancel_and_refresh(self) -> None:
        ticket_store = [
            {
                "ticket_id": "TKT-1001",
                "title": "Laptop battery issue",
                "description": "Battery drains quickly.",
                "status": "open",
                "created_at": "2026-12-08T10:00:00+00:00",
            },
            {
                "ticket_id": "TKT-2002",
                "title": "VPN password reset",
                "description": "Need Cisco AnyConnect reset.",
                "status": "closed",
                "created_at": "2026-12-09T09:15:00+00:00",
            },
            {
                "ticket_id": "TKT-3003",
                "title": "Monitor flickering on dock",
                "description": "Display disconnects intermittently.",
                "status": "open",
                "created_at": "2026-12-09T14:30:00+00:00",
            },
        ]

        def _delete_from_store(_session, ticket_id: str, **_kwargs) -> dict[str, str]:
            for idx, item in enumerate(ticket_store):
                if item.get("ticket_id") == ticket_id:
                    ticket_store.pop(idx)
                    return {
                        "ticket_id": ticket_id,
                        "message": f"Support ticket {ticket_id} deleted successfully.",
                    }
            raise ValueError(f"Ticket '{ticket_id}' was not found.")

        with patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": "ws-1", "name": "Default Workspace"},
        ), patch(
            "src.tickets.list_tickets",
            side_effect=lambda *_args, **_kwargs: [dict(item) for item in ticket_store],
        ), patch("src.tickets.delete_ticket", side_effect=_delete_from_store):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.sidebar.radio(key="active_page").set_value("Support Tickets").run()
            self.assertFalse(at.exception)

            # Clicking Delete shows confirmation ONLY for the selected ticket
            at.main.button(key="delete_ticket_btn_TKT-2002").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(
                any("TKT-2002" in w.value for w in at.main.warning)
            )
            button_keys = {btn.key for btn in at.main.button}
            self.assertIn("confirm_delete_btn_TKT-2002", button_keys)
            self.assertIn("cancel_delete_btn_TKT-2002", button_keys)
            self.assertNotIn("confirm_delete_btn_TKT-1001", button_keys)
            self.assertNotIn("confirm_delete_btn_TKT-3003", button_keys)

            # Cancelling keeps all tickets intact and closes the confirmation step
            at.main.button(key="cancel_delete_btn_TKT-2002").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(len(ticket_store), 3)
            self.assertNotIn(
                "confirm_delete_btn_TKT-2002", {btn.key for btn in at.main.button}
            )

            # Confirming deletion removes ONLY TKT-2002 and refreshes immediately
            at.main.button(key="delete_ticket_btn_TKT-2002").click().run()
            at.main.button(key="confirm_delete_btn_TKT-2002").click().run()
            self.assertFalse(at.exception)

            self.assertEqual([t["ticket_id"] for t in ticket_store], ["TKT-1001", "TKT-3003"])
            self.assertTrue(
                any(
                    "Support ticket TKT-2002 deleted successfully." in s.value
                    for s in at.main.success
                )
            )
            metric_values = {m.label: m.value for m in at.main.metric}
            self.assertEqual(metric_values["Total Tickets"], "2")
            self.assertEqual(metric_values["Open Tickets"], "2")
            self.assertEqual(metric_values["Latest Ticket ID"], "TKT-3003")

            card_markdown = "\n".join(m.value for m in at.main.markdown)
            self.assertIn("TKT-1001", card_markdown)
            self.assertIn("TKT-3003", card_markdown)
            self.assertNotIn("TKT-2002", card_markdown)

            # Light mode remains functional with remaining cards
            at.sidebar.button(key="theme_toggle_btn").click().run()
            self.assertFalse(at.exception)
            self.assertIn("--opspilot-bg: #F8FAFC;", "\n".join(h.value for h in at.html))

    def test_ticket_delete_missing_id_storage_error_and_last_ticket_empty_state(self) -> None:
        ticket_store = [
            {"title": "Corrupted ticket without ID", "status": "open"},
            {
                "ticket_id": "TKT-4004",
                "title": "Printer jam on 2nd floor",
                "status": "open",
                "created_at": "2026-12-10T10:00:00+00:00",
            },
        ]

        with patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": "ws-1", "name": "Default Workspace"},
        ), patch(
            "src.tickets.list_tickets",
            side_effect=lambda *_args, **_kwargs: [dict(item) for item in ticket_store],
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.sidebar.radio(key="active_page").set_value("Support Tickets").run()
            self.assertFalse(at.exception)

            # Ticket without an ID renders a safely disabled Delete button (rendered second after reversed order)
            self.assertTrue(at.main.button(key="delete_ticket_btn_row_1").proto.disabled)
            self.assertFalse(at.main.button(key="delete_ticket_btn_TKT-4004").proto.disabled)

            # Storage error during Confirm Delete shows a clear error banner and keeps ticket intact
            at.main.button(key="delete_ticket_btn_TKT-4004").click().run()
            with patch(
                "src.tickets.delete_ticket", side_effect=RuntimeError("Permission denied")
            ):
                at.main.button(key="confirm_delete_btn_TKT-4004").click().run()

            self.assertFalse(at.exception)
            self.assertTrue(
                any("Could not delete ticket TKT-4004: Permission denied" in e.value for e in at.main.error)
            )
            self.assertEqual(len(ticket_store), 2)

            # Replace storage with a single valid ticket, refresh, and delete the last remaining ticket
            ticket_store[:] = [
                {
                    "ticket_id": "TKT-4004",
                    "title": "Printer jam on 2nd floor",
                    "status": "open",
                    "created_at": "2026-12-10T10:00:00+00:00",
                }
            ]
            at.main.button(key="refresh_tickets_btn").click().run()
            at.main.button(key="delete_ticket_btn_TKT-4004").click().run()
            with patch(
                "src.tickets.delete_ticket",
                side_effect=lambda *_args, **_kwargs: (
                    ticket_store.clear(),
                    {"ticket_id": "TKT-4004", "message": "Support ticket TKT-4004 deleted successfully."},
                )[1],
            ):
                at.main.button(key="confirm_delete_btn_TKT-4004").click().run()

            self.assertFalse(at.exception)
            self.assertEqual(ticket_store, [])
            metric_values = {m.label: m.value for m in at.main.metric}
            self.assertEqual(metric_values["Total Tickets"], "0")
            self.assertEqual(metric_values["Open Tickets"], "0")
            self.assertEqual(metric_values["Latest Ticket ID"], "N/A")
            self.assertTrue(
                any("Support ticket TKT-4004 deleted successfully." in s.value for s in at.main.success)
            )
            self.assertTrue(any("No support tickets found yet" in i.value for i in at.main.info))

    def test_dashboard_create_ticket_update_status_and_ai_chat_ticket_persistence(self) -> None:
        ticket_store: list[dict[str, object]] = []

        def _create(_session, title: str, description: str, **_kwargs) -> dict[str, object]:
            clean_title = title.strip()
            clean_desc = description.strip()
            if not clean_title:
                raise ValueError("Ticket title cannot be empty.")
            if not clean_desc:
                raise ValueError("Ticket description cannot be empty.")
            ticket_id = f"TKT-{1000 + len(ticket_store) + 1}"
            row = {
                "ticket_id": ticket_id,
                "workspace_id": "ws-1",
                "created_by": "user-dashboard-1",
                "title": clean_title,
                "description": clean_desc,
                "status": "open",
                "created_at": f"2026-12-12T10:0{len(ticket_store)}:00+00:00",
            }
            ticket_store.append(row)
            return {**row, "message": f"Support ticket {ticket_id} created successfully."}

        def _update_status(_session, ticket_id: str, status: str, **_kwargs) -> dict[str, object]:
            for item in ticket_store:
                if item["ticket_id"] == ticket_id:
                    item["status"] = status
                    return {
                        **item,
                        "message": f"Support ticket {ticket_id} updated to {status.replace('_', ' ').title()}.",
                    }
            raise ValueError(f"Ticket '{ticket_id}' was not found.")

        fake_store = MagicMock()
        with patch("src.config.UPLOAD_DIR", self.upload_dir), patch(
            "src.config.CHROMA_DIR", self.chroma_dir
        ), patch("src.vector_store.get_vector_store", return_value=fake_store), patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": "ws-1", "name": "Default Workspace"},
        ), patch(
            "src.tickets.list_tickets",
            side_effect=lambda *_args, **_kwargs: [dict(item) for item in ticket_store],
        ), patch("src.tickets.create_ticket", side_effect=_create), patch(
            "src.tickets.update_ticket_status", side_effect=_update_status
        ):
            # 1. Create a ticket directly from AI Assistant via LangGraph's injected creator callback
            def _simulate_graph(question: str, ticket_creator=None, **_kwargs):
                created = ticket_creator(title="Outlook keeps crashing", description=question)
                return {
                    "question": question,
                    "intent": "create_ticket",
                    "answer": f"{created['message']}\n\nTitle: {created['title']}",
                    "sources": [],
                    "retrieved_docs": [],
                    "needs_ticket": True,
                    "ticket_details": created,
                }

            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            with patch("src.graph.run_assistant", side_effect=_simulate_graph):
                at.chat_input[0].set_value("Please open a ticket for Outlook crash").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(ticket_store), 1)
            self.assertEqual(ticket_store[0]["ticket_id"], "TKT-1001")

            # 2. Switch to Support Tickets, verify AI ticket appears, create another manually, and update status
            at.sidebar.radio(key="active_page").set_value("Support Tickets").run()
            self.assertFalse(at.exception)
            self.assertIn("TKT-1001", "\n".join(m.value for m in at.main.markdown))

            at.text_input(key="new_ticket_title").set_value("Dock audio disconnected")
            at.text_area(key="new_ticket_description").set_value("USB-C dock drops headset mic.")
            at.form("create_ticket_form").form_submit_button[0].click().run()
            self.assertFalse(at.exception)
            self.assertEqual(len(ticket_store), 2)
            self.assertIn("TKT-1002", "\n".join(m.value for m in at.main.markdown))

            at.main.selectbox(key="status_select_TKT-1002").select("in_progress").run()
            at.main.button(key="update_status_btn_TKT-1002").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(ticket_store[1]["status"], "in_progress")
            self.assertTrue(any("In Progress" in s.value for s in at.main.success))

            # 3. Filter by "In Progress" shows TKT-1002 cleanly
            at.main.selectbox(key="ticket_status_filter").select("In Progress").run()
            self.assertFalse(at.exception)
            filtered_md = "\n".join(m.value for m in at.main.markdown)
            self.assertIn("TKT-1002", filtered_md)
            self.assertNotIn("TKT-1001", filtered_md)

    def test_untrusted_workspace_id_in_session_state_is_rejected(self) -> None:
        with patch(
            "src.tickets.resolve_authorized_workspace",
            side_effect=PermissionError("You do not have access to the selected workspace."),
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.session_state["active_workspace_id"] = "ws-other-user"
            at.session_state["active_page"] = "Support Tickets"
            at.run()

        self.assertFalse(at.exception)
        self.assertTrue(
            any(
                "You do not have access to the selected workspace." in e.value
                for e in at.main.error
            )
        )
        self.assertEqual(len(at.main.metric), 0)

    def test_rag_upload_and_chat_fail_closed_on_unauthorized_workspace(self) -> None:
        with patch("src.config.UPLOAD_DIR", self.upload_dir), patch(
            "src.config.CHROMA_DIR", self.chroma_dir
        ), patch(
            "src.tickets.resolve_authorized_workspace",
            side_effect=PermissionError("You do not have access to the selected workspace."),
        ), patch("src.vector_store.add_documents") as mock_add_docs, patch(
            "src.graph.run_assistant"
        ) as mock_run_assistant:
            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.session_state["active_workspace_id"] = "ws-unauthorized"
            at.run()

            at.sidebar.file_uploader(key="doc_uploader").upload(
                "secret.txt",
                b"Confidential VPN credentials",
                "text/plain",
            )
            at.sidebar.button(key="process_docs_btn").click().run()
            self.assertFalse(at.exception)
            mock_add_docs.assert_not_called()
            self.assertFalse((self.upload_dir / "ws-unauthorized" / "secret.txt").exists())
            self.assertTrue(
                any(
                    "You do not have access to the selected workspace." in e.value
                    for e in at.sidebar.error
                )
            )

            at.chat_input[0].set_value("What are the VPN credentials?").run()
            self.assertFalse(at.exception)
            mock_run_assistant.assert_not_called()
            self.assertTrue(
                any(
                    "You do not have access to the selected workspace." in e.value
                    for e in at.main.error
                )
            )

    def test_multi_workspace_rag_isolation_dedup_and_legacy_exclusion_e2e(self) -> None:
        class _VpnEmbeddings(Embeddings):
            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return [self.embed_query(text) for text in texts]

            def embed_query(self, text: str) -> list[float]:
                lower = text.lower()
                return [1.0 if "vpn" in lower else 0.0, 1.0]

        real_store = vector_store.get_vector_store(
            persist_directory=self.chroma_dir,
            collection_name="test_multi_tenant_e2e",
            embeddings=_VpnEmbeddings(),
        )
        try:
            # Seed a legacy untagged chunk (no workspace_id) before any workspace upload.
            vector_store.add_documents(
                [
                    Document(
                        page_content="Legacy global VPN password is legacy-secret.",
                        metadata={"source": "legacy_guide.txt", "file_type": "txt"},
                    )
                ],
                vector_store=real_store,
            )

            backend = _FakeAppSupabaseBackend()
            active_ws = {"id": ALPHA_WS_ID, "name": "Workspace Alpha"}

            def _fake_llm_factory(*_args, **_kwargs):
                def _invoke(messages):
                    text = "\n".join(getattr(m, "content", "") for m in messages)
                    if "classify" in text.lower() or "rag_qa or create_ticket" in text.lower():
                        return AIMessage(content="rag_qa")
                    if "alpha-gateway.local" in text:
                        return AIMessage(content="Use alpha-gateway.local from shared_vpn.txt.")
                    if "beta-gateway.local" in text:
                        return AIMessage(content="Use beta-gateway.local from shared_vpn.txt.")
                    return AIMessage(content=rag_chain.NO_CONTEXT_MESSAGE)

                return SimpleNamespace(invoke=_invoke)

            with patch("src.config.UPLOAD_DIR", self.upload_dir), patch(
                "src.config.CHROMA_DIR", self.chroma_dir
            ), patch(
                "src.supabase_client.create_supabase_client",
                side_effect=backend.client_factory,
            ), patch(
                "src.documents.list_document_metadata",
                side_effect=_REAL_LIST_DOCUMENT_METADATA,
            ), patch(
                "src.documents.hydrate_workspace_documents",
                side_effect=_REAL_HYDRATE_WORKSPACE_DOCUMENTS,
            ), patch(
                "src.vector_store.get_vector_store", return_value=real_store
            ), patch(
                "src.graph.get_llm", side_effect=_fake_llm_factory
            ), patch("src.rag_chain.get_llm", side_effect=_fake_llm_factory), patch(
                "src.tickets.resolve_authorized_workspace",
                side_effect=lambda *_args, **_kwargs: dict(active_ws),
            ):
                # 1. Workspace Alpha uploads shared_vpn.txt via persistent Storage and retrieves only Alpha content.
                at = AppTest.from_file(APP_PATH, default_timeout=15).run()
                at.sidebar.file_uploader(key="doc_uploader").upload(
                    "shared_vpn.txt",
                    b"Workspace Alpha VPN gateway is alpha-gateway.local.",
                    "text/plain",
                )
                at.sidebar.button(key="process_docs_btn").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(
                    list(self.upload_dir.rglob("*")) if self.upload_dir.exists() else [],
                    [],
                )
                self.assertEqual(len(backend.rows), 1)
                self.assertEqual(backend.rows[0]["workspace_id"], ALPHA_WS_ID)
                self.assertIn("shared_vpn.txt", "\n".join(m.value for m in at.sidebar.markdown))

                at.chat_input[0].set_value("How do I connect to VPN?").run()
                self.assertFalse(at.exception)
                alpha_md = "\n".join(m.value for m in at.main.markdown)
                self.assertIn("alpha-gateway.local", alpha_md)
                self.assertNotIn("legacy-secret", alpha_md)
                self.assertNotIn("legacy_guide.txt", alpha_md)

                # 2. Switch workspace to Beta: Alpha sidebar docs hidden, same filename uploads cleanly.
                active_ws = {"id": BETA_WS_ID, "name": "Workspace Beta"}
                at.session_state["active_workspace_id"] = BETA_WS_ID
                at.run()
                self.assertNotIn("shared_vpn.txt", "\n".join(m.value for m in at.sidebar.markdown))

                at.sidebar.file_uploader(key="doc_uploader").upload(
                    "shared_vpn.txt",
                    b"Workspace Beta VPN gateway is beta-gateway.local.",
                    "text/plain",
                )
                at.sidebar.button(key="process_docs_btn").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(len(backend.rows), 2)
                self.assertTrue(any("Added 1 chunk(s)" in s.value for s in at.sidebar.success))

                at.chat_input[0].set_value("How do I connect to VPN?").run()
                self.assertFalse(at.exception)
                latest_assistant_content = at.session_state["messages"][-1]["content"]
                self.assertIn("beta-gateway.local", latest_assistant_content)
                self.assertNotIn("alpha-gateway.local", latest_assistant_content)
                self.assertNotIn("legacy-secret", latest_assistant_content)

                # 3. Switch to empty workspace Gamma: must return NO_CONTEXT_MESSAGE, not Alpha/Beta/legacy.
                active_ws = {"id": GAMMA_WS_ID, "name": "Workspace Gamma"}
                at.session_state["active_workspace_id"] = GAMMA_WS_ID
                at.chat_input[0].set_value("How do I connect to VPN?").run()
                self.assertFalse(at.exception)
                gamma_last_msg = at.session_state["messages"][-1]
                self.assertEqual(gamma_last_msg["content"], rag_chain.NO_CONTEXT_MESSAGE)
                self.assertEqual(gamma_last_msg["sources"], [])
        finally:
            st.cache_resource.clear()
            real_store._client.close()
            real_store = None
            SharedSystemClient.clear_system_cache()
            gc.collect()

    def test_groq_key_resolves_from_streamlit_secrets_fallback(self) -> None:
        with patch("src.config.GROQ_API_KEY", ""), patch.dict(
            os.environ, {"GROQ_API_KEY": ""}, clear=False
        ), patch("streamlit.secrets", new={"GROQ_API_KEY": "gsk_from_secrets_ui"}):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()

        self.assertFalse(at.exception)
        self.assertFalse(any("GROQ_API_KEY" in w.value for w in at.sidebar.warning))
        sidebar_html = "\n".join(h.value for h in at.sidebar.html)
        self.assertIn("Groq API Connected", sidebar_html)

    def test_upload_hardening_rejects_invalid_uploads_before_disk_write_and_cleans_failures(
        self,
    ) -> None:
        backend = _FakeAppSupabaseBackend()
        fake_store = MagicMock()

        with patch("src.config.UPLOAD_DIR", self.upload_dir), patch(
            "src.config.CHROMA_DIR", self.chroma_dir
        ), patch("src.config.GROQ_API_KEY", "gsk_test_key"), patch.dict(
            os.environ, {"GROQ_API_KEY": "gsk_test_key"}, clear=False
        ), patch(
            "src.config.MAX_UPLOAD_FILE_MB", 1
        ), patch(
            "src.config.MAX_UPLOAD_FILE_BYTES", 128
        ), patch(
            "src.config.MAX_UPLOAD_FILES", 2
        ), patch(
            "src.supabase_client.create_supabase_client", side_effect=backend.client_factory
        ), patch(
            "src.documents.list_document_metadata",
            side_effect=_REAL_LIST_DOCUMENT_METADATA,
        ), patch(
            "src.vector_store.get_vector_store", return_value=fake_store
        ):
            # 1. Path traversal, oversized files, and excess batch counts reject BEFORE Storage upload or disk writes.
            with patch(
                "src.documents.upload_workspace_document",
                side_effect=AssertionError("upload_workspace_document must not be called"),
            ), patch.object(
                Path, "write_bytes", side_effect=AssertionError("write_bytes must not be called")
            ):
                for bad_pair in (
                    (("../../escape.txt", b"escape attempt"), ("..\\windows_escape.pdf", b"%PDF-1.4 fake")),
                    (("/etc/passwd.txt", b"passwd attempt"), ("subdir/guide.txt", b"nested path")),
                    (("my..guide.txt", b"dot traversal"), (".txt", b"hidden dotfile")),
                ):
                    at_bad = AppTest.from_file(APP_PATH, default_timeout=15).run()
                    for bad_name, content in bad_pair:
                        at_bad.sidebar.file_uploader(key="doc_uploader").upload(
                            bad_name, content, "text/plain"
                        )
                    at_bad.sidebar.button(key="process_docs_btn").click().run()
                    self.assertFalse(at_bad.exception)
                    self.assertEqual(len(at_bad.sidebar.error), 2)

                # Unsupported extensions and colon/drive names are blocked at upload time too.
                for ext_name, ext_bytes in (
                    ("payload.exe", b"MZ"),
                    ("notes.md", b"# markdown"),
                    (".env", b"SECRET=1"),
                    ("bad:name.txt", b"colon char"),
                ):
                    at_ext = AppTest.from_file(APP_PATH, default_timeout=15).run()
                    at_ext.sidebar.file_uploader(key="doc_uploader").upload(
                        ext_name, ext_bytes, "application/octet-stream"
                    )
                    at_ext.run()
                    self.assertTrue(
                        any("Invalid file extension" in e.message for e in at_ext.exception)
                    )

                # 2. Oversized file rejected before Storage upload.
                at_big = AppTest.from_file(APP_PATH, default_timeout=15).run()
                at_big.sidebar.file_uploader(key="doc_uploader").upload(
                    "huge.txt", b"A" * 200, "text/plain"
                )
                at_big.sidebar.button(key="process_docs_btn").click().run()
                self.assertFalse(at_big.exception)
                self.assertTrue(
                    any("exceeds the maximum allowed size" in e.value for e in at_big.sidebar.error)
                )

                # 3. Exceeding MAX_UPLOAD_FILES rejects batch before any Storage upload.
                at_many = AppTest.from_file(APP_PATH, default_timeout=15).run()
                for idx in range(3):
                    at_many.sidebar.file_uploader(key="doc_uploader").upload(
                        f"doc_{idx}.txt", b"Valid short text", "text/plain"
                    )
                at_many.sidebar.button(key="process_docs_btn").click().run()
                self.assertFalse(at_many.exception)
                self.assertTrue(
                    any("Too many files selected" in e.value for e in at_many.sidebar.error)
                )

            self.assertFalse(self.upload_dir.exists())
            self.assertEqual(backend.objects, {})
            self.assertEqual(backend.rows, [])

            # 4. Corrupt PDF never reaches Storage while valid TXT in the same batch succeeds.
            with patch("src.vector_store.add_documents", return_value=["id-1"]):
                at_partial = AppTest.from_file(APP_PATH, default_timeout=15).run()
                at_partial.sidebar.file_uploader(key="doc_uploader").upload(
                    "good.txt", b"Restart AnyConnect client.", "text/plain"
                )
                at_partial.sidebar.file_uploader(key="doc_uploader").upload(
                    "corrupt.pdf", b"not a valid pdf binary", "application/pdf"
                )
                at_partial.sidebar.button(key="process_docs_btn").click().run()

            self.assertFalse(at_partial.exception)
            self.assertEqual([row["filename"] for row in backend.rows], ["good.txt"])
            self.assertEqual(len(backend.objects), 1)
            self.assertTrue(any("Added 1 chunk(s)" in s.value for s in at_partial.sidebar.success))
            self.assertTrue(any("corrupt.pdf" in e.value for e in at_partial.sidebar.error))

            # 5. Vector store indexing failure rolls back uploaded Storage blob + metadata row cleanly.
            backend.rows.clear()
            backend.objects.clear()
            with patch(
                "src.vector_store.add_documents",
                side_effect=RuntimeError("Unable to save document chunks right now."),
            ), patch(
                "src.vector_store.delete_document_chunks",
                return_value=0,
            ):
                at_vs_fail = AppTest.from_file(APP_PATH, default_timeout=15).run()
                at_vs_fail.sidebar.file_uploader(key="doc_uploader").upload(
                    "rollback.txt", b"Reset VPN credentials.", "text/plain"
                )
                at_vs_fail.sidebar.button(key="process_docs_btn").click().run()

            self.assertFalse(at_vs_fail.exception)
            self.assertEqual(backend.objects, {})
            self.assertEqual(backend.rows, [])
            self.assertEqual(at_vs_fail.session_state["indexed_files"], {})
            self.assertTrue(
                any("Unable to save document chunks" in e.value for e in at_vs_fail.sidebar.error)
            )
            self.assertFalse(any("Added " in s.value for s in at_vs_fail.sidebar.success))

    def test_cold_start_hydration_before_rag_and_workspace_scoped_hydration(self) -> None:
        class _ColdStartEmbeddings(Embeddings):
            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return [self.embed_query(t) for t in texts]

            def embed_query(self, text: str) -> list[float]:
                lower = text.lower()
                return [1.0 if "vpn" in lower else 0.0, 1.0 if "beta" in lower else 0.0]

        real_store = vector_store.get_vector_store(
            persist_directory=self.chroma_dir,
            collection_name="test_cold_start_ui",
            embeddings=_ColdStartEmbeddings(),
        )
        backend = _FakeAppSupabaseBackend()
        active_ws = {"id": ALPHA_WS_ID, "name": "Workspace Alpha"}

        def _fake_llm_factory(*_args, **_kwargs):
            def _invoke(messages):
                text = "\n".join(getattr(m, "content", "") for m in messages)
                if "classify" in text.lower() or "rag_qa or create_ticket" in text.lower():
                    return AIMessage(content="rag_qa")
                if "vpn-alpha-cold.internal" in text:
                    return AIMessage(content="Alpha VPN host is vpn-alpha-cold.internal.")
                if "beta-only.internal" in text:
                    return AIMessage(content="Beta server is beta-only.internal.")
                return AIMessage(content=rag_chain.NO_CONTEXT_MESSAGE)

            return SimpleNamespace(invoke=_invoke)

        try:
            with patch("src.supabase_client.create_supabase_client", side_effect=backend.client_factory):
                documents.upload_workspace_document(
                    self.auth_session,
                    ALPHA_WS_ID,
                    "alpha_cold.pdf",
                    _make_pdf_bytes(["Alpha VPN portal is vpn-alpha-cold.internal."]),
                    chunk_count=1,
                )
                documents.upload_workspace_document(
                    self.auth_session,
                    BETA_WS_ID,
                    "beta_cold.txt",
                    b"Beta secret server is beta-only.internal.",
                    chunk_count=1,
                )

            # Confirm ChromaDB starts completely empty (simulating Cloud restart).
            self.assertEqual(vector_store.get_indexed_document_hashes(ALPHA_WS_ID, vector_store=real_store), {})
            self.assertEqual(vector_store.get_indexed_document_hashes(BETA_WS_ID, vector_store=real_store), {})

            with patch("src.config.CHROMA_DIR", self.chroma_dir), patch(
                "src.supabase_client.create_supabase_client", side_effect=backend.client_factory
            ), patch(
                "src.documents.list_document_metadata", side_effect=_REAL_LIST_DOCUMENT_METADATA
            ), patch(
                "src.documents.hydrate_workspace_documents", wraps=_REAL_HYDRATE_WORKSPACE_DOCUMENTS
            ) as spy_hydrate, patch(
                "src.documents.reconcile_workspace_orphaned_objects",
                side_effect=AssertionError("reconcile_workspace_orphaned_objects must not run automatically"),
            ), patch(
                "src.tickets.resolve_authorized_workspace",
                side_effect=lambda *_a, **_kw: dict(active_ws),
            ), patch(
                "src.vector_store.get_vector_store", return_value=real_store
            ), patch(
                "src.graph.get_llm", side_effect=_fake_llm_factory
            ), patch(
                "src.rag_chain.get_llm", side_effect=_fake_llm_factory
            ):
                # 1. Page load lists Alpha doc in sidebar WITHOUT eager Storage download/hydration.
                at = AppTest.from_file(APP_PATH, default_timeout=15).run()
                self.assertFalse(at.exception)
                self.assertIn("alpha_cold.pdf", "\n".join(m.value for m in at.sidebar.markdown))
                self.assertNotIn("beta_cold.txt", "\n".join(m.value for m in at.sidebar.markdown))
                spy_hydrate.assert_not_called()
                self.assertEqual(backend.download_calls, [])

                # 2. First chat question in Alpha hydrates ONLY Alpha before RAG retrieval.
                at.chat_input[0].set_value("What is the Alpha VPN host?").run()
                self.assertFalse(at.exception)
                spy_hydrate.assert_called_once_with(
                    self.auth_session, ALPHA_WS_ID, vector_store=real_store
                )
                self.assertEqual(len(backend.download_calls), 1)
                self.assertIn(ALPHA_WS_ID, backend.download_calls[0])
                self.assertEqual(
                    vector_store.get_indexed_document_hashes(BETA_WS_ID, vector_store=real_store),
                    {},
                )
                alpha_reply = at.session_state["messages"][-1]
                self.assertIn("vpn-alpha-cold.internal", alpha_reply["content"])
                self.assertEqual(
                    alpha_reply["sources"],
                    [{"source": "alpha_cold.pdf", "page": 1, "file_type": "pdf"}],
                )

                # 3. Second chat question in Alpha does not unnecessarily re-run hydration.
                at.chat_input[0].set_value("Repeat Alpha VPN question").run()
                self.assertFalse(at.exception)
                self.assertEqual(spy_hydrate.call_count, 1)
                self.assertEqual(len(backend.download_calls), 1)

                # 4. Switching to Beta hydrates ONLY Beta on Beta's first chat turn.
                active_ws = {"id": BETA_WS_ID, "name": "Workspace Beta"}
                at.session_state["active_workspace_id"] = BETA_WS_ID
                at.chat_input[0].set_value("What is the Beta server?").run()
                self.assertFalse(at.exception)
                self.assertEqual(spy_hydrate.call_count, 2)
                self.assertEqual(spy_hydrate.call_args.args[1], BETA_WS_ID)
                self.assertEqual(len(backend.download_calls), 2)
                self.assertIn(BETA_WS_ID, backend.download_calls[1])
                self.assertIn("beta-only.internal", at.session_state["messages"][-1]["content"])
        finally:
            st.cache_resource.clear()
            real_store._client.close()
            real_store = None
            SharedSystemClient.clear_system_cache()
            gc.collect()

    def test_sidebar_knowledge_base_listing_and_document_deletion_ui(self) -> None:
        class _StaticEmbeddings(Embeddings):
            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return [[1.0, 0.0] for _ in texts]

            def embed_query(self, text: str) -> list[float]:
                return [1.0, 0.0]

        real_store = vector_store.get_vector_store(
            persist_directory=self.chroma_dir,
            collection_name="test_kb_delete_ui",
            embeddings=_StaticEmbeddings(),
        )
        backend = _FakeAppSupabaseBackend()
        doc_pdf_id = "dddddddd-dddd-4ddd-8ddd-111111111111"
        doc_txt_id = "eeeeeeee-eeee-4eee-8eee-222222222222"
        doc_beta_id = "ffffffff-ffff-4fff-8fff-333333333333"

        try:
            with patch(
                "src.supabase_client.create_supabase_client", side_effect=backend.client_factory
            ), patch(
                "src.documents.list_document_metadata", side_effect=_REAL_LIST_DOCUMENT_METADATA
            ), patch(
                "src.tickets.resolve_authorized_workspace",
                side_effect=lambda _s, workspace_id=None, **_kw: {
                    "id": workspace_id or ALPHA_WS_ID,
                    "name": "Test Workspace",
                },
            ):
                pdf_row = documents.upload_workspace_document(
                    self.auth_session,
                    ALPHA_WS_ID,
                    "guide.pdf",
                    _make_pdf_bytes(["Guide PDF content"]),
                    document_id=doc_pdf_id,
                    chunk_count=1,
                )
                txt_row = documents.upload_workspace_document(
                    self.auth_session,
                    ALPHA_WS_ID,
                    "notes.txt",
                    b"Notes TXT content",
                    document_id=doc_txt_id,
                    chunk_count=1,
                )
                beta_row = documents.upload_workspace_document(
                    self.auth_session,
                    BETA_WS_ID,
                    "beta_only.txt",
                    b"Beta secret doc",
                    document_id=doc_beta_id,
                    chunk_count=1,
                )
                _REAL_HYDRATE_WORKSPACE_DOCUMENTS(
                    self.auth_session, ALPHA_WS_ID, vector_store=real_store
                )
                _REAL_HYDRATE_WORKSPACE_DOCUMENTS(
                    self.auth_session, BETA_WS_ID, vector_store=real_store
                )

            with patch("src.config.CHROMA_DIR", self.chroma_dir), patch(
                "src.supabase_client.create_supabase_client", side_effect=backend.client_factory
            ), patch(
                "src.documents.list_document_metadata", side_effect=_REAL_LIST_DOCUMENT_METADATA
            ), patch(
                "src.tickets.resolve_authorized_workspace",
                return_value={"id": ALPHA_WS_ID, "name": "Workspace Alpha"},
            ), patch(
                "src.vector_store.get_vector_store", return_value=real_store
            ):
                at = AppTest.from_file(APP_PATH, default_timeout=15).run()
                self.assertFalse(at.exception)

                sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
                sidebar_cap = "\n".join(c.value for c in at.sidebar.caption)
                self.assertIn("Workspace Documents (2)", sidebar_cap)
                self.assertIn("guide.pdf", sidebar_md)
                self.assertIn("notes.txt", sidebar_md)
                self.assertIn("PDF · 2026-12-13", sidebar_cap)
                self.assertIn("TXT · 2026-12-13", sidebar_cap)
                self.assertNotIn("beta_only.txt", sidebar_md)

                # Delete guide.pdf: deletes Storage blob, DB row, and Chroma chunks ONLY for guide.pdf.
                at.sidebar.button(key=f"delete_doc_btn_{doc_pdf_id}").click().run()
                self.assertFalse(at.exception)
                self.assertTrue(
                    any("Deleted 'guide.pdf' from the workspace Knowledge Base." in s.value for s in at.sidebar.success)
                )
                self.assertIn("Workspace Documents (1)", "\n".join(c.value for c in at.sidebar.caption))
                self.assertNotIn("guide.pdf", "\n".join(m.value for m in at.sidebar.markdown))
                self.assertIn("notes.txt", "\n".join(m.value for m in at.sidebar.markdown))
                self.assertNotIn((documents.DOCUMENT_STORAGE_BUCKET, pdf_row["storage_path"]), backend.objects)
                self.assertIn((documents.DOCUMENT_STORAGE_BUCKET, txt_row["storage_path"]), backend.objects)
                self.assertIn((documents.DOCUMENT_STORAGE_BUCKET, beta_row["storage_path"]), backend.objects)
                self.assertEqual(
                    vector_store.get_indexed_document_hashes(ALPHA_WS_ID, vector_store=real_store),
                    {doc_txt_id: {txt_row["sha256_hash"]}},
                )
                self.assertEqual(
                    vector_store.get_indexed_document_hashes(BETA_WS_ID, vector_store=real_store),
                    {doc_beta_id: {beta_row["sha256_hash"]}},
                )

                # Unsafe internal path in delete error is sanitized cleanly in UI.
                with patch(
                    "src.documents.delete_workspace_document_and_chunks",
                    side_effect=RuntimeError("workspace-documents/secret/path Bearer tok_secret"),
                ):
                    at.sidebar.button(key=f"delete_doc_btn_{doc_txt_id}").click().run()
                self.assertFalse(at.exception)
                err_text = "\n".join(e.value for e in at.sidebar.error)
                self.assertIn("Unable to delete document right now", err_text)
                self.assertNotIn("workspace-documents/", err_text)
                self.assertNotIn("tok_secret", err_text)

                # SessionExpiredError during delete triggers logout/auth-gate cleanly.
                with patch(
                    "src.auth.restore_or_verify_session",
                    side_effect=lambda sess, **_kw: (sess, None) if sess else (None, None),
                ), patch(
                    "src.documents.delete_workspace_document_and_chunks",
                    side_effect=auth.SessionExpiredError("Your session has expired."),
                ):
                    at.sidebar.button(key=f"delete_doc_btn_{doc_txt_id}").click().run()
                self.assertFalse(at.exception)
                self.assertIsNone(at.session_state["auth_session"])
                self.assertEqual(len(at.chat_input), 0)
                self.assertTrue(
                    any("expired" in w.value.lower() for w in at.main.warning)
                )
        finally:
            st.cache_resource.clear()
            real_store._client.close()
            real_store = None
            SharedSystemClient.clear_system_cache()
            gc.collect()


class TestStreamlitAuthentication(unittest.TestCase):
    """Verify auth gate, signup, login, logout, missing config, and user isolation."""

    def setUp(self) -> None:
        st.cache_resource.clear()

    def tearDown(self) -> None:
        st.cache_resource.clear()

    def test_unauthenticated_blocked_and_missing_supabase_config(self) -> None:
        with patch.dict(
            os.environ, {"SUPABASE_URL": "", "SUPABASE_KEY": ""}, clear=False
        ), patch("src.config._read_streamlit_secret", return_value=""):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)
            self.assertEqual(at.title[0].value, "OpsPilot AI")
            self.assertTrue(
                any(
                    "SUPABASE_URL" in w.value
                    for w in at.main.warning
                )
            )
            self.assertTrue(at.form("login_form").form_submit_button[0].proto.disabled)
            self.assertTrue(at.form("signup_form").form_submit_button[0].proto.disabled)

            # Dashboard controls must remain completely inaccessible
            self.assertEqual(len(at.chat_input), 0)
            self.assertEqual(len(at.sidebar.radio), 0)
            self.assertEqual(len(at.sidebar.file_uploader), 0)
            self.assertEqual(len(at.main.metric), 0)

            # Theme toggle works on login screen without bypassing auth gate
            at.sidebar.button(key="theme_toggle_btn").click().run()
            self.assertFalse(at.exception)
            self.assertIn("--opspilot-bg: #F8FAFC;", "\n".join(h.value for h in at.html))
            self.assertEqual(len(at.chat_input), 0)

    def test_signup_login_invalid_credentials_and_logout_cleanup(self) -> None:
        mock_client = MagicMock()
        mock_client.auth = MagicMock()
        mock_client.postgrest = MagicMock()

        def _sign_in(creds: dict[str, str]):
            if creds["email"] == "alice@company.com" and creds["password"] == "Secret123!":
                return SimpleNamespace(
                    user=SimpleNamespace(id="uid-alice", email="alice@company.com"),
                    session=SimpleNamespace(
                        access_token="jwt_alice_secret_token",
                        refresh_token="ref_alice_secret",
                        expires_at=9999999999,
                        user=SimpleNamespace(id="uid-alice", email="alice@company.com"),
                    ),
                )
            raise RuntimeError("Invalid login credentials")

        mock_client.auth.sign_in_with_password.side_effect = _sign_in
        mock_client.auth.sign_up.return_value = SimpleNamespace(
            user=SimpleNamespace(id="uid-new", email="newuser@company.com"),
            session=None,
        )
        mock_client.auth.get_user.side_effect = lambda jwt: SimpleNamespace(
            user=SimpleNamespace(id="uid-alice", email="alice@company.com")
            if jwt == "jwt_alice_secret_token"
            else None
        )

        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "https://demo.supabase.co",
                "SUPABASE_KEY": "sb_publishable_demo_key",
            },
            clear=False,
        ), patch(
            "src.supabase_client.create_supabase_client", return_value=mock_client
        ), patch(
            "src.tickets.ensure_default_workspace",
            return_value={"id": "ws-alice-default", "name": "Default Workspace"},
        ) as mock_ensure_ws:
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.chat_input), 0)

            # Invalid credentials show user-friendly error and stay blocked
            at.text_input(key="login_email").set_value("alice@company.com")
            at.text_input(key="login_password").set_value("WrongPass")
            at.form("login_form").form_submit_button[0].click().run()
            self.assertFalse(at.exception)
            self.assertTrue(
                any("Invalid email or password." in e.value for e in at.main.error)
            )
            self.assertEqual(len(at.chat_input), 0)

            # Sign Up with email confirmation shows success info and stays gated
            at.text_input(key="signup_email").set_value("newuser@company.com")
            at.text_input(key="signup_password").set_value("NewPass123!")
            at.text_input(key="signup_confirm").set_value("NewPass123!")
            at.form("signup_form").form_submit_button[0].click().run()
            self.assertFalse(at.exception)
            self.assertTrue(
                any("confirm your address" in s.value for s in at.main.success)
            )
            self.assertEqual(len(at.chat_input), 0)

            # Valid login unlocks dashboard cleanly without leaking tokens/passwords
            at.text_input(key="login_email").set_value("alice@company.com")
            at.text_input(key="login_password").set_value("Secret123!")
            at.form("login_form").form_submit_button[0].click().run()
            self.assertFalse(at.exception)
            mock_ensure_ws.assert_called_once()
            self.assertEqual(at.session_state["active_workspace_id"], "ws-alice-default")
            self.assertGreater(len(at.chat_input), 0)
            self.assertIn("alice@company.com", "\n".join(m.value for m in at.sidebar.markdown))
            self.assertNotIn("login_password", at.session_state)
            self.assertNotIn("signup_password", at.session_state)
            rendered_text = "\n".join(m.value for m in at.markdown)
            self.assertNotIn("jwt_alice_secret_token", rendered_text)
            self.assertNotIn("Secret123!", rendered_text)

            # Seed conversation state, then Logout must clear everything and block access
            at.session_state["messages"] = [{"role": "user", "content": "Private question"}]
            at.sidebar.button(key="logout_btn").click().run()
            self.assertFalse(at.exception)
            self.assertIsNone(at.session_state["auth_session"])
            self.assertIsNone(at.session_state["active_workspace_id"])
            self.assertEqual(at.session_state["messages"], [])
            self.assertEqual(at.session_state["indexed_files"], {})
            self.assertEqual(len(at.chat_input), 0)
            self.assertTrue(
                any("logged out safely" in i.value for i in at.main.info)
            )

    def test_tampered_session_rejected_and_multiuser_isolation(self) -> None:
        mock_client = MagicMock()
        mock_client.auth = MagicMock()

        def _get_user(jwt: str):
            if jwt == "jwt_alice":
                return SimpleNamespace(
                    user=SimpleNamespace(id="uid-a", email="alice@company.com")
                )
            if jwt == "jwt_bob":
                return SimpleNamespace(
                    user=SimpleNamespace(id="uid-b", email="bob@company.com")
                )
            raise RuntimeError("Invalid JWT")

        mock_client.auth.get_user.side_effect = _get_user
        mock_client.auth.refresh_session.side_effect = RuntimeError("Refresh failed")

        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "https://demo.supabase.co",
                "SUPABASE_KEY": "sb_publishable_demo_key",
            },
            clear=False,
        ), patch(
            "src.supabase_client.create_supabase_client", return_value=mock_client
        ), patch(
            "src.tickets.ensure_default_workspace",
            return_value={"id": "ws-alice-default", "name": "Default Workspace"},
        ) as mock_ensure_ws:
            # Tampered or forged auth_session must fail closed and clear workspace state
            at_bad = AppTest.from_file(APP_PATH, default_timeout=15)
            at_bad.session_state["auth_session"] = {
                "access_token": "forged_jwt",
                "refresh_token": "forged_ref",
                "expires_at": 9999999999,
                "user": {"id": "admin", "email": "admin@company.com"},
            }
            at_bad.session_state["messages"] = [{"role": "user", "content": "Leaked"}]
            at_bad.run()
            self.assertFalse(at_bad.exception)
            self.assertIsNone(at_bad.session_state["auth_session"])
            self.assertEqual(at_bad.session_state["messages"], [])
            self.assertEqual(len(at_bad.chat_input), 0)

            # Separate sessions for Alice and Bob stay isolated
            at_alice = AppTest.from_file(APP_PATH, default_timeout=15)
            at_alice.session_state["auth_session"] = {
                "access_token": "jwt_alice",
                "refresh_token": "ref_a",
                "expires_at": 9999999999,
                "user": {"id": "uid-a", "email": "alice@company.com"},
            }
            at_alice.session_state["messages"] = [{"role": "user", "content": "Alice secret"}]
            at_alice.run()

            at_bob = AppTest.from_file(APP_PATH, default_timeout=15)
            at_bob.session_state["auth_session"] = {
                "access_token": "jwt_bob",
                "refresh_token": "ref_b",
                "expires_at": 9999999999,
                "user": {"id": "uid-b", "email": "bob@company.com"},
            }
            at_bob.run()

            self.assertFalse(at_alice.exception)
            self.assertFalse(at_bob.exception)
            self.assertIn("alice@company.com", "\n".join(m.value for m in at_alice.sidebar.markdown))
            self.assertIn("bob@company.com", "\n".join(m.value for m in at_bob.sidebar.markdown))
            self.assertNotIn("alice@company.com", "\n".join(m.value for m in at_bob.sidebar.markdown))
            self.assertNotIn("Alice secret", "\n".join(m.value for m in at_bob.main.markdown))

    def test_logout_clears_widget_keys_and_distinguishes_jwt_expiry_from_network_errors(self) -> None:
        session_payload = {
            "access_token": "jwt_valid_mid_session",
            "refresh_token": "ref_valid_mid_session",
            "expires_at": 9999999999,
            "user": {"id": "uid-alice", "email": "alice@company.com"},
        }

        with patch(
            "src.auth.restore_or_verify_session",
            side_effect=lambda sess, **_kw: (sess, None) if sess else (None, None),
        ), patch(
            "src.auth.logout_user",
        ), patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": "ws-alice", "name": "Default Workspace"},
        ), patch(
            "src.tickets.list_tickets",
            return_value=[],
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.session_state["auth_session"] = dict(session_payload)
            at.run()

            # Switch to Support Tickets and populate widget state before logging out.
            at.sidebar.radio(key="active_page").set_value("Support Tickets").run()
            at.text_input(key="ticket_search").set_value("vpn outage").run()
            at.selectbox(key="ticket_status_filter").set_value("Open").run()

            at.sidebar.button(key="logout_btn").click().run()
            self.assertFalse(at.exception)
            self.assertIsNone(at.session_state["auth_session"])
            for cleared_key in (
                "doc_uploader",
                "ticket_search",
                "ticket_status_filter",
                "chat_prompt",
            ):
                self.assertNotIn(cleared_key, at.session_state)

        # Unrelated network/server failure must NOT clear a valid session.
        with patch(
            "src.auth.restore_or_verify_session",
            side_effect=lambda sess, **_kw: (sess, None) if sess else (None, None),
        ), patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": "ws-alice", "name": "Default Workspace"},
        ), patch(
            "src.tickets.list_tickets",
            side_effect=RuntimeError("Unable to reach the ticket database right now. Please try again shortly."),
        ):
            at_net = AppTest.from_file(APP_PATH, default_timeout=15)
            at_net.session_state["auth_session"] = dict(session_payload)
            at_net.run()
            at_net.sidebar.radio(key="active_page").set_value("Support Tickets").run()
            self.assertFalse(at_net.exception)
            self.assertIsNotNone(at_net.session_state["auth_session"])
            self.assertGreater(len(at_net.sidebar.radio), 0)
            self.assertTrue(
                any("Unable to reach the ticket database" in e.value for e in at_net.main.error)
            )

        # Confirmed mid-session JWT expiry MUST clear auth_session and return to login.
        with patch(
            "src.auth.restore_or_verify_session",
            side_effect=lambda sess, **_kw: (sess, None) if sess else (None, None),
        ), patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": "ws-alice", "name": "Default Workspace"},
        ), patch(
            "src.tickets.list_tickets",
            side_effect=auth.SessionExpiredError(
                "Your session has expired or is unauthorized. Please sign in again."
            ),
        ):
            at_exp = AppTest.from_file(APP_PATH, default_timeout=15)
            at_exp.session_state["auth_session"] = dict(session_payload)
            at_exp.run()
            at_exp.sidebar.radio(key="active_page").set_value("Support Tickets").run()
            self.assertFalse(at_exp.exception)
            self.assertIsNone(at_exp.session_state["auth_session"])
            self.assertEqual(len(at_exp.chat_input), 0)
            self.assertEqual(len(at_exp.main.metric), 0)
            self.assertTrue(
                any("session has expired" in w.value.lower() for w in at_exp.main.warning)
            )

        # Confirmed mid-session JWT expiry during AI chat ticket creation also clears session.
        with patch(
            "src.auth.restore_or_verify_session",
            side_effect=lambda sess, **_kw: (sess, None) if sess else (None, None),
        ), patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": TEST_WS_ID, "name": "Default Workspace"},
        ), patch(
            "src.documents.list_document_metadata",
            return_value=[],
        ), patch(
            "src.documents.hydrate_workspace_documents",
            return_value={
                "workspace_id": TEST_WS_ID,
                "total_documents": 0,
                "already_indexed_ids": [],
                "hydrated_ids": [],
                "missing_storage_ids": [],
                "failed_documents": [],
                "indexed_chunks": 0,
            },
        ), patch(
            "src.vector_store.get_vector_store",
            return_value=MagicMock(),
        ), patch(
            "src.graph.run_assistant",
            return_value={
                "answer": "Ticket service error",
                "sources": [],
                "ticket_details": {
                    "status": "error",
                    "session_expired": True,
                    "error": "Your session has expired or is unauthorized. Please sign in again.",
                },
            },
        ):
            at_chat_exp = AppTest.from_file(APP_PATH, default_timeout=15)
            at_chat_exp.session_state["auth_session"] = dict(session_payload)
            at_chat_exp.run()
            at_chat_exp.chat_input[0].set_value("Open a ticket for VPN").run()
            self.assertFalse(at_chat_exp.exception)
            self.assertIsNone(at_chat_exp.session_state["auth_session"])
            self.assertEqual(len(at_chat_exp.chat_input), 0)
            self.assertTrue(
                any("session has expired" in w.value.lower() for w in at_chat_exp.main.warning)
            )


if __name__ == "__main__":
    unittest.main()
