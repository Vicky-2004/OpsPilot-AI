"""Unit tests for the Groq RAG question-answering workflow (Day 1 - Task 3)."""

import gc
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from chromadb.api.client import SharedSystemClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from src import config
from src.rag_chain import (
    NO_CONTEXT_MESSAGE,
    answer_question,
    extract_sources,
    format_context,
    get_llm,
)
from src.vector_store import add_documents, get_vector_store


class _KeywordEmbeddings(Embeddings):
    """Deterministic embeddings so vector retrieval order is repeatable in unit tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if ("vpn" in lower or "anyconnect" in lower or "okta" in lower) else 0.0,
            1.0 if "printer" in lower else 0.0,
            1.0 if "password" in lower else 0.0,
            1.0 if "hardware" in lower or "servicenow" in lower else 0.0,
        ]


class TestRagChain(unittest.TestCase):
    """Verify RAG validation, retrieval, mocked Groq generation, citations, and errors."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.chroma_dir = Path(self.temp_dir.name) / "chroma_db"
        self.embeddings = _KeywordEmbeddings()
        self.store = get_vector_store(
            persist_directory=self.chroma_dir,
            collection_name="test_rag_collection",
            embeddings=self.embeddings,
        )

    def tearDown(self) -> None:
        del self.store
        SharedSystemClient.clear_system_cache()
        gc.collect()
        self.temp_dir.cleanup()

    def test_question_validation(self) -> None:
        for invalid_question in ("", "   \n\t "):
            with self.assertRaises(ValueError):
                answer_question(invalid_question, vector_store=self.store)

        with self.assertRaises(ValueError):
            answer_question("How do I reset VPN?", k=0, vector_store=self.store)

    def test_relevant_context_retrieval_and_answer_generation(self) -> None:
        add_documents(
            [
                Document(
                    page_content="Restart Cisco AnyConnect and connect to vpn.company.com using SSO.",
                    metadata={"source": "vpn_guide.pdf", "page": 2, "file_type": "pdf"},
                ),
                Document(
                    page_content="Check MFA token sync on the Okta Verify mobile app.",
                    metadata={"source": "vpn_guide.pdf", "page": 2, "file_type": "pdf"},
                ),
                Document(
                    page_content="Add network printers through Windows Settings.",
                    metadata={"source": "printer_help.txt", "file_type": "txt"},
                ),
            ],
            vector_store=self.store,
        )

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(
            content="Restart Cisco AnyConnect and connect to vpn.company.com using SSO (vpn_guide.pdf, Page 2)."
        )

        result = answer_question(
            "How do I connect to the VPN?",
            k=2,
            vector_store=self.store,
            llm=mock_llm,
        )

        self.assertEqual(result["question"], "How do I connect to the VPN?")
        self.assertIn("Cisco AnyConnect", result["answer"])
        self.assertEqual(len(result["retrieved_docs"]), 2)
        self.assertEqual(
            result["sources"],
            [
                {"source": "vpn_guide.pdf", "page": 2, "file_type": "pdf"},
            ],
        )

        mock_llm.invoke.assert_called_once()
        sent_messages = mock_llm.invoke.call_args[0][0]
        combined_prompt = "\n".join(msg.content for msg in sent_messages)
        self.assertIn("vpn_guide.pdf", combined_prompt)
        self.assertIn("Page 2", combined_prompt)
        self.assertIn("How do I connect to the VPN?", combined_prompt)

    def test_source_metadata_preservation_and_formatting(self) -> None:
        docs = [
            Document(
                page_content="First chunk from page 5.",
                metadata={"source": "handbook.pdf", "page": 5, "file_type": "pdf"},
            ),
            Document(
                page_content="Second chunk from page 5.",
                metadata={"source": "handbook.pdf", "page": 5, "file_type": "pdf"},
            ),
            Document(
                page_content="Plain text troubleshooting note.",
                metadata={"source": "wifi.txt", "file_type": "txt"},
            ),
        ]

        sources = extract_sources(docs)
        self.assertEqual(
            sources,
            [
                {"source": "handbook.pdf", "page": 5, "file_type": "pdf"},
                {"source": "wifi.txt", "file_type": "txt"},
            ],
        )

        formatted = format_context(docs)
        self.assertIn("[Source: handbook.pdf, Page 5]", formatted)
        self.assertIn("[Source: wifi.txt]", formatted)

    def test_no_context_behavior_with_empty_vector_store(self) -> None:
        mock_llm = MagicMock()

        result = answer_question(
            "What is the Wi-Fi password for guests?",
            vector_store=self.store,
            llm=mock_llm,
        )

        self.assertEqual(result["answer"], NO_CONTEXT_MESSAGE)
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["retrieved_docs"], [])
        mock_llm.invoke.assert_not_called()

    def test_missing_api_key_and_model_validation(self) -> None:
        with patch("src.rag_chain.GROQ_API_KEY", ""), patch.dict(
            os.environ, {"GROQ_API_KEY": ""}, clear=False
        ):
            with self.assertRaises(ValueError):
                get_llm()

        with patch("src.rag_chain.GROQ_API_KEY", ""), patch.dict(
            os.environ, {"GROQ_API_KEY": "your_groq_api_key_here"}, clear=False
        ):
            with self.assertRaises(ValueError):
                get_llm()

        with patch.dict(
            os.environ, {"GROQ_API_KEY": "gsk_test_key", "GROQ_MODEL": ""}, clear=False
        ), patch("src.rag_chain.GROQ_MODEL", ""):
            with self.assertRaises(ValueError):
                get_llm()

    def test_get_llm_and_groq_api_error_handling(self) -> None:
        with patch("src.rag_chain.ChatGroq") as mock_chat_groq, patch.dict(
            os.environ,
            {"GROQ_API_KEY": "gsk_test_123", "GROQ_MODEL": "llama-3.1-8b-instant"},
            clear=False,
        ):
            get_llm()
            mock_chat_groq.assert_called_once_with(
                model_name="llama-3.1-8b-instant",
                groq_api_key="gsk_test_123",
                temperature=0.0,
                timeout=config.GROQ_TIMEOUT_SECONDS,
                max_retries=2,
            )

            mock_chat_groq.side_effect = RuntimeError("invalid model")
            with self.assertRaises(RuntimeError):
                get_llm()

        add_documents(
            [
                Document(
                    page_content="Reset password at id.company.com.",
                    metadata={"source": "account.txt", "file_type": "txt"},
                )
            ],
            vector_store=self.store,
        )

        failing_llm = MagicMock()
        failing_llm.invoke.side_effect = RuntimeError("Groq rate limit exceeded")
        with self.assertRaises(RuntimeError):
            answer_question(
                "How do I reset my password?",
                vector_store=self.store,
                llm=failing_llm,
            )

    def test_answer_question_missing_api_key_when_context_exists(self) -> None:
        add_documents(
            [
                Document(
                    page_content="Submit hardware requests via ServiceNow.",
                    metadata={"source": "it_catalog.txt", "file_type": "txt"},
                )
            ],
            vector_store=self.store,
        )

        with patch("src.rag_chain.GROQ_API_KEY", ""), patch.dict(
            os.environ, {"GROQ_API_KEY": ""}, clear=False
        ):
            with self.assertRaises(ValueError):
                answer_question(
                    "How do I request hardware?",
                    vector_store=self.store,
                )

    def test_answer_question_enforces_workspace_isolation_and_excludes_legacy_chunks(self) -> None:
        add_documents(
            [
                Document(
                    page_content="Legacy VPN secret key instructions.",
                    metadata={"source": "legacy.txt", "file_type": "txt"},
                )
            ],
            vector_store=self.store,
        )
        add_documents(
            [
                Document(
                    page_content="Workspace Alpha VPN server is vpn-alpha.company.com.",
                    metadata={"source": "alpha_vpn.pdf", "page": 1, "file_type": "pdf"},
                )
            ],
            vector_store=self.store,
            workspace_id="ws-alpha",
        )
        add_documents(
            [
                Document(
                    page_content="Workspace Beta VPN server is vpn-beta.company.com.",
                    metadata={"source": "beta_vpn.pdf", "page": 3, "file_type": "pdf"},
                )
            ],
            vector_store=self.store,
            workspace_id="ws-beta",
        )

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="Use vpn-alpha.company.com.")
        alpha_answer = answer_question(
            "How do I connect to the VPN?",
            k=5,
            vector_store=self.store,
            llm=mock_llm,
            workspace_id="ws-alpha",
            require_workspace=True,
        )

        self.assertEqual(
            alpha_answer["sources"],
            [{"source": "alpha_vpn.pdf", "page": 1, "file_type": "pdf"}],
        )
        sent_messages = mock_llm.invoke.call_args[0][0]
        prompt_text = "\n".join(msg.content for msg in sent_messages)
        self.assertIn("vpn-alpha.company.com", prompt_text)
        self.assertNotIn("vpn-beta.company.com", prompt_text)
        self.assertNotIn("Legacy VPN secret", prompt_text)

        mock_llm_empty = MagicMock()
        empty_answer = answer_question(
            "How do I connect to the VPN?",
            k=5,
            vector_store=self.store,
            llm=mock_llm_empty,
            workspace_id="ws-other",
            require_workspace=True,
        )
        self.assertEqual(empty_answer["answer"], NO_CONTEXT_MESSAGE)
        self.assertEqual(empty_answer["sources"], [])
        mock_llm_empty.invoke.assert_not_called()

        for bad_ws in ("", "  "):
            with self.assertRaises(ValueError):
                answer_question(
                    "VPN?",
                    vector_store=self.store,
                    llm=mock_llm,
                    workspace_id=bad_ws,
                )
        with self.assertRaises(ValueError):
            answer_question(
                "VPN?",
                vector_store=self.store,
                llm=mock_llm,
                workspace_id=None,
                require_workspace=True,
            )

    def test_get_llm_reads_groq_key_and_model_from_streamlit_secrets_fallback(self) -> None:
        fake_secrets = {
            "GROQ_API_KEY": "gsk_secrets_987",
            "GROQ_MODEL": "llama-3.3-70b-versatile",
        }
        with patch("src.rag_chain.ChatGroq") as mock_chat_groq, patch(
            "src.rag_chain.GROQ_API_KEY", ""
        ), patch("src.rag_chain.GROQ_MODEL", "openai/gpt-oss-20b"), patch.dict(
            os.environ, {"GROQ_API_KEY": "", "GROQ_MODEL": ""}, clear=False
        ), patch(
            "streamlit.secrets", new=fake_secrets
        ):
            get_llm()

        mock_chat_groq.assert_called_once_with(
            model_name="llama-3.3-70b-versatile",
            groq_api_key="gsk_secrets_987",
            temperature=0.0,
            timeout=config.GROQ_TIMEOUT_SECONDS,
            max_retries=2,
        )

    def test_groq_errors_mapped_safely_for_rate_limit_auth_timeout_and_outage(self) -> None:
        add_documents(
            [
                Document(
                    page_content="Reset password at id.company.com.",
                    metadata={"source": "account.txt", "file_type": "txt"},
                )
            ],
            vector_store=self.store,
        )

        class _ProviderError(Exception):
            def __init__(self, message: str, status_code: int) -> None:
                super().__init__(message)
                self.status_code = status_code

        cases = [
            (_ProviderError("Rate limit hit for key gsk_secret_429", 429), "rate limit", "gsk_secret_429"),
            (_ProviderError("Unauthorized Bearer eyJhbGc.abc.def", 401), "authentication failed", "eyJhbGc"),
            (TimeoutError("Read timed out against https://api.groq.com/secret"), "timed out", "https://api.groq.com"),
            (ConnectionError("Connection refused to https://internal.groq"), "unable to reach", "https://internal.groq"),
            (_ProviderError("Internal server error trace xyz", 503), "temporarily unavailable", "trace xyz"),
        ]

        for exc, expected_phrase, forbidden_leak in cases:
            failing_llm = MagicMock()
            failing_llm.invoke.side_effect = exc
            with self.assertRaises(RuntimeError) as ctx:
                answer_question(
                    "How do I reset my password?",
                    vector_store=self.store,
                    llm=failing_llm,
                )
            message = str(ctx.exception)
            self.assertIn(expected_phrase, message.lower())
            self.assertNotIn(forbidden_leak, message)


if __name__ == "__main__":
    unittest.main()
