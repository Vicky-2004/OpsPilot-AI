"""Unit tests for embeddings and ChromaDB vector storage (Day 1 - Task 2)."""

import gc
import tempfile
import unittest
from pathlib import Path

from chromadb.api.client import SharedSystemClient
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.ingestion import ingest_file
from src.vector_store import (
    add_documents,
    get_embeddings,
    get_vector_store,
    similarity_search,
)


class _BrokenStore:
    """Minimal stub to verify vector store error wrapping."""

    def add_documents(self, documents):  # noqa: D401
        raise OSError("disk full")

    def similarity_search(self, query, k=4):  # noqa: D401
        raise OSError("index corrupted")


class TestVectorStore(unittest.TestCase):
    """Verify embeddings, Chroma creation, insertion, persistence, and search."""

    @classmethod
    def setUpClass(cls) -> None:
        # Load the configured HuggingFace embedding model once for all tests.
        cls.embeddings = get_embeddings()

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.chroma_dir = Path(self.temp_dir.name) / "chroma_db"
        self.collection_name = "test_opspilot"

    def tearDown(self) -> None:
        SharedSystemClient.clear_system_cache()
        gc.collect()
        self.temp_dir.cleanup()

    def test_get_embeddings_initializes_configured_model(self) -> None:
        self.assertIsInstance(self.embeddings, HuggingFaceEmbeddings)
        vector = self.embeddings.embed_query("VPN connection troubleshooting")
        self.assertGreater(len(vector), 0)

        with self.assertRaises(ValueError):
            get_embeddings("")

    def test_create_vector_store_and_handle_empty_inputs(self) -> None:
        store = get_vector_store(
            persist_directory=self.chroma_dir,
            collection_name=self.collection_name,
            embeddings=self.embeddings,
        )
        self.assertTrue((self.chroma_dir / "chroma.sqlite3").exists())

        # Empty and whitespace-only document chunks are skipped gracefully.
        self.assertEqual(add_documents([], vector_store=store), [])
        self.assertEqual(
            add_documents([Document(page_content="   \n\t ")], vector_store=store),
            [],
        )

        # Invalid arguments raise clear ValueError exceptions.
        with self.assertRaises(ValueError):
            get_vector_store(persist_directory=self.chroma_dir, collection_name="  ")
        with self.assertRaises(ValueError):
            similarity_search("   ", vector_store=store)
        with self.assertRaises(ValueError):
            similarity_search("vpn", k=0, vector_store=store)

    def test_add_documents_and_similarity_search_preserves_metadata(self) -> None:
        store = get_vector_store(
            persist_directory=self.chroma_dir,
            collection_name=self.collection_name,
            embeddings=self.embeddings,
        )
        docs = [
            Document(
                page_content="To connect to the corporate VPN, open Cisco AnyConnect and enter vpn.company.com.",
                metadata={"source": "vpn_guide.pdf", "page": 2, "file_type": "pdf"},
            ),
            Document(
                page_content="To add a network printer, open Settings -> Bluetooth & devices -> Printers.",
                metadata={"source": "printer_setup.txt", "page": None, "file_type": "txt"},
            ),
        ]

        ids = add_documents(docs, vector_store=store)
        self.assertEqual(len(ids), 2)

        results = similarity_search(
            "How do I connect to the office VPN?",
            k=2,
            vector_store=store,
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].metadata["source"], "vpn_guide.pdf")
        self.assertEqual(results[0].metadata["page"], 2)
        self.assertIn("Cisco AnyConnect", results[0].page_content)

    def test_persistence_and_reloading(self) -> None:
        store = get_vector_store(
            persist_directory=self.chroma_dir,
            collection_name=self.collection_name,
            embeddings=self.embeddings,
        )
        add_documents(
            [
                Document(
                    page_content="Reset corporate Okta MFA tokens from the IT self-service portal.",
                    metadata={"source": "mfa_policy.pdf", "page": 4, "file_type": "pdf"},
                )
            ],
            vector_store=store,
        )

        # Release the in-memory Chroma client to verify disk persistence on reload.
        del store
        SharedSystemClient.clear_system_cache()
        gc.collect()

        reloaded_store = get_vector_store(
            persist_directory=self.chroma_dir,
            collection_name=self.collection_name,
            embeddings=self.embeddings,
        )
        results = similarity_search(
            "Okta MFA token reset",
            k=1,
            vector_store=reloaded_store,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].metadata["source"], "mfa_policy.pdf")
        self.assertEqual(results[0].metadata["page"], 4)
        self.assertIn("Okta MFA", results[0].page_content)

    def test_ingest_then_store_and_search(self) -> None:
        sample_txt = Path(self.temp_dir.name) / "wifi_help.txt"
        sample_txt.write_text(
            "For CorpWiFi 5GHz issues, forget the network and re-authenticate with your SSO credentials.",
            encoding="utf-8",
        )

        chunks = ingest_file(sample_txt)
        store = get_vector_store(
            persist_directory=self.chroma_dir,
            collection_name=self.collection_name,
            embeddings=self.embeddings,
        )
        ids = add_documents(chunks, vector_store=store)
        self.assertEqual(len(ids), len(chunks))

        results = similarity_search("CorpWiFi authentication problem", k=1, vector_store=store)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].metadata["source"], "wifi_help.txt")

    def test_vector_store_errors_wrapped_gracefully(self) -> None:
        broken = _BrokenStore()
        with self.assertRaises(RuntimeError):
            add_documents([Document(page_content="test")], vector_store=broken)
        with self.assertRaises(RuntimeError):
            similarity_search("test", vector_store=broken)

    def test_vector_store_errors_hide_persist_path_and_raw_exceptions(self) -> None:
        from unittest.mock import patch

        secret_path = Path(self.temp_dir.name) / "secret_tenant_chroma_path"
        with patch(
            "src.vector_store.Chroma",
            side_effect=OSError(f"cannot open {secret_path}\\chroma.sqlite3 gsk_leak123"),
        ), self.assertLogs("opspilot.vector_store", level="ERROR") as captured:
            with self.assertRaises(RuntimeError) as ctx:
                get_vector_store(persist_directory=secret_path, embeddings=self.embeddings)

        err_msg = str(ctx.exception)
        self.assertNotIn("secret_tenant_chroma_path", err_msg)
        self.assertNotIn("chroma.sqlite3", err_msg)
        self.assertNotIn("gsk_leak123", err_msg)
        self.assertNotIn("gsk_leak123", "\n".join(captured.output))

        class _LeakyBrokenStore:
            def add_documents(self, _docs):
                raise RuntimeError("D:\\private\\vector\\index write failed Bearer tok_999")

            def similarity_search(self, _query, k=4, filter=None):
                raise RuntimeError("C:\\private\\vector\\index lock failed sb_secret_999")

        leaky = _LeakyBrokenStore()
        with self.assertRaises(RuntimeError) as add_ctx:
            add_documents([Document(page_content="vpn guide")], vector_store=leaky)
        self.assertNotIn("D:\\private", str(add_ctx.exception))
        self.assertNotIn("tok_999", str(add_ctx.exception))

        with self.assertRaises(RuntimeError) as search_ctx:
            similarity_search("vpn", vector_store=leaky)
        self.assertNotIn("C:\\private", str(search_ctx.exception))
        self.assertNotIn("sb_secret_999", str(search_ctx.exception))

        with patch(
            "src.vector_store.HuggingFaceEmbeddings",
            side_effect=RuntimeError("/root/.cache/hf/private_token failed"),
        ):
            with self.assertRaises(RuntimeError) as emb_ctx:
                get_embeddings("sentence-transformers/all-MiniLM-L6-v2")
        self.assertNotIn("/root/.cache", str(emb_ctx.exception))

    def test_workspace_isolation_and_legacy_untagged_exclusion(self) -> None:
        store = get_vector_store(
            persist_directory=self.chroma_dir,
            collection_name=self.collection_name,
            embeddings=self.embeddings,
        )

        # Legacy chunk indexed before Task 6 has no workspace_id metadata.
        add_documents(
            [
                Document(
                    page_content="Legacy untagged VPN setup using old gateway.",
                    metadata={"source": "legacy_vpn.txt", "file_type": "txt"},
                )
            ],
            vector_store=store,
        )

        # Workspace A and Workspace B ingest identically scoped VPN content.
        add_documents(
            [
                Document(
                    page_content="Workspace A VPN connects to vpn-alpha.company.com.",
                    metadata={"source": "alpha_vpn.txt", "file_type": "txt"},
                )
            ],
            vector_store=store,
            workspace_id="ws-a",
        )
        # Caller-forged workspace_id inside document metadata must be overwritten.
        add_documents(
            [
                Document(
                    page_content="Workspace B VPN connects to vpn-beta.company.com.",
                    metadata={
                        "source": "beta_vpn.txt",
                        "file_type": "txt",
                        "workspace_id": "ws-a",
                    },
                )
            ],
            vector_store=store,
            workspace_id="ws-b",
        )

        alpha_results = similarity_search(
            "How do I connect to VPN?",
            k=5,
            vector_store=store,
            workspace_id="ws-a",
            require_workspace=True,
        )
        self.assertEqual(len(alpha_results), 1)
        self.assertEqual(alpha_results[0].metadata["source"], "alpha_vpn.txt")
        self.assertEqual(alpha_results[0].metadata["workspace_id"], "ws-a")

        beta_results = similarity_search(
            "How do I connect to VPN?",
            k=5,
            vector_store=store,
            workspace_id="ws-b",
            require_workspace=True,
        )
        self.assertEqual(len(beta_results), 1)
        self.assertEqual(beta_results[0].metadata["source"], "beta_vpn.txt")
        self.assertEqual(beta_results[0].metadata["workspace_id"], "ws-b")

        # Empty workspace must never inherit legacy untagged chunks or other workspaces.
        self.assertEqual(
            similarity_search(
                "How do I connect to VPN?",
                k=5,
                vector_store=store,
                workspace_id="ws-empty",
                require_workspace=True,
            ),
            [],
        )

        # Empty or missing workspace_id fails closed when required.
        with self.assertRaises(ValueError):
            add_documents([Document(page_content="vpn")], vector_store=store, workspace_id="  ")
        for bad_ws in ("", "   "):
            with self.assertRaises(ValueError):
                similarity_search("vpn", vector_store=store, workspace_id=bad_ws)
        with self.assertRaises(ValueError):
            similarity_search(
                "vpn",
                vector_store=store,
                workspace_id=None,
                require_workspace=True,
            )


if __name__ == "__main__":
    unittest.main()
