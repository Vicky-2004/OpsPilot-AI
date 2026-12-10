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


if __name__ == "__main__":
    unittest.main()
