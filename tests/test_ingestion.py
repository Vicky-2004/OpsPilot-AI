"""Unit tests for configuration and document ingestion (Day 1 - Task 1)."""

import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src import config
from src.ingestion import (
    ingest_file,
    ingest_files,
    load_document,
    split_documents,
)


def _create_sample_pdf(path: Path, page_texts: list[str]) -> None:
    """Create a real PDF file with the given text strings on each page."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)

    for text in page_texts:
        page = writer.add_blank_page(width=400, height=400)
        if text:
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
            )
            stream = DecodedStreamObject()
            safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream.set_data(f"BT /F1 12 Tf 20 350 Td ({safe_text}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)

    with path.open("wb") as handle:
        writer.write(handle)


class TestConfig(unittest.TestCase):
    """Verify basic Day 1 configuration defaults."""

    def test_config_defaults_are_valid(self) -> None:
        self.assertTrue(config.BASE_DIR.exists())
        self.assertEqual(config.UPLOAD_DIR, config.DATA_DIR / "uploads")
        self.assertEqual(config.CHROMA_DIR, config.BASE_DIR / "chroma_db")
        self.assertGreater(config.CHUNK_SIZE, 0)
        self.assertGreaterEqual(config.CHUNK_OVERLAP, 0)
        self.assertLess(config.CHUNK_OVERLAP, config.CHUNK_SIZE)
        self.assertEqual(config.SUPPORTED_EXTENSIONS, {".pdf", ".txt"})


class TestIngestion(unittest.TestCase):
    """Verify PDF/TXT loading, splitting, metadata preservation, and error handling."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_load_txt_preserves_content_and_metadata(self) -> None:
        txt_path = self.tmp / "password_reset.txt"
        txt_path.write_text(
            "Step 1: Open the IT self-service portal.\nStep 2: Reset MFA token.",
            encoding="utf-8",
        )

        docs = load_document(txt_path)

        self.assertEqual(len(docs), 1)
        self.assertIn("IT self-service portal", docs[0].page_content)
        self.assertEqual(
            docs[0].metadata,
            {"source": "password_reset.txt", "file_type": "txt"},
        )

    def test_load_pdf_preserves_source_and_page_numbers(self) -> None:
        pdf_path = self.tmp / "vpn_handbook.pdf"
        _create_sample_pdf(
            pdf_path,
            [
                "VPN Setup Page One Instructions",
                "",  # Blank page should be skipped gracefully
                "VPN Troubleshooting Page Three",
            ],
        )

        docs = load_document(pdf_path)

        self.assertEqual(len(docs), 2)
        self.assertIn("Page One", docs[0].page_content)
        self.assertEqual(
            docs[0].metadata,
            {"source": "vpn_handbook.pdf", "page": 1, "file_type": "pdf"},
        )
        self.assertIn("Page Three", docs[1].page_content)
        self.assertEqual(
            docs[1].metadata,
            {"source": "vpn_handbook.pdf", "page": 3, "file_type": "pdf"},
        )

    def test_split_documents_preserves_metadata(self) -> None:
        long_text = " ".join(
            [f"Sentence {i}: Restart the VPN client and verify DNS settings." for i in range(25)]
        )
        source_doc = Document(
            page_content=long_text,
            metadata={"source": "network_runbook.pdf", "page": 2, "file_type": "pdf"},
        )

        chunks = split_documents([source_doc], chunk_size=120, chunk_overlap=20)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.page_content), 120)
            self.assertEqual(chunk.metadata["source"], "network_runbook.pdf")
            self.assertEqual(chunk.metadata["page"], 2)
            self.assertEqual(chunk.metadata["file_type"], "pdf")

    def test_ingest_file_txt_and_pdf(self) -> None:
        txt_path = self.tmp / "printer_help.txt"
        txt_path.write_text("Printer queue restart guide. " * 30, encoding="utf-8")

        chunks = ingest_file(txt_path, chunk_size=150, chunk_overlap=30)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.metadata["source"] == "printer_help.txt" for c in chunks))

    def test_empty_and_invalid_documents_handled_gracefully(self) -> None:
        # Missing file
        with self.assertRaises(FileNotFoundError):
            load_document(self.tmp / "missing.txt")

        # Unsupported extension
        md_path = self.tmp / "notes.md"
        md_path.write_text("# Notes", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_document(md_path)

        # Empty TXT
        empty_txt = self.tmp / "empty.txt"
        empty_txt.write_text("   \n\t ", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_document(empty_txt)

        # Binary content inside .txt
        binary_txt = self.tmp / "binary.txt"
        binary_txt.write_bytes(b"\x00\x01\x02\x03")
        with self.assertRaises(ValueError):
            load_document(binary_txt)

        # Corrupt PDF
        bad_pdf = self.tmp / "corrupt.pdf"
        bad_pdf.write_text("not a real pdf", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_document(bad_pdf)

        # Blank-only PDF
        blank_pdf = self.tmp / "blank.pdf"
        _create_sample_pdf(blank_pdf, ["", ""])
        with self.assertRaises(ValueError):
            load_document(blank_pdf)

        # Empty Document list for split_documents
        self.assertEqual(split_documents([]), [])
        self.assertEqual(split_documents([Document(page_content="   ")]), [])

        # Invalid chunk configuration
        with self.assertRaises(ValueError):
            split_documents([Document(page_content="ok")], chunk_size=0)
        with self.assertRaises(ValueError):
            split_documents([Document(page_content="ok")], chunk_size=100, chunk_overlap=100)

    def test_ingest_files_collects_chunks_and_errors(self) -> None:
        valid_txt = self.tmp / "valid.txt"
        valid_txt.write_text("Clear browser cache and cookies to fix SSO loops.", encoding="utf-8")
        empty_txt = self.tmp / "empty.txt"
        empty_txt.write_text("", encoding="utf-8")

        chunks, errors = ingest_files([valid_txt, empty_txt, self.tmp / "nope.pdf"])

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].metadata["source"], "valid.txt")
        self.assertEqual(len(errors), 2)


if __name__ == "__main__":
    unittest.main()
