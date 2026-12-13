"""Document loading and chunking utilities for OpsPilot AI."""

import io
from pathlib import Path
from typing import Callable, Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from src import config
from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.logging_utils import get_logger

_logger = get_logger("opspilot.ingestion")
_MAX_PDF_PAGES = 200
_FORBIDDEN_FILENAME_CHARS = set('<>:"/\\|?*')


def validate_upload_filename(raw_name: object) -> str:
    """Validate an uploaded filename, rejecting path traversal, control chars, and bad extensions."""
    text = str(raw_name or "").strip()
    if not text:
        raise ValueError("Uploaded file is missing a filename.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError("Uploaded filename contains invalid control characters.")
    if ".." in text or any(ch in _FORBIDDEN_FILENAME_CHARS for ch in text):
        display_name = Path(text.replace("\\", "/")).name or text
        raise ValueError(f"Filename '{display_name}' contains unsafe path characters.")

    clean_name = Path(text).name
    if clean_name != text or clean_name in {".", ".."} or clean_name.startswith("."):
        raise ValueError(f"Filename '{clean_name}' is invalid.")

    suffix = Path(clean_name).suffix.lower()
    if suffix not in config.SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(config.SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type for '{clean_name}'. Allowed extensions: {supported}."
        )

    if not Path(clean_name).stem.strip(". "):
        raise ValueError(f"Filename '{clean_name}' is invalid.")

    return clean_name


def _validate_file_bounds(
    file_path: Path,
    max_bytes: int | None = None,
) -> int:
    """Ensure a file is non-empty and within the configured byte size limit."""
    limit_bytes = config.MAX_UPLOAD_FILE_BYTES if max_bytes is None else int(max_bytes)
    if limit_bytes <= 0:
        raise ValueError("Maximum upload size limit must be a positive integer.")

    file_size = file_path.stat().st_size
    if file_size <= 0:
        raise ValueError(f"File '{file_path.name}' is empty.")

    if file_size > limit_bytes:
        limit_label = (
            f"{config.MAX_UPLOAD_FILE_MB} MB"
            if max_bytes is None
            else f"{limit_bytes} bytes"
        )
        _logger.warning(
            "Rejected oversized document '%s' (%d bytes > %d limit).",
            file_path.name,
            file_size,
            limit_bytes,
        )
        raise ValueError(
            f"File '{file_path.name}' exceeds the maximum allowed size ({limit_label})."
        )

    return file_size


def _validate_byte_bounds(
    raw_bytes: bytes,
    filename: str,
    max_bytes: int | None = None,
) -> int:
    """Ensure a byte payload is non-empty and within the configured byte size limit."""
    limit_bytes = config.MAX_UPLOAD_FILE_BYTES if max_bytes is None else int(max_bytes)
    if limit_bytes <= 0:
        raise ValueError("Maximum upload size limit must be a positive integer.")

    file_size = len(raw_bytes)
    if file_size <= 0:
        raise ValueError(f"File '{filename}' is empty.")

    if file_size > limit_bytes:
        limit_label = (
            f"{config.MAX_UPLOAD_FILE_MB} MB"
            if max_bytes is None
            else f"{limit_bytes} bytes"
        )
        _logger.warning(
            "Rejected oversized document '%s' (%d bytes > %d limit).",
            filename,
            file_size,
            limit_bytes,
        )
        raise ValueError(
            f"File '{filename}' exceeds the maximum allowed size ({limit_label})."
        )

    return file_size


def _extract_pdf_documents(reader: PdfReader, filename: str) -> list[Document]:
    """Extract non-empty PDF pages from an initialized PdfReader into Documents."""
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError(f"PDF '{filename}' is password-protected and cannot be read.")

    if len(reader.pages) > _MAX_PDF_PAGES:
        raise ValueError(
            f"PDF '{filename}' has {len(reader.pages)} pages, exceeding the {_MAX_PDF_PAGES}-page limit."
        )

    documents: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "page": page_number,
                    "file_type": "pdf",
                },
            )
        )

    if not documents:
        raise ValueError(f"PDF '{filename}' contains no extractable text.")

    return documents


def load_pdf_bytes(
    file_bytes: bytes,
    filename: str,
    max_bytes: int | None = None,
) -> list[Document]:
    """Parse PDF bytes in memory into LangChain Documents with source and page metadata."""
    _validate_byte_bounds(file_bytes, filename, max_bytes=max_bytes)
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        return _extract_pdf_documents(reader, filename)
    except ValueError:
        raise
    except (PdfReadError, Exception) as exc:
        _logger.warning("Failed reading PDF '%s': %s", filename, exc)
        raise ValueError(
            f"Failed to read PDF '{filename}'. Ensure it is a valid PDF document."
        ) from exc


def load_txt_bytes(
    file_bytes: bytes,
    filename: str,
    max_bytes: int | None = None,
) -> list[Document]:
    """Parse plain-text bytes in memory into a LangChain Document."""
    _validate_byte_bounds(file_bytes, filename, max_bytes=max_bytes)
    if b"\x00" in file_bytes:
        raise ValueError(f"File '{filename}' contains binary data and is not valid plain text.")

    text = _decode_text_bytes(file_bytes, filename).strip()
    if not text:
        raise ValueError(f"Text file '{filename}' is empty.")

    return [
        Document(
            page_content=text,
            metadata={
                "source": filename,
                "file_type": "txt",
            },
        )
    ]


def load_pdf(file_path: Path, max_bytes: int | None = None) -> list[Document]:
    """Load non-empty pages from a PDF file into LangChain Documents."""
    _validate_file_bounds(file_path, max_bytes=max_bytes)
    try:
        reader = PdfReader(str(file_path))
        return _extract_pdf_documents(reader, file_path.name)
    except ValueError:
        raise
    except (PdfReadError, Exception) as exc:
        _logger.warning("Failed reading PDF '%s': %s", file_path.name, exc)
        raise ValueError(
            f"Failed to read PDF '{file_path.name}'. Ensure it is a valid PDF document."
        ) from exc


def load_txt(file_path: Path, max_bytes: int | None = None) -> list[Document]:
    """Load a plain text file into a LangChain Document."""
    _validate_file_bounds(file_path, max_bytes=max_bytes)
    raw_bytes = file_path.read_bytes()
    return load_txt_bytes(raw_bytes, file_path.name, max_bytes=max_bytes)


def _decode_text_bytes(raw_bytes: bytes, filename: str) -> str:
    """Decode text bytes trying UTF-8 (with BOM support) then Windows-1252."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode text file '{filename}' as UTF-8 or CP1252.")


_LOADERS: dict[str, Callable[..., list[Document]]] = {
    ".pdf": load_pdf,
    ".txt": load_txt,
}


def load_document(file_path: str | Path, max_bytes: int | None = None) -> list[Document]:
    """Load a supported PDF or TXT file into Document objects with metadata."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: '{path}'")

    extension = path.suffix.lower()
    loader = _LOADERS.get(extension)
    if loader is None:
        supported = ", ".join(sorted(_LOADERS))
        raise ValueError(f"Unsupported file type '{extension or 'none'}'. Supported types: {supported}")

    return loader(path, max_bytes=max_bytes)


def split_documents(
    documents: Iterable[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split Documents into overlapping chunks while preserving metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

    valid_docs = [doc for doc in documents if doc.page_content and doc.page_content.strip()]
    if not valid_docs:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(valid_docs)


_BYTES_LOADERS: dict[str, Callable[..., list[Document]]] = {
    ".pdf": load_pdf_bytes,
    ".txt": load_txt_bytes,
}


def ingest_bytes(
    file_bytes: bytes | bytearray | memoryview,
    filename: str,
    *,
    file_type: str | None = None,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    max_bytes: int | None = None,
) -> list[Document]:
    """Load and split in-memory PDF/TXT bytes into Document chunks preserving metadata."""
    if not isinstance(file_bytes, (bytes, bytearray, memoryview)):
        raise ValueError("Document payload must be bytes.")

    clean_name = validate_upload_filename(filename)
    extension = Path(clean_name).suffix.lower()
    if file_type is not None:
        clean_type = str(file_type).strip().lower().lstrip(".")
        if f".{clean_type}" != extension:
            raise ValueError("Document file_type does not match the filename extension.")

    loader = _BYTES_LOADERS.get(extension)
    if loader is None:
        supported = ", ".join(sorted(_BYTES_LOADERS))
        raise ValueError(f"Unsupported file type '{extension or 'none'}'. Supported types: {supported}")

    payload = bytes(file_bytes) if not isinstance(file_bytes, bytes) else file_bytes
    documents = loader(payload, clean_name, max_bytes=max_bytes)
    return split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def ingest_file(
    file_path: str | Path,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Load a single file and split it into text chunks."""
    documents = load_document(file_path)
    return split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def ingest_files(
    file_paths: Iterable[str | Path],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[list[Document], list[str]]:
    """Load and split multiple files, returning (chunks, error_messages)."""
    all_chunks: list[Document] = []
    errors: list[str] = []

    for file_path in file_paths:
        try:
            chunks = ingest_file(file_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            all_chunks.extend(chunks)
        except (FileNotFoundError, ValueError) as exc:
            errors.append(str(exc))

    return all_chunks, errors
