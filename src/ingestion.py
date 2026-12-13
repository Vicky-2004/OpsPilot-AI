"""Document loading and chunking utilities for OpsPilot AI."""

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


def load_pdf(file_path: Path, max_bytes: int | None = None) -> list[Document]:
    """Load non-empty pages from a PDF file into LangChain Documents."""
    _validate_file_bounds(file_path, max_bytes=max_bytes)
    try:
        reader = PdfReader(str(file_path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError(f"PDF '{file_path.name}' is password-protected and cannot be read.")
    except ValueError:
        raise
    except (PdfReadError, Exception) as exc:
        _logger.warning("Failed reading PDF '%s': %s", file_path.name, exc)
        raise ValueError(
            f"Failed to read PDF '{file_path.name}'. Ensure it is a valid PDF document."
        ) from exc

    if len(reader.pages) > _MAX_PDF_PAGES:
        raise ValueError(
            f"PDF '{file_path.name}' has {len(reader.pages)} pages, exceeding the {_MAX_PDF_PAGES}-page limit."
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
                    "source": file_path.name,
                    "page": page_number,
                    "file_type": "pdf",
                },
            )
        )

    if not documents:
        raise ValueError(f"PDF '{file_path.name}' contains no extractable text.")

    return documents


def load_txt(file_path: Path, max_bytes: int | None = None) -> list[Document]:
    """Load a plain text file into a LangChain Document."""
    _validate_file_bounds(file_path, max_bytes=max_bytes)
    raw_bytes = file_path.read_bytes()
    if not raw_bytes:
        raise ValueError(f"Text file '{file_path.name}' is empty.")

    if b"\x00" in raw_bytes:
        raise ValueError(f"File '{file_path.name}' contains binary data and is not valid plain text.")

    text = _decode_text_bytes(raw_bytes, file_path.name).strip()
    if not text:
        raise ValueError(f"Text file '{file_path.name}' is empty.")

    return [
        Document(
            page_content=text,
            metadata={
                "source": file_path.name,
                "file_type": "txt",
            },
        )
    ]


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
