"""Embedding and ChromaDB vector store utilities for OpsPilot AI."""

from pathlib import Path
from typing import Iterable

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import CHROMA_COLLECTION_NAME, CHROMA_DIR, EMBEDDING_MODEL
from src.logging_utils import get_logger

_logger = get_logger("opspilot.vector_store")


def get_embeddings(model_name: str = EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Initialize the configured HuggingFace embedding model."""
    if not model_name or not model_name.strip():
        raise ValueError("Embedding model name cannot be empty.")

    clean_name = model_name.strip()
    try:
        return HuggingFaceEmbeddings(model_name=clean_name)
    except Exception as exc:
        _logger.error("Failed to initialize embedding model '%s': %s", clean_name, exc)
        raise RuntimeError(
            "Unable to initialize the document embedding model right now."
        ) from exc


def get_vector_store(
    persist_directory: str | Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    embeddings: Embeddings | None = None,
) -> Chroma:
    """Create or load a persistent ChromaDB vector store."""
    if not collection_name or not collection_name.strip():
        raise ValueError("Collection name cannot be empty.")

    persist_path = Path(persist_directory)
    try:
        persist_path.mkdir(parents=True, exist_ok=True)
        embedding_fn = embeddings if embeddings is not None else get_embeddings()
        return Chroma(
            collection_name=collection_name.strip(),
            embedding_function=embedding_fn,
            persist_directory=str(persist_path),
        )
    except ValueError:
        raise
    except RuntimeError:
        raise
    except Exception as exc:
        _logger.error(
            "Failed to initialize Chroma vector store at '%s': %s",
            persist_path,
            exc,
        )
        raise RuntimeError(
            "Unable to initialize the knowledge base vector store right now."
        ) from exc


def _normalize_non_empty(value: object, label: str) -> str:
    """Validate a non-empty string identifier."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} cannot be empty.")
    return value.strip()


def _normalize_workspace_id(workspace_id: str) -> str:
    """Validate a non-empty workspace ID for multi-tenant vector isolation."""
    return _normalize_non_empty(workspace_id, "Workspace ID")


def _sanitize_documents(
    documents: Iterable[Document],
    workspace_id: str | None = None,
    *,
    document_id: str | None = None,
    sha256_hash: str | None = None,
) -> list[Document]:
    """Keep non-empty Documents, drop None metadata values, and stamp tracking fields."""
    clean_ws = _normalize_workspace_id(workspace_id) if workspace_id is not None else None
    clean_doc_id = (
        _normalize_non_empty(document_id, "Document ID")
        if document_id is not None
        else None
    )
    clean_hash = (
        _normalize_non_empty(sha256_hash, "SHA-256 hash").lower()
        if sha256_hash is not None
        else None
    )
    if (clean_doc_id is not None or clean_hash is not None) and clean_ws is None:
        raise ValueError("Workspace ID is required when indexing tracked documents.")

    sanitized: list[Document] = []
    for doc in documents:
        if not doc.page_content or not doc.page_content.strip():
            continue
        clean_metadata = {
            key: value for key, value in (doc.metadata or {}).items() if value is not None
        }
        if clean_ws is not None:
            # Always bind stored metadata to the verified workspace ID.
            clean_metadata["workspace_id"] = clean_ws
        if clean_doc_id is not None:
            clean_metadata["document_id"] = clean_doc_id
        if clean_hash is not None:
            clean_metadata["sha256_hash"] = clean_hash

        chunk_id = doc.id
        if clean_ws is not None and clean_doc_id is not None:
            chunk_id = f"{clean_ws}:{clean_doc_id}:{len(sanitized)}"

        sanitized.append(
            Document(page_content=doc.page_content, metadata=clean_metadata, id=chunk_id)
        )
    return sanitized


def add_documents(
    documents: Iterable[Document],
    vector_store: Chroma | None = None,
    persist_directory: str | Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    workspace_id: str | None = None,
    *,
    document_id: str | None = None,
    sha256_hash: str | None = None,
) -> list[str]:
    """Add document chunks to the Chroma vector store and return generated IDs."""
    clean_ws = _normalize_workspace_id(workspace_id) if workspace_id is not None else None
    valid_docs = _sanitize_documents(
        documents,
        workspace_id=clean_ws,
        document_id=document_id,
        sha256_hash=sha256_hash,
    )
    if not valid_docs:
        return []

    store = (
        vector_store
        if vector_store is not None
        else get_vector_store(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
    )

    try:
        return store.add_documents(valid_docs)
    except Exception as exc:
        _logger.error(
            "Failed to add %d document chunk(s) to Chroma vector store: %s",
            len(valid_docs),
            exc,
        )
        raise RuntimeError(
            "Unable to save document chunks to the knowledge base right now."
        ) from exc


def get_indexed_document_hashes(
    workspace_id: str,
    *,
    vector_store: Chroma | None = None,
    persist_directory: str | Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> dict[str, set[str]]:
    """Return {document_id: {sha256_hash, ...}} currently indexed in Chroma for a workspace."""
    clean_ws = _normalize_workspace_id(workspace_id)
    store = (
        vector_store
        if vector_store is not None
        else get_vector_store(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
    )

    try:
        result = store.get(
            where={"workspace_id": clean_ws},
            include=["metadatas"],
        )
    except Exception as exc:
        _logger.error("Failed reading workspace index metadata from Chroma: %s", exc)
        raise RuntimeError(
            "Unable to inspect indexed documents in the knowledge base right now."
        ) from exc

    metadatas = result.get("metadatas") if isinstance(result, dict) else None
    if not isinstance(metadatas, list):
        return {}

    indexed: dict[str, set[str]] = {}
    for meta in metadatas:
        if not isinstance(meta, dict):
            continue
        # Defense in depth: ignore untagged or cross-workspace entries.
        if meta.get("workspace_id") != clean_ws:
            continue
        doc_id = str(meta.get("document_id") or "").strip()
        if not doc_id:
            continue
        doc_hash = str(meta.get("sha256_hash") or "").strip().lower()
        indexed.setdefault(doc_id, set()).add(doc_hash)
    return indexed


def delete_document_chunks(
    workspace_id: str,
    document_id: str,
    *,
    vector_store: Chroma | None = None,
    persist_directory: str | Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> int:
    """Delete all Chroma chunks belonging strictly to (workspace_id, document_id)."""
    clean_ws = _normalize_workspace_id(workspace_id)
    clean_doc = _normalize_non_empty(document_id, "Document ID")
    store = (
        vector_store
        if vector_store is not None
        else get_vector_store(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
    )

    try:
        result = store.get(
            where={"$and": [{"workspace_id": clean_ws}, {"document_id": clean_doc}]},
            include=["metadatas"],
        )
        ids = result.get("ids") if isinstance(result, dict) else None
        metadatas = result.get("metadatas") if isinstance(result, dict) else None
        if not isinstance(ids, list) or not isinstance(metadatas, list):
            return 0

        # Defense in depth: only delete chunks whose metadata exactly matches both IDs.
        matching_ids = [
            chunk_id
            for chunk_id, meta in zip(ids, metadatas)
            if isinstance(chunk_id, str)
            and chunk_id
            and isinstance(meta, dict)
            and meta.get("workspace_id") == clean_ws
            and meta.get("document_id") == clean_doc
        ]
        if not matching_ids:
            return 0

        store.delete(ids=matching_ids)
        return len(matching_ids)
    except Exception as exc:
        _logger.error("Failed deleting document chunks from Chroma vector store: %s", exc)
        raise RuntimeError(
            "Unable to remove document chunks from the knowledge base right now."
        ) from exc


def similarity_search(
    query: str,
    k: int = 4,
    vector_store: Chroma | None = None,
    persist_directory: str | Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    workspace_id: str | None = None,
    require_workspace: bool = False,
) -> list[Document]:
    """Search ChromaDB with optional workspace metadata isolation."""
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if require_workspace and workspace_id is None:
        raise ValueError("Workspace ID is required for workspace-scoped retrieval.")

    clean_ws = _normalize_workspace_id(workspace_id) if workspace_id is not None else None

    store = (
        vector_store
        if vector_store is not None
        else get_vector_store(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
    )

    try:
        if clean_ws is not None:
            results = store.similarity_search(
                query.strip(),
                k=k,
                filter={"workspace_id": clean_ws},
            )
            # Defense in depth: never return chunks missing an exact workspace match.
            return [
                doc
                for doc in results
                if (doc.metadata or {}).get("workspace_id") == clean_ws
            ]
        return store.similarity_search(query.strip(), k=k)
    except Exception as exc:
        _logger.error("Chroma vector store search failed: %s", exc)
        raise RuntimeError(
            "Unable to search the knowledge base right now."
        ) from exc
