"""Embedding and ChromaDB vector store utilities for OpsPilot AI."""

from pathlib import Path
from typing import Iterable

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import CHROMA_COLLECTION_NAME, CHROMA_DIR, EMBEDDING_MODEL


def get_embeddings(model_name: str = EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Initialize the configured HuggingFace embedding model."""
    if not model_name or not model_name.strip():
        raise ValueError("Embedding model name cannot be empty.")

    clean_name = model_name.strip()
    try:
        return HuggingFaceEmbeddings(model_name=clean_name)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialize embedding model '{clean_name}': {exc}"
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
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialize Chroma vector store at '{persist_path}': {exc}"
        ) from exc


def _sanitize_documents(documents: Iterable[Document]) -> list[Document]:
    """Keep non-empty Documents and drop None metadata values for Chroma compatibility."""
    sanitized: list[Document] = []
    for doc in documents:
        if not doc.page_content or not doc.page_content.strip():
            continue
        clean_metadata = {
            key: value for key, value in (doc.metadata or {}).items() if value is not None
        }
        sanitized.append(Document(page_content=doc.page_content, metadata=clean_metadata))
    return sanitized


def add_documents(
    documents: Iterable[Document],
    vector_store: Chroma | None = None,
    persist_directory: str | Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> list[str]:
    """Add document chunks to the Chroma vector store and return generated IDs."""
    valid_docs = _sanitize_documents(documents)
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
        raise RuntimeError(f"Failed to add documents to vector store: {exc}") from exc


def similarity_search(
    query: str,
    k: int = 4,
    vector_store: Chroma | None = None,
    persist_directory: str | Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> list[Document]:
    """Search the Chroma vector store and return relevant Documents with metadata."""
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    store = (
        vector_store
        if vector_store is not None
        else get_vector_store(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
    )

    try:
        return store.similarity_search(query.strip(), k=k)
    except Exception as exc:
        raise RuntimeError(f"Failed to search vector store: {exc}") from exc
