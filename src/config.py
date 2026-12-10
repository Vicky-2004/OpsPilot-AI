"""Centralized configuration for OpsPilot AI (Day 1)."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory (OpsPilot-AI/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present
load_dotenv(BASE_DIR / ".env")

# Storage directories
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Document ingestion & chunking settings
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Model & vector store defaults (used in later Day 1 steps)
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "opspilot_knowledge_base")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Optional LangSmith tracing settings (disabled by default)
_PLACEHOLDER_LANGSMITH_KEY = "your_langsmith_api_key_here"
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "opspilot-ai").strip() or "opspilot-ai"


def configure_langsmith() -> bool:
    """Enable LangSmith tracing only when explicitly enabled with a valid API key."""
    tracing_requested = os.getenv("LANGSMITH_TRACING", "false").strip().lower() == "true"
    api_key = os.getenv("LANGSMITH_API_KEY", "").strip()
    has_valid_key = bool(api_key) and api_key != _PLACEHOLDER_LANGSMITH_KEY

    if tracing_requested and has_valid_key:
        os.environ["LANGSMITH_TRACING"] = "true"
        if not os.getenv("LANGSMITH_PROJECT", "").strip():
            os.environ["LANGSMITH_PROJECT"] = LANGSMITH_PROJECT
        return True

    os.environ["LANGSMITH_TRACING"] = "false"
    return False


LANGSMITH_TRACING = configure_langsmith()


def ensure_directories() -> None:
    """Create local upload and ChromaDB directories if they do not exist."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
