"""Centralized configuration for OpsPilot AI (Day 1)."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory (OpsPilot-AI/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present
load_dotenv(BASE_DIR / ".env")


def _read_streamlit_secret(key: str) -> str:
    """Read a secret from st.secrets safely without failing if secrets.toml is missing."""
    try:
        import streamlit as st

        value = st.secrets.get(key, "")
    except Exception:
        return ""
    return str(value).strip() if value is not None else ""


def get_config_value(key: str, default: str = "") -> str:
    """Read a setting from os.environ/.env first, then fall back to st.secrets."""
    env_value = os.getenv(key)
    if env_value is not None and env_value.strip():
        return env_value.strip()

    secret_value = _read_streamlit_secret(key)
    if secret_value:
        return secret_value

    return default.strip()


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

# Supabase connection settings (publishable/anon key only; never use service_role here)
_PLACEHOLDER_SUPABASE_URL = "https://your-project-ref.supabase.co"
_PLACEHOLDER_SUPABASE_KEY = "your_supabase_publishable_key_here"
SUPABASE_URL = get_config_value("SUPABASE_URL", "")
SUPABASE_KEY = get_config_value("SUPABASE_KEY", "")


def get_supabase_config() -> tuple[str, str]:
    """Return the configured (SUPABASE_URL, SUPABASE_KEY) values."""
    url = get_config_value("SUPABASE_URL", "").rstrip("/")
    key = get_config_value("SUPABASE_KEY", "")
    return url, key


def validate_supabase_config(url: str, key: str) -> tuple[str, str]:
    """Validate Supabase URL and publishable key without allowing secret keys."""
    clean_url = (url or "").strip().rstrip("/")
    clean_key = (key or "").strip()

    if not clean_url or clean_url == _PLACEHOLDER_SUPABASE_URL:
        raise ValueError(
            "SUPABASE_URL is missing. Set it in .streamlit/secrets.toml or .env."
        )
    if not clean_url.startswith(("https://", "http://")):
        raise ValueError("SUPABASE_URL must start with https:// or http://.")
    if not clean_key or clean_key == _PLACEHOLDER_SUPABASE_KEY:
        raise ValueError(
            "SUPABASE_KEY is missing. Set your Supabase publishable key in .streamlit/secrets.toml or .env."
        )
    if clean_key.startswith("sb_secret_"):
        raise ValueError(
            "Do not use a Supabase secret/service_role key for client access; use the publishable key instead."
        )

    return clean_url, clean_key


def has_supabase_config() -> bool:
    """Return True when a valid Supabase URL and publishable key are configured."""
    try:
        url, key = get_supabase_config()
        validate_supabase_config(url, key)
        return True
    except ValueError:
        return False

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
