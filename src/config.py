"""Centralized configuration for OpsPilot AI (Day 1)."""

import os
from pathlib import Path
from dotenv import load_dotenv

from src.logging_utils import get_logger

_logger = get_logger("opspilot.config")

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


_DEFAULT_CHUNK_SIZE = 1000
_MIN_CHUNK_SIZE = 100
_MAX_CHUNK_SIZE = 10000
_DEFAULT_CHUNK_OVERLAP = 200
_DEFAULT_MAX_UPLOAD_FILE_MB = 10
_DEFAULT_MAX_UPLOAD_FILES = 5
_DEFAULT_GROQ_TIMEOUT_SECONDS = 30


def get_int_config(
    key: str,
    default: int,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Read an integer config setting safely with fallback and bounds enforcement."""
    raw_value = get_config_value(key, "")
    if not raw_value:
        return default

    try:
        parsed = int(raw_value)
    except ValueError:
        _logger.warning("Invalid integer for %s; falling back to default %s.", key, default)
        return default

    if min_value is not None and parsed < min_value:
        if (min_value > 0 and parsed <= 0) or parsed < 0:
            _logger.warning(
                "Out-of-range value for %s; falling back to default %s.", key, default
            )
            return default
        _logger.warning("Value for %s below minimum; clamping to %s.", key, min_value)
        return min_value

    if max_value is not None and parsed > max_value:
        _logger.warning("Value for %s above maximum; clamping to %s.", key, max_value)
        return max_value

    return parsed


def resolve_chunk_settings() -> tuple[int, int]:
    """Return validated (CHUNK_SIZE, CHUNK_OVERLAP) keeping overlap strictly below size."""
    chunk_size = get_int_config(
        "CHUNK_SIZE",
        _DEFAULT_CHUNK_SIZE,
        min_value=_MIN_CHUNK_SIZE,
        max_value=_MAX_CHUNK_SIZE,
    )
    chunk_overlap = get_int_config(
        "CHUNK_OVERLAP",
        _DEFAULT_CHUNK_OVERLAP,
        min_value=0,
    )
    if chunk_overlap >= chunk_size:
        fallback_overlap = min(_DEFAULT_CHUNK_OVERLAP, max(0, chunk_size - 1))
        _logger.warning(
            "CHUNK_OVERLAP (%s) must be less than CHUNK_SIZE (%s); falling back to %s.",
            chunk_overlap,
            chunk_size,
            fallback_overlap,
        )
        chunk_overlap = fallback_overlap
    return chunk_size, chunk_overlap


# Storage directories
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Document ingestion, upload & chunking settings
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
CHUNK_SIZE, CHUNK_OVERLAP = resolve_chunk_settings()
MAX_UPLOAD_FILE_MB = get_int_config(
    "MAX_UPLOAD_FILE_MB",
    _DEFAULT_MAX_UPLOAD_FILE_MB,
    min_value=1,
    max_value=50,
)
MAX_UPLOAD_FILE_BYTES = MAX_UPLOAD_FILE_MB * 1024 * 1024
MAX_UPLOAD_FILES = get_int_config(
    "MAX_UPLOAD_FILES",
    _DEFAULT_MAX_UPLOAD_FILES,
    min_value=1,
    max_value=20,
)
GROQ_TIMEOUT_SECONDS = get_int_config(
    "GROQ_TIMEOUT_SECONDS",
    _DEFAULT_GROQ_TIMEOUT_SECONDS,
    min_value=5,
    max_value=120,
)

# Model & vector store defaults
CHROMA_COLLECTION_NAME = get_config_value(
    "CHROMA_COLLECTION_NAME", "opspilot_knowledge_base"
)
EMBEDDING_MODEL = get_config_value(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
GROQ_MODEL = get_config_value("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_API_KEY = get_config_value("GROQ_API_KEY", "")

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
_DEFAULT_LANGSMITH_PROJECT = "opspilot-ai"
LANGSMITH_PROJECT = (
    get_config_value("LANGSMITH_PROJECT", _DEFAULT_LANGSMITH_PROJECT)
    or _DEFAULT_LANGSMITH_PROJECT
)


def configure_langsmith() -> bool:
    """Enable LangSmith tracing only when explicitly enabled with a valid API key."""
    tracing_requested = get_config_value("LANGSMITH_TRACING", "false").lower() == "true"
    api_key = get_config_value("LANGSMITH_API_KEY", "")
    has_valid_key = bool(api_key) and api_key != _PLACEHOLDER_LANGSMITH_KEY
    project = (
        get_config_value("LANGSMITH_PROJECT", _DEFAULT_LANGSMITH_PROJECT)
        or _DEFAULT_LANGSMITH_PROJECT
    )

    if tracing_requested and has_valid_key:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGSMITH_PROJECT"] = project
        _logger.info("LangSmith tracing enabled for project '%s'.", project)
        return True

    os.environ["LANGSMITH_TRACING"] = "false"
    return False


LANGSMITH_TRACING = configure_langsmith()


def ensure_directories() -> None:
    """Create local upload and ChromaDB directories if they do not exist."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
