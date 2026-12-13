"""Minimal standard-library logging helper with sensitive data redaction."""

import logging
import os
import re
from typing import Any

_BASE_LOGGER_NAME = "opspilot"
_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_ALLOWED_LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

# Ordered from most specific tokens to generic key/value credentials and emails.
_REDACTION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9\-._~+/]+=*"),
        r"\1 [REDACTED]",
    ),
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\b"),
        "[REDACTED_JWT]",
    ),
    (
        re.compile(r"\bgsk_[A-Za-z0-9_-]{3,}\b"),
        "[REDACTED_GROQ_KEY]",
    ),
    (
        re.compile(r"\blsv2_[A-Za-z0-9_-]{3,}\b"),
        "[REDACTED_LANGSMITH_KEY]",
    ),
    (
        re.compile(r"\b(?:sb_publishable|sb_secret|sbp)_[A-Za-z0-9_-]{3,}\b"),
        "[REDACTED_SUPABASE_KEY]",
    ),
    (
        re.compile(
            r"(?i)"
            r"([\"']?\b(?:[a-z_]*password|passwd|pwd|groq_api_key|langsmith_api_key|"
            r"supabase_key|supabase_service_role_key|service_role_key|api_key|apikey|"
            r"access_token|refresh_token|id_token|token|secret)\b[\"']?\s*[:=]\s*)"
            r"(?:\"[^\"]*\"|'[^']*'|[^\s,;}]+)"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)([\"']?\bauthorization\b[\"']?\s*[:=]\s*)(?!(?:Bearer|Basic)\s+\[REDACTED\])"
            r"(?:\"[^\"]*\"|'[^']*'|[^\s,;}]+)"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
)


def redact_sensitive_text(text: Any) -> str:
    """Scrub API keys, tokens, JWTs, passwords, and emails from log text."""
    if text is None:
        return ""

    redacted = str(text)
    for pattern, replacement in _REDACTION_RULES:
        redacted = pattern.sub(replacement, redacted)
    return redacted


class SensitiveDataFilter(logging.Filter):
    """Logging filter that scrubs sensitive data before records reach handlers."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)

        record.msg = redact_sensitive_text(rendered)
        record.args = ()
        return True


class RedactingFormatter(logging.Formatter):
    """Formatter that also redacts formatted exception or traceback output."""

    def format(self, record: logging.LogRecord) -> str:
        return redact_sensitive_text(super().format(record))


def _resolve_log_level() -> int:
    """Resolve LOG_LEVEL safely from the environment, defaulting to INFO."""
    raw_level = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    return _ALLOWED_LOG_LEVELS.get(raw_level, logging.INFO)


def _attach_filter_once(target: logging.Filterer) -> None:
    """Attach SensitiveDataFilter once to avoid duplicate filters across reruns."""
    if not any(isinstance(existing, SensitiveDataFilter) for existing in target.filters):
        target.addFilter(SensitiveDataFilter())


def _configure_base_logger() -> logging.Logger:
    """Initialize the base 'opspilot' logger once with safe stream formatting."""
    base_logger = logging.getLogger(_BASE_LOGGER_NAME)
    base_logger.setLevel(_resolve_log_level())
    base_logger.propagate = False
    _attach_filter_once(base_logger)

    has_opspilot_handler = any(
        getattr(handler, "_opspilot_handler", False) for handler in base_logger.handlers
    )
    if not has_opspilot_handler:
        handler = logging.StreamHandler()
        handler._opspilot_handler = True  # type: ignore[attr-defined]
        handler.setFormatter(RedactingFormatter(_LOG_FORMAT))
        _attach_filter_once(handler)
        base_logger.addHandler(handler)

    return base_logger


def get_logger(name: str = _BASE_LOGGER_NAME) -> logging.Logger:
    """Return an application logger configured with sensitive-data redaction."""
    _configure_base_logger()

    clean_name = (name or _BASE_LOGGER_NAME).strip() or _BASE_LOGGER_NAME
    logger = logging.getLogger(clean_name)
    _attach_filter_once(logger)

    if clean_name != _BASE_LOGGER_NAME and not clean_name.startswith(f"{_BASE_LOGGER_NAME}."):
        logger.setLevel(_resolve_log_level())

    return logger
