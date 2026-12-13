"""Authenticated Supabase Storage and metadata service for persistent workspace documents."""

import hashlib
import re
import threading
import uuid
from pathlib import Path
from typing import Any

from src import auth, config, ingestion, tickets, vector_store as vs
from src.logging_utils import get_logger, redact_sensitive_text

_logger = get_logger("opspilot.documents")

DOCUMENT_STORAGE_BUCKET = "workspace-documents"
MAX_STORAGE_DOCUMENT_BYTES = 50 * 1024 * 1024  # 50 MiB SQL/bucket ceiling
ALLOWED_FILE_TYPES: dict[str, str] = {
    "pdf": "application/pdf",
    "txt": "text/plain",
}

_DOCUMENT_SELECT_COLUMNS = (
    "id, workspace_id, uploaded_by, filename, file_type, file_size_bytes, "
    "sha256_hash, storage_bucket, storage_path, chunk_count, created_at"
)
_UUID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_SAFE_CODE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_STORAGE_STEM_UNSAFE_PATTERN = re.compile(r"[^A-Za-z0-9_-]+")
_MAX_STORAGE_STEM_LEN = 120
_HYDRATION_LOCKS_GUARD = threading.Lock()
_WORKSPACE_HYDRATION_LOCKS: dict[str, threading.Lock] = {}


def _get_workspace_hydration_lock(workspace_id: str) -> threading.Lock:
    """Return a workspace-scoped lock to prevent duplicate concurrent hydration."""
    with _HYDRATION_LOCKS_GUARD:
        lock = _WORKSPACE_HYDRATION_LOCKS.get(workspace_id)
        if lock is None:
            lock = threading.Lock()
            _WORKSPACE_HYDRATION_LOCKS[workspace_id] = lock
        return lock


def _verify_workspace_access(
    auth_session: dict[str, Any] | None,
    workspace_id: str,
) -> str:
    """Verify workspace membership using authenticated session and return canonical UUID."""
    clean_ws_id = validate_uuid(workspace_id, "workspace_id")
    workspace = tickets.resolve_authorized_workspace(
        auth_session,
        workspace_id=clean_ws_id,
    )
    authorized_ws_id = validate_uuid(workspace.get("id"), "workspace_id")
    if authorized_ws_id != clean_ws_id:
        raise PermissionError("Workspace authorization failed.")
    return clean_ws_id


class DuplicateDocumentError(RuntimeError):
    """Raised when a document with the same content hash or path already exists in a workspace."""


class DocumentNotFoundError(RuntimeError):
    """Raised when a requested workspace document or Storage object does not exist."""


def validate_uuid(value: object, field_name: str = "ID") -> str:
    """Validate and normalize a canonical lowercase UUID string."""
    clean_value = str(value or "").strip().lower()
    if not _UUID_PATTERN.match(clean_value):
        raise ValueError(f"Invalid {field_name}.")
    return clean_value


def validate_sha256_hash(value: object) -> str:
    """Validate and normalize a 64-character lowercase SHA-256 hexdigest."""
    clean_hash = str(value or "").strip().lower()
    if not _SHA256_PATTERN.match(clean_hash):
        raise ValueError("Invalid SHA-256 document hash.")
    return clean_hash


def compute_sha256(file_bytes: object) -> str:
    """Compute the lowercase SHA-256 hexdigest for non-empty document bytes."""
    if not isinstance(file_bytes, (bytes, bytearray, memoryview)):
        raise ValueError("Document payload must be raw bytes.")
    raw = bytes(file_bytes)
    if not raw:
        raise ValueError("Document payload cannot be empty.")
    return hashlib.sha256(raw).hexdigest()


def _sanitize_storage_filename(validated_filename: str) -> tuple[str, str, str]:
    """Return (clean_storage_filename, file_type, content_type) for an already-validated filename."""
    path_obj = Path(validated_filename)
    file_type = path_obj.suffix.lower().lstrip(".")
    content_type = ALLOWED_FILE_TYPES.get(file_type)
    if content_type is None:
        supported = ", ".join(sorted(ALLOWED_FILE_TYPES))
        raise ValueError(f"Unsupported file type '{file_type}'. Allowed: {supported}.")

    clean_stem = _STORAGE_STEM_UNSAFE_PATTERN.sub("_", path_obj.stem)
    clean_stem = re.sub(r"_+", "_", clean_stem).strip("_-")
    if not clean_stem:
        clean_stem = "document"
    clean_stem = clean_stem[:_MAX_STORAGE_STEM_LEN].rstrip("_-") or "document"
    return f"{clean_stem}.{file_type}", file_type, content_type


def validate_file_type(
    file_type: object,
    filename: str | None = None,
) -> tuple[str, str]:
    """Validate file_type ('pdf' or 'txt'), confirming it matches filename if supplied."""
    clean_type = str(file_type or "").strip().lower().lstrip(".")
    content_type = ALLOWED_FILE_TYPES.get(clean_type)
    if content_type is None:
        supported = ", ".join(sorted(ALLOWED_FILE_TYPES))
        raise ValueError(f"Unsupported file type '{clean_type}'. Allowed: {supported}.")

    if filename is not None:
        expected_type = Path(filename).suffix.lower().lstrip(".")
        if expected_type != clean_type:
            raise ValueError("Document file_type does not match the filename extension.")
    return clean_type, content_type


def build_storage_path(workspace_id: str, document_id: str, filename: object) -> str:
    """Build the workspace-scoped Storage object key {workspace_id}/{document_id}/{clean_filename}."""
    clean_ws_id = validate_uuid(workspace_id, "workspace_id")
    clean_doc_id = validate_uuid(document_id, "document_id")
    display_name = ingestion.validate_upload_filename(filename)
    clean_filename, _, _ = _sanitize_storage_filename(display_name)
    return f"{clean_ws_id}/{clean_doc_id}/{clean_filename}"


def validate_storage_path(
    storage_path: object,
    workspace_id: str,
    *,
    document_id: str | None = None,
) -> str:
    """Validate that a Storage object key strictly follows {workspace_id}/{document_id}/{clean_filename}."""
    clean_ws_id = validate_uuid(workspace_id, "workspace_id")
    expected_doc_id = (
        validate_uuid(document_id, "document_id") if document_id is not None else None
    )

    if not isinstance(storage_path, str):
        raise ValueError("Invalid document storage path.")
    raw_path = storage_path.strip()
    if (
        not raw_path
        or raw_path != storage_path
        or raw_path.startswith("/")
        or raw_path.endswith("/")
        or "\\" in raw_path
        or ".." in raw_path
        or "%" in raw_path
        or "?" in raw_path
        or "#" in raw_path
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path)
    ):
        raise ValueError("Invalid document storage path.")

    parts = raw_path.split("/")
    if len(parts) != 3:
        raise ValueError("Invalid document storage path format.")

    ws_segment = validate_uuid(parts[0], "workspace_id")
    if ws_segment != clean_ws_id:
        raise PermissionError("Storage path does not match the active workspace.")

    doc_segment = validate_uuid(parts[1], "document_id")
    if expected_doc_id is not None and doc_segment != expected_doc_id:
        raise ValueError("Storage path does not match the document ID.")

    clean_file = ingestion.validate_upload_filename(parts[2])
    return f"{ws_segment}/{doc_segment}/{clean_file}"


def _resolve_effective_max_bytes(max_bytes: int | None) -> int:
    """Resolve and clamp the upload byte limit to the 50 MiB service ceiling."""
    if max_bytes is None:
        return MAX_STORAGE_DOCUMENT_BYTES
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("Maximum upload size limit must be a positive integer.")
    return min(max_bytes, MAX_STORAGE_DOCUMENT_BYTES)


def _validate_document_bytes(
    file_bytes: object,
    filename: str,
    max_bytes: int | None = None,
) -> bytes:
    """Validate raw document bytes are non-empty and within the allowed ceiling."""
    if not isinstance(file_bytes, (bytes, bytearray, memoryview)):
        raise ValueError("Document payload must be bytes.")
    effective_limit = _resolve_effective_max_bytes(max_bytes)
    payload = bytes(file_bytes) if not isinstance(file_bytes, bytes) else file_bytes
    byte_count = len(payload)
    if byte_count <= 0:
        raise ValueError(f"File '{filename}' is empty.")
    if byte_count > effective_limit:
        limit_mb = effective_limit / (1024 * 1024)
        limit_label = (
            f"{int(limit_mb)} MB"
            if effective_limit % (1024 * 1024) == 0
            else f"{effective_limit} bytes"
        )
        raise ValueError(
            f"File '{filename}' exceeds the maximum allowed size of {limit_label}."
        )
    return payload


def _extract_safe_status(exc: Exception) -> int | None:
    """Parse integer HTTP/Storage status codes safely from SDK exceptions."""
    raw_status = getattr(exc, "status", None)
    if raw_status is None:
        raw_status = getattr(exc, "status_code", None)
    if isinstance(raw_status, bool) or raw_status is None:
        return None
    try:
        parsed = int(raw_status)
    except (TypeError, ValueError):
        return None
    return parsed if 0 <= parsed <= 599 else None


def _build_document_exception(
    exc: Exception,
    fallback: str,
    *,
    workspace_id: str | None = None,
    document_id: str | None = None,
) -> Exception:
    """Log non-sensitive error metadata and map Supabase errors to safe user exceptions."""
    raw_code = str(getattr(exc, "code", "") or "").strip()
    safe_code = raw_code if _SAFE_CODE_PATTERN.match(raw_code) else ""
    safe_status = _extract_safe_status(exc)
    raw_message = str(getattr(exc, "message", None) or exc or "").strip().lower()

    _logger.error(
        "%s (%s, code=%s, status=%s, workspace=%s, document=%s)",
        fallback,
        type(exc).__name__,
        safe_code or "none",
        safe_status if safe_status is not None else "none",
        workspace_id or "none",
        document_id or "none",
    )

    if auth.is_confirmed_jwt_expiry(exc):
        return auth.SessionExpiredError(
            "Your session has expired or is unauthorized. Please sign in again."
        )

    if auth.is_api_key_error(exc):
        return RuntimeError(
            "Supabase rejected the request as unauthorized. Check SUPABASE_URL and your publishable SUPABASE_KEY."
        )

    if (
        safe_status == 429
        or "rate limit" in raw_message
        or "too many requests" in raw_message
    ):
        return RuntimeError(
            "Too many document storage requests right now. Please wait a moment and try again."
        )

    lower_code = safe_code.lower()
    if (
        safe_code == "23505"
        or ("23505" in raw_message and "duplicate key" in raw_message)
        or safe_status == 409
        or lower_code in {"duplicate", "resourcealreadyexists", "alreadyexists"}
        or "already exists" in raw_message
        or "duplicate key" in raw_message
    ):
        return DuplicateDocumentError(
            "This document already exists in this workspace."
        )

    if (
        safe_code == "42501"
        or safe_status == 403
        or "row-level security" in raw_message
        or "permission denied" in raw_message
        or "not allowed" in raw_message
    ):
        return RuntimeError(
            "You do not have permission to access or modify documents in this workspace."
        )

    if (
        safe_status == 404
        or lower_code in {"nosuchkey", "notfound", "not_found"}
        or "not found" in raw_message
    ):
        return DocumentNotFoundError(
            "The requested document was not found in workspace storage."
        )

    if (
        safe_status == 413
        or lower_code in {"payloadtoolarge", "entitytoolarge"}
        or "exceeded the maximum allowed size" in raw_message
        or "payload too large" in raw_message
    ):
        return RuntimeError(
            "The document exceeds the maximum allowed 50 MB size limit."
        )

    if (
        safe_status == 415
        or lower_code == "invalidmimetype"
        or safe_code in {"23503", "23514"}
        or "mime type" in raw_message
        or "foreign key" in raw_message
        or "check constraint" in raw_message
    ):
        return RuntimeError(
            "The document file type or metadata could not be validated."
        )

    if (
        (safe_status is not None and safe_status >= 500)
        or any(
            term in raw_message
            for term in ("timeout", "timed out", "connection", "connect", "network")
        )
    ):
        return RuntimeError(
            "Unable to reach document storage right now. Please try again shortly."
        )

    if safe_code:
        return RuntimeError(f"{fallback} (code: {safe_code})")
    return RuntimeError(fallback)


def _normalize_document_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize a PostgreSQL workspace_documents row into a consistent dictionary."""
    return {
        "id": str(row.get("id") or "").strip(),
        "workspace_id": str(row.get("workspace_id") or "").strip(),
        "uploaded_by": str(row.get("uploaded_by") or "").strip(),
        "filename": str(row.get("filename") or "").strip(),
        "file_type": str(row.get("file_type") or "").strip().lower(),
        "file_size_bytes": int(row.get("file_size_bytes") or 0),
        "sha256_hash": str(row.get("sha256_hash") or "").strip().lower(),
        "storage_bucket": str(row.get("storage_bucket") or DOCUMENT_STORAGE_BUCKET).strip(),
        "storage_path": str(row.get("storage_path") or "").strip(),
        "chunk_count": int(row.get("chunk_count") or 0),
        "created_at": str(row.get("created_at") or "").strip(),
    }


def upload_document_bytes(
    auth_session: dict[str, Any] | None,
    workspace_id: str,
    filename: str,
    file_bytes: bytes | bytearray | memoryview,
    *,
    document_id: str | None = None,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Upload PDF/TXT bytes to the private workspace-documents Storage bucket."""
    client = auth.create_authenticated_client(auth_session)
    clean_ws_id = validate_uuid(workspace_id, "workspace_id")
    clean_doc_id = (
        validate_uuid(document_id, "document_id")
        if document_id is not None
        else str(uuid.uuid4())
    )
    display_name = ingestion.validate_upload_filename(filename)
    clean_filename, file_type, content_type = _sanitize_storage_filename(display_name)
    payload = _validate_document_bytes(file_bytes, display_name, max_bytes=max_bytes)

    sha256_hash = compute_sha256(payload)
    storage_path = f"{clean_ws_id}/{clean_doc_id}/{clean_filename}"

    try:
        # Never set x-upsert=true because storage.objects intentionally omits UPDATE RLS.
        client.storage.from_(DOCUMENT_STORAGE_BUCKET).upload(
            storage_path,
            payload,
            file_options={
                "content-type": content_type,
                "x-upsert": "false",
            },
        )
    except Exception as exc:
        raise _build_document_exception(
            exc,
            "Unable to upload document to workspace storage right now.",
            workspace_id=clean_ws_id,
            document_id=clean_doc_id,
        ) from exc

    return {
        "id": clean_doc_id,
        "workspace_id": clean_ws_id,
        "filename": display_name,
        "clean_filename": clean_filename,
        "file_type": file_type,
        "file_size_bytes": len(payload),
        "sha256_hash": sha256_hash,
        "storage_bucket": DOCUMENT_STORAGE_BUCKET,
        "storage_path": storage_path,
    }


def download_document_bytes(
    auth_session: dict[str, Any] | None,
    workspace_id: str,
    storage_path: str,
) -> bytes:
    """Download document bytes from the private workspace-documents Storage bucket."""
    client = auth.create_authenticated_client(auth_session)
    clean_ws_id = validate_uuid(workspace_id, "workspace_id")
    clean_path = validate_storage_path(storage_path, clean_ws_id)

    try:
        raw_data = client.storage.from_(DOCUMENT_STORAGE_BUCKET).download(clean_path)
    except Exception as exc:
        raise _build_document_exception(
            exc,
            "Unable to download document from workspace storage right now.",
            workspace_id=clean_ws_id,
        ) from exc

    if not isinstance(raw_data, (bytes, bytearray)) or len(raw_data) == 0:
        raise RuntimeError("Downloaded document payload from storage was empty or invalid.")
    return bytes(raw_data)


def delete_storage_object(
    auth_session: dict[str, Any] | None,
    workspace_id: str,
    storage_path: str,
) -> dict[str, str]:
    """Delete a stored object from the private workspace-documents Storage bucket."""
    client = auth.create_authenticated_client(auth_session)
    clean_ws_id = validate_uuid(workspace_id, "workspace_id")
    clean_path = validate_storage_path(storage_path, clean_ws_id)

    try:
        client.storage.from_(DOCUMENT_STORAGE_BUCKET).remove([clean_path])
    except Exception as exc:
        raise _build_document_exception(
            exc,
            "Unable to delete document object from workspace storage right now.",
            workspace_id=clean_ws_id,
        ) from exc

    return {
        "storage_bucket": DOCUMENT_STORAGE_BUCKET,
        "storage_path": clean_path,
    }


def insert_document_metadata(
    auth_session: dict[str, Any] | None,
    *,
    workspace_id: str,
    filename: str,
    file_type: str,
    file_size_bytes: int,
    sha256_hash: str,
    storage_path: str,
    document_id: str | None = None,
    storage_bucket: str = DOCUMENT_STORAGE_BUCKET,
    chunk_count: int = 0,
    uploaded_by: str | None = None,
) -> dict[str, Any]:
    """Insert a persisted document metadata record into public.workspace_documents."""
    client = auth.create_authenticated_client(auth_session)
    clean_ws_id = validate_uuid(workspace_id, "workspace_id")
    clean_doc_id = (
        validate_uuid(document_id, "document_id")
        if document_id is not None
        else str(uuid.uuid4())
    )
    display_name = ingestion.validate_upload_filename(filename)
    clean_type, _ = validate_file_type(file_type, filename=display_name)
    clean_hash = validate_sha256_hash(sha256_hash)

    clean_bucket = str(storage_bucket or "").strip()
    if clean_bucket != DOCUMENT_STORAGE_BUCKET:
        raise ValueError(f"Unsupported storage bucket '{clean_bucket}'.")

    clean_path = validate_storage_path(
        storage_path,
        clean_ws_id,
        document_id=clean_doc_id,
    )

    if (
        isinstance(file_size_bytes, bool)
        or not isinstance(file_size_bytes, int)
        or file_size_bytes <= 0
        or file_size_bytes > MAX_STORAGE_DOCUMENT_BYTES
    ):
        raise ValueError("file_size_bytes must be between 1 byte and 50 MB.")

    if isinstance(chunk_count, bool) or not isinstance(chunk_count, int) or chunk_count < 0:
        raise ValueError("chunk_count must be a non-negative integer.")

    caller_user_id = auth.resolve_authenticated_user_id(client, auth_session)
    if uploaded_by is not None and str(uploaded_by).strip() != caller_user_id:
        raise PermissionError("Document uploader must match the authenticated user.")

    insert_payload = {
        "id": clean_doc_id,
        "workspace_id": clean_ws_id,
        "uploaded_by": caller_user_id,
        "filename": display_name,
        "file_type": clean_type,
        "file_size_bytes": file_size_bytes,
        "sha256_hash": clean_hash,
        "storage_bucket": DOCUMENT_STORAGE_BUCKET,
        "storage_path": clean_path,
        "chunk_count": chunk_count,
    }

    try:
        response = client.table("workspace_documents").insert(insert_payload).execute()
    except Exception as exc:
        raise _build_document_exception(
            exc,
            "Unable to save document metadata right now.",
            workspace_id=clean_ws_id,
            document_id=clean_doc_id,
        ) from exc

    rows = response.data if isinstance(response.data, list) else []
    if not rows or not isinstance(rows[0], dict):
        raise RuntimeError("Document database did not confirm the saved metadata.")

    return _normalize_document_row(rows[0])


def list_document_metadata(
    auth_session: dict[str, Any] | None,
    workspace_id: str,
) -> list[dict[str, Any]]:
    """List persisted document metadata rows for a workspace, newest first."""
    client = auth.create_authenticated_client(auth_session)
    clean_ws_id = validate_uuid(workspace_id, "workspace_id")

    try:
        response = (
            client.table("workspace_documents")
            .select(_DOCUMENT_SELECT_COLUMNS)
            .eq("workspace_id", clean_ws_id)
            .order("created_at", desc=True)
            .execute()
        )
    except Exception as exc:
        raise _build_document_exception(
            exc,
            "Unable to load workspace documents right now.",
            workspace_id=clean_ws_id,
        ) from exc

    rows = response.data if isinstance(response.data, list) else []
    return [_normalize_document_row(row) for row in rows if isinstance(row, dict)]


def get_document_metadata(
    auth_session: dict[str, Any] | None,
    workspace_id: str,
    document_id: str,
) -> dict[str, Any] | None:
    """Fetch a single persisted document metadata record scoped to a workspace."""
    client = auth.create_authenticated_client(auth_session)
    clean_ws_id = validate_uuid(workspace_id, "workspace_id")
    clean_doc_id = validate_uuid(document_id, "document_id")

    try:
        response = (
            client.table("workspace_documents")
            .select(_DOCUMENT_SELECT_COLUMNS)
            .eq("workspace_id", clean_ws_id)
            .eq("id", clean_doc_id)
            .limit(1)
            .execute()
        )
    except Exception as exc:
        raise _build_document_exception(
            exc,
            "Unable to look up workspace document metadata right now.",
            workspace_id=clean_ws_id,
            document_id=clean_doc_id,
        ) from exc

    rows = response.data if isinstance(response.data, list) else []
    if not rows or not isinstance(rows[0], dict):
        return None
    return _normalize_document_row(rows[0])


def get_document_by_hash(
    auth_session: dict[str, Any] | None,
    workspace_id: str,
    sha256_hash: str,
) -> dict[str, Any] | None:
    """Look up a workspace document by SHA-256 content hash for deduplication."""
    client = auth.create_authenticated_client(auth_session)
    clean_ws_id = validate_uuid(workspace_id, "workspace_id")
    clean_hash = validate_sha256_hash(sha256_hash)

    try:
        response = (
            client.table("workspace_documents")
            .select(_DOCUMENT_SELECT_COLUMNS)
            .eq("workspace_id", clean_ws_id)
            .eq("sha256_hash", clean_hash)
            .limit(1)
            .execute()
        )
    except Exception as exc:
        raise _build_document_exception(
            exc,
            "Unable to verify existing workspace documents right now.",
            workspace_id=clean_ws_id,
        ) from exc

    rows = response.data if isinstance(response.data, list) else []
    if not rows or not isinstance(rows[0], dict):
        return None
    return _normalize_document_row(rows[0])


def delete_document_metadata(
    auth_session: dict[str, Any] | None,
    workspace_id: str,
    document_id: str,
) -> dict[str, Any]:
    """Delete a persisted document metadata record scoped to a workspace."""
    client = auth.create_authenticated_client(auth_session)
    clean_ws_id = validate_uuid(workspace_id, "workspace_id")
    clean_doc_id = validate_uuid(document_id, "document_id")

    try:
        response = (
            client.table("workspace_documents")
            .delete()
            .eq("workspace_id", clean_ws_id)
            .eq("id", clean_doc_id)
            .execute()
        )
    except Exception as exc:
        raise _build_document_exception(
            exc,
            "Unable to delete document metadata right now.",
            workspace_id=clean_ws_id,
            document_id=clean_doc_id,
        ) from exc

    rows = response.data if isinstance(response.data, list) else []
    if not rows or not isinstance(rows[0], dict):
        raise ValueError("Document was not found in this workspace.")

    return _normalize_document_row(rows[0])


def _build_orphan_record(uploaded: dict[str, Any]) -> dict[str, str]:
    """Return non-sensitive identifiers needed to reconcile an orphaned Storage object."""
    return {
        "id": str(uploaded.get("id") or "").strip(),
        "workspace_id": str(uploaded.get("workspace_id") or "").strip(),
        "filename": str(uploaded.get("filename") or "").strip(),
        "sha256_hash": str(uploaded.get("sha256_hash") or "").strip(),
        "storage_bucket": str(uploaded.get("storage_bucket") or DOCUMENT_STORAGE_BUCKET).strip(),
        "storage_path": str(uploaded.get("storage_path") or "").strip(),
    }


def _attempt_upload_rollback(
    auth_session: dict[str, Any] | None,
    uploaded: dict[str, Any],
    meta_exc: Exception,
) -> None:
    """Best-effort Storage cleanup on metadata failure; tags orphans for later reconciliation."""
    clean_ws_id = str(uploaded.get("workspace_id") or "").strip()
    storage_path = str(uploaded.get("storage_path") or "").strip()
    cleanup_session = auth_session

    if (
        isinstance(meta_exc, auth.SessionExpiredError)
        and isinstance(auth_session, dict)
        and str(auth_session.get("refresh_token") or "").strip()
    ):
        try:
            refreshed_session, _ = auth.restore_or_verify_session(auth_session)
            if refreshed_session is not None:
                cleanup_session = refreshed_session
        except Exception as refresh_exc:
            _logger.warning(
                "Session refresh unavailable during upload rollback (%s, workspace=%s, document=%s).",
                type(refresh_exc).__name__,
                clean_ws_id,
                uploaded.get("id"),
            )

    try:
        delete_storage_object(cleanup_session, clean_ws_id, storage_path)
    except DocumentNotFoundError:
        return
    except Exception as cleanup_exc:
        orphan_record = _build_orphan_record(uploaded)
        try:
            setattr(meta_exc, "orphan_storage_object", orphan_record)
        except Exception:
            pass
        _logger.warning(
            "Orphaned Storage object pending reconciliation (%s, workspace=%s, document=%s, bucket=%s).",
            type(cleanup_exc).__name__,
            orphan_record["workspace_id"],
            orphan_record["id"],
            orphan_record["storage_bucket"],
        )


def reconcile_orphaned_storage_object(
    auth_session: dict[str, Any] | None,
    orphan_record: dict[str, Any],
) -> dict[str, Any]:
    """Safely remove a tracked orphaned Storage object once metadata absence is verified."""
    if not isinstance(orphan_record, dict):
        raise ValueError("Invalid orphaned storage object descriptor.")

    clean_ws_id = validate_uuid(orphan_record.get("workspace_id"), "workspace_id")
    raw_doc_id = orphan_record.get("id")
    clean_doc_id = validate_uuid(raw_doc_id, "document_id") if raw_doc_id else None
    clean_path = validate_storage_path(
        orphan_record.get("storage_path"),
        clean_ws_id,
        document_id=clean_doc_id,
    )

    if clean_doc_id is not None:
        existing_doc = get_document_metadata(auth_session, clean_ws_id, clean_doc_id)
        if existing_doc is not None and existing_doc.get("storage_path") == clean_path:
            return {
                "reconciled": False,
                "status": "in_use",
                "storage_bucket": DOCUMENT_STORAGE_BUCKET,
                "storage_path": clean_path,
            }

    raw_hash = str(orphan_record.get("sha256_hash") or "").strip()
    if raw_hash:
        clean_hash = validate_sha256_hash(raw_hash)
        existing_hash_doc = get_document_by_hash(auth_session, clean_ws_id, clean_hash)
        if existing_hash_doc is not None and existing_hash_doc.get("storage_path") == clean_path:
            return {
                "reconciled": False,
                "status": "in_use",
                "storage_bucket": DOCUMENT_STORAGE_BUCKET,
                "storage_path": clean_path,
            }

    try:
        delete_storage_object(auth_session, clean_ws_id, clean_path)
        status = "deleted"
    except DocumentNotFoundError:
        status = "already_missing"

    return {
        "reconciled": True,
        "status": status,
        "storage_bucket": DOCUMENT_STORAGE_BUCKET,
        "storage_path": clean_path,
    }


def upload_workspace_document(
    auth_session: dict[str, Any] | None,
    workspace_id: str,
    filename: str,
    file_bytes: bytes | bytearray | memoryview,
    *,
    document_id: str | None = None,
    chunk_count: int = 0,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Upload bytes to private Storage and persist metadata, rolling back orphaned objects."""
    clean_ws_id = validate_uuid(workspace_id, "workspace_id")
    clean_doc_id = (
        validate_uuid(document_id, "document_id")
        if document_id is not None
        else str(uuid.uuid4())
    )
    display_name = ingestion.validate_upload_filename(filename)
    payload = _validate_document_bytes(file_bytes, display_name, max_bytes=max_bytes)

    if isinstance(chunk_count, bool) or not isinstance(chunk_count, int) or chunk_count < 0:
        raise ValueError("chunk_count must be a non-negative integer.")

    content_hash = compute_sha256(payload)
    existing = get_document_by_hash(auth_session, clean_ws_id, content_hash)
    if existing is not None:
        raise DuplicateDocumentError(
            f"Document '{existing['filename']}' already exists in this workspace."
        )

    uploaded = upload_document_bytes(
        auth_session,
        clean_ws_id,
        display_name,
        payload,
        document_id=clean_doc_id,
        max_bytes=max_bytes,
    )

    try:
        return insert_document_metadata(
            auth_session,
            workspace_id=clean_ws_id,
            document_id=uploaded["id"],
            filename=uploaded["filename"],
            file_type=uploaded["file_type"],
            file_size_bytes=uploaded["file_size_bytes"],
            sha256_hash=uploaded["sha256_hash"],
            storage_bucket=uploaded["storage_bucket"],
            storage_path=uploaded["storage_path"],
            chunk_count=chunk_count,
        )
    except Exception as meta_exc:
        _attempt_upload_rollback(auth_session, uploaded, meta_exc)
        raise


def delete_workspace_document(
    auth_session: dict[str, Any] | None,
    workspace_id: str,
    document_id: str,
) -> dict[str, Any]:
    """Delete Storage first and metadata second so retries can recover from partial failure."""
    clean_ws_id = validate_uuid(workspace_id, "workspace_id")
    clean_doc_id = validate_uuid(document_id, "document_id")

    existing = get_document_metadata(auth_session, clean_ws_id, clean_doc_id)
    if existing is None:
        raise ValueError("Document was not found in this workspace.")

    try:
        delete_storage_object(auth_session, clean_ws_id, existing["storage_path"])
    except DocumentNotFoundError:
        _logger.info(
            "Storage object already missing before metadata delete (workspace=%s, document=%s).",
            clean_ws_id,
            clean_doc_id,
        )

    try:
        return delete_document_metadata(auth_session, clean_ws_id, clean_doc_id)
    except Exception:
        _logger.warning(
            "Storage object deleted, but metadata deletion failed; metadata remains for safe delete retry (workspace=%s, document=%s).",
            clean_ws_id,
            clean_doc_id,
        )
        raise


def reconcile_workspace_orphaned_objects(
    auth_session: dict[str, Any] | None,
    workspace_id: str,
) -> dict[str, Any]:
    """Identify and remove unreferenced Storage objects for a workspace under user RLS."""
    clean_ws_id = _verify_workspace_access(auth_session, workspace_id)
    metadata_rows = list_document_metadata(auth_session, clean_ws_id)
    known_paths = {
        str(row.get("storage_path") or "").strip()
        for row in metadata_rows
        if str(row.get("storage_path") or "").strip()
    }

    client = auth.create_authenticated_client(auth_session)
    try:
        folder_entries = client.storage.from_(DOCUMENT_STORAGE_BUCKET).list(clean_ws_id)
    except Exception as exc:
        raise _build_document_exception(
            exc,
            "Unable to list workspace storage objects right now.",
            workspace_id=clean_ws_id,
        ) from exc

    deleted_paths: list[str] = []
    failed_paths: list[str] = []
    for folder in folder_entries if isinstance(folder_entries, list) else []:
        if not isinstance(folder, dict):
            continue
        folder_name = str(folder.get("name") or "").strip()
        if not _UUID_PATTERN.match(folder_name.lower()):
            continue
        doc_segment = folder_name.lower()

        try:
            file_entries = client.storage.from_(DOCUMENT_STORAGE_BUCKET).list(
                f"{clean_ws_id}/{doc_segment}"
            )
        except Exception as exc:
            mapped = _build_document_exception(
                exc,
                "Unable to inspect workspace storage folder right now.",
                workspace_id=clean_ws_id,
                document_id=doc_segment,
            )
            if isinstance(mapped, (auth.SessionExpiredError, PermissionError)):
                raise mapped from exc
            failed_paths.append(f"{clean_ws_id}/{doc_segment}")
            continue

        for item in file_entries if isinstance(file_entries, list) else []:
            if not isinstance(item, dict) or item.get("id") is None:
                continue
            item_name = str(item.get("name") or "").strip()
            if not item_name:
                continue
            try:
                candidate_path = validate_storage_path(
                    f"{clean_ws_id}/{doc_segment}/{item_name}",
                    clean_ws_id,
                    document_id=doc_segment,
                )
            except (ValueError, PermissionError):
                continue

            if candidate_path in known_paths:
                continue

            try:
                delete_storage_object(auth_session, clean_ws_id, candidate_path)
                deleted_paths.append(candidate_path)
            except DocumentNotFoundError:
                continue
            except Exception as exc:
                if isinstance(exc, (auth.SessionExpiredError, PermissionError)):
                    raise
                failed_paths.append(candidate_path)

    return {
        "workspace_id": clean_ws_id,
        "deleted_paths": deleted_paths,
        "failed_paths": failed_paths,
    }


def _safe_cleanup_failed_index_chunks(
    workspace_id: str,
    document_id: str,
    target_store: Any,
) -> None:
    """Best-effort cleanup of stale/partial chunks so failed documents are not half-indexed."""
    try:
        vs.delete_document_chunks(workspace_id, document_id, vector_store=target_store)
    except Exception as cleanup_exc:
        _logger.warning(
            "Unable to clean up stale Chroma chunks (%s, workspace=%s, document=%s).",
            type(cleanup_exc).__name__,
            workspace_id,
            document_id,
        )


def _hydrate_single_document(
    auth_session: dict[str, Any] | None,
    workspace_id: str,
    row: dict[str, Any],
    indexed_hashes: dict[str, set[str]],
    target_store: Any,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[str, int, dict[str, str] | None]:
    """Hydrate one persisted document row into Chroma, skipping already-matched hashes."""
    doc_id = str(row.get("id") or "").strip()
    filename = str(row.get("filename") or "").strip()
    file_type = str(row.get("file_type") or "").strip().lower()
    expected_hash = str(row.get("sha256_hash") or "").strip().lower()
    storage_path = str(row.get("storage_path") or "").strip()

    existing_hashes = indexed_hashes.get(doc_id, set())
    if expected_hash and existing_hashes == {expected_hash}:
        return "already_indexed", 0, None

    if existing_hashes:
        _safe_cleanup_failed_index_chunks(workspace_id, doc_id, target_store)

    try:
        file_bytes = download_document_bytes(auth_session, workspace_id, storage_path)
    except (auth.SessionExpiredError, PermissionError):
        raise
    except DocumentNotFoundError:
        _logger.warning(
            "Missing Storage object during workspace hydration (workspace=%s, document=%s).",
            workspace_id,
            doc_id,
        )
        return (
            "missing_storage",
            0,
            {
                "id": doc_id,
                "filename": filename,
                "reason": "missing_storage",
                "error": "Storage object is missing.",
            },
        )
    except (ValueError, RuntimeError) as exc:
        return (
            "failed",
            0,
            {
                "id": doc_id,
                "filename": filename,
                "reason": "download_failed",
                "error": redact_sensitive_text(str(exc)),
            },
        )

    actual_hash = compute_sha256(file_bytes)
    if expected_hash and actual_hash != expected_hash:
        return (
            "failed",
            0,
            {
                "id": doc_id,
                "filename": filename,
                "reason": "hash_mismatch",
                "error": "Downloaded document content does not match expected SHA-256 hash.",
            },
        )

    try:
        chunks = ingestion.ingest_bytes(
            file_bytes,
            filename,
            file_type=file_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_bytes=MAX_STORAGE_DOCUMENT_BYTES,
        )
    except ValueError as exc:
        return (
            "failed",
            0,
            {
                "id": doc_id,
                "filename": filename,
                "reason": "parse_failed",
                "error": redact_sensitive_text(str(exc)),
            },
        )

    if not chunks:
        return (
            "failed",
            0,
            {
                "id": doc_id,
                "filename": filename,
                "reason": "empty_chunks",
                "error": "Document produced no indexable text chunks.",
            },
        )

    try:
        added_ids = vs.add_documents(
            chunks,
            vector_store=target_store,
            workspace_id=workspace_id,
            document_id=doc_id,
            sha256_hash=expected_hash or actual_hash,
        )
    except Exception as exc:
        _safe_cleanup_failed_index_chunks(workspace_id, doc_id, target_store)
        return (
            "failed",
            0,
            {
                "id": doc_id,
                "filename": filename,
                "reason": "index_failed",
                "error": redact_sensitive_text(str(exc)),
            },
        )

    return "hydrated", len(added_ids), None


def hydrate_workspace_documents(
    auth_session: dict[str, Any] | None,
    workspace_id: str,
    *,
    vector_store: Any | None = None,
    persist_directory: str | Path = config.CHROMA_DIR,
    collection_name: str = config.CHROMA_COLLECTION_NAME,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> dict[str, Any]:
    """Lazily rebuild/update a workspace's ChromaDB index from persisted Supabase documents."""
    clean_ws_id = _verify_workspace_access(auth_session, workspace_id)

    already_indexed_ids: list[str] = []
    hydrated_ids: list[str] = []
    missing_storage_ids: list[str] = []
    failed_documents: list[dict[str, str]] = []
    indexed_chunks = 0

    with _get_workspace_hydration_lock(clean_ws_id):
        target_store = (
            vector_store
            if vector_store is not None
            else vs.get_vector_store(
                persist_directory=persist_directory,
                collection_name=collection_name,
            )
        )
        metadata_rows = list_document_metadata(auth_session, clean_ws_id)
        if not metadata_rows:
            return {
                "workspace_id": clean_ws_id,
                "total_documents": 0,
                "already_indexed_ids": [],
                "hydrated_ids": [],
                "missing_storage_ids": [],
                "failed_documents": [],
                "indexed_chunks": 0,
            }

        indexed_hashes = vs.get_indexed_document_hashes(
            clean_ws_id,
            vector_store=target_store,
        )

        for row in metadata_rows:
            doc_id = str(row.get("id") or "").strip()
            status, chunk_count, error_info = _hydrate_single_document(
                auth_session,
                clean_ws_id,
                row,
                indexed_hashes,
                target_store,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            if status == "already_indexed":
                already_indexed_ids.append(doc_id)
            elif status == "hydrated":
                hydrated_ids.append(doc_id)
                indexed_chunks += chunk_count
            elif status == "missing_storage":
                missing_storage_ids.append(doc_id)
                if error_info is not None:
                    failed_documents.append(error_info)
            else:
                if error_info is not None:
                    failed_documents.append(error_info)

    return {
        "workspace_id": clean_ws_id,
        "total_documents": len(metadata_rows),
        "already_indexed_ids": already_indexed_ids,
        "hydrated_ids": hydrated_ids,
        "missing_storage_ids": missing_storage_ids,
        "failed_documents": failed_documents,
        "indexed_chunks": indexed_chunks,
    }


def delete_workspace_document_and_chunks(
    auth_session: dict[str, Any] | None,
    workspace_id: str,
    document_id: str,
    *,
    vector_store: Any | None = None,
    persist_directory: str | Path = config.CHROMA_DIR,
    collection_name: str = config.CHROMA_COLLECTION_NAME,
) -> dict[str, Any]:
    """Delete Chroma chunks, Storage object, and metadata row safely with retry consistency."""
    clean_ws_id = _verify_workspace_access(auth_session, workspace_id)
    clean_doc_id = validate_uuid(document_id, "document_id")

    with _get_workspace_hydration_lock(clean_ws_id):
        existing = get_document_metadata(auth_session, clean_ws_id, clean_doc_id)
        if existing is None:
            raise ValueError("Document was not found in this workspace.")

        deleted_chunks = vs.delete_document_chunks(
            clean_ws_id,
            clean_doc_id,
            vector_store=vector_store,
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
        deleted_meta = delete_workspace_document(auth_session, clean_ws_id, clean_doc_id)

    return {
        **deleted_meta,
        "deleted_chunks": deleted_chunks,
    }
