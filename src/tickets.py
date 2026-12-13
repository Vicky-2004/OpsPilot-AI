"""Authenticated Supabase PostgreSQL operations for workspaces and support tickets."""

import re
import uuid
from typing import Any

from supabase import Client

from src import auth
from src.logging_utils import get_logger

_logger = get_logger("opspilot.tickets")

DEFAULT_WORKSPACE_NAME = "Default Workspace"
ALLOWED_TICKET_STATUSES = ("open", "in_progress", "closed")
_TICKET_SELECT_COLUMNS = (
    "id, ticket_id, workspace_id, project_id, created_by, "
    "title, description, status, created_at, updated_at"
)
_SAFE_CODE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def generate_ticket_id() -> str:
    """Generate a human-readable ticket identifier such as 'TKT-A1B2C3D4'."""
    return f"TKT-{uuid.uuid4().hex[:8].upper()}"


def _format_ticket_error(exc: Exception, fallback: str) -> str:
    """Convert database/PostgREST errors into safe user-facing messages."""
    raw_code = str(getattr(exc, "code", "") or "").strip()
    safe_code = raw_code if _SAFE_CODE_PATTERN.match(raw_code) else ""
    raw_message = str(getattr(exc, "message", None) or exc or "").strip().lower()

    if safe_code == "42501" or "row-level security" in raw_message or "permission denied" in raw_message:
        return "You do not have permission to access or modify this workspace ticket."
    if safe_code in {"PGRST301", "PGRST302"} or "jwt" in raw_message or "unauthorized" in raw_message:
        return "Your session has expired or is unauthorized. Please sign in again."
    if safe_code == "23505" or "duplicate key" in raw_message:
        return "A ticket with that ID already exists. Please try again."
    if safe_code in {"23503", "23514"} or "foreign key" in raw_message or "check constraint" in raw_message:
        return "The ticket details or workspace reference could not be validated."
    if any(term in raw_message for term in ("timeout", "timed out", "connection", "connect", "network")):
        return "Unable to reach the ticket database right now. Please try again shortly."

    if safe_code:
        return f"{fallback} (code: {safe_code})"
    return fallback


def _is_confirmed_jwt_expiry(exc: Exception) -> bool:
    """Return True only when PostgREST/Supabase confirms JWT expiry or invalid auth."""
    raw_code = str(getattr(exc, "code", "") or "").strip()
    safe_code = raw_code if _SAFE_CODE_PATTERN.match(raw_code) else ""
    raw_status = getattr(exc, "status", None) or getattr(exc, "status_code", None)
    raw_message = str(getattr(exc, "message", None) or exc or "").strip().lower()

    if safe_code in {"PGRST301", "PGRST302", "bad_jwt", "invalid_jwt"}:
        return True
    if raw_status == 401:
        return True
    return any(
        term in raw_message
        for term in ("jwt expired", "invalid jwt", "token is expired", "expired jwt")
    )


def _is_duplicate_key_error(exc: Exception) -> bool:
    """Return True only for a genuine PostgreSQL 23505 unique-key collision."""
    raw_code = str(getattr(exc, "code", "") or "").strip()
    if raw_code == "23505":
        return True
    raw_message = str(getattr(exc, "message", None) or exc or "").strip().lower()
    return "23505" in raw_message and "duplicate key" in raw_message


def _build_ticket_exception(exc: Exception, fallback: str) -> Exception:
    """Log safely and return SessionExpiredError on confirmed JWT expiry, else RuntimeError."""
    _logger.error("%s (%s): %s", fallback, type(exc).__name__, exc)
    safe_message = _format_ticket_error(exc, fallback)
    if _is_confirmed_jwt_expiry(exc):
        return auth.SessionExpiredError(safe_message)
    return RuntimeError(safe_message)


def _resolve_authenticated_user_id(
    client: Client,
    auth_session: dict[str, Any],
) -> str:
    """Return the authenticated caller's user ID, verifying via Supabase if omitted."""
    user_dict = auth_session.get("user") if isinstance(auth_session, dict) else None
    if isinstance(user_dict, dict):
        user_id = str(user_dict.get("id") or "").strip()
        if user_id:
            return user_id

    access_token = str(auth_session.get("access_token") or "").strip()
    if not access_token:
        raise PermissionError("Authentication required.")

    try:
        user_response = client.auth.get_user(access_token)
    except Exception as exc:
        _logger.warning("Failed to resolve authenticated user via get_user: %s", exc)
        if _is_confirmed_jwt_expiry(exc):
            raise auth.SessionExpiredError(
                "Your session has expired or is unauthorized. Please sign in again."
            ) from exc
        raw_message = str(getattr(exc, "message", None) or exc or "").strip().lower()
        if any(
            term in raw_message
            for term in ("timeout", "timed out", "connection", "connect", "network")
        ):
            raise RuntimeError(
                "Unable to verify your session right now. Please try again shortly."
            ) from exc
        raise auth.SessionExpiredError(
            "Your session is invalid or expired. Please sign in again."
        ) from exc

    user_obj = (
        user_response.get("user")
        if isinstance(user_response, dict)
        else getattr(user_response, "user", None)
    )
    resolved_id = (
        str(user_obj.get("id") or "").strip()
        if isinstance(user_obj, dict)
        else str(getattr(user_obj, "id", "") or "").strip()
    )
    if not resolved_id:
        raise PermissionError("Authentication required.")
    return resolved_id


def _normalize_status(status: str) -> str:
    """Validate and normalize ticket status against the schema check constraint."""
    normalized = str(status or "").strip().lower().replace(" ", "_")
    if normalized not in ALLOWED_TICKET_STATUSES:
        allowed_text = ", ".join(ALLOWED_TICKET_STATUSES)
        raise ValueError(f"Invalid ticket status. Choose one of: {allowed_text}.")
    return normalized


def _normalize_ticket_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize a PostgreSQL ticket row into the UI-compatible dictionary shape."""
    return {
        "id": row.get("id"),
        "ticket_id": str(row.get("ticket_id") or "").strip(),
        "workspace_id": str(row.get("workspace_id") or "").strip(),
        "project_id": row.get("project_id"),
        "created_by": str(row.get("created_by") or "").strip(),
        "title": str(row.get("title") or "").strip(),
        "description": str(row.get("description") or "").strip(),
        "status": str(row.get("status") or "open").strip().lower(),
        "created_at": str(row.get("created_at") or "").strip(),
        "updated_at": str(row.get("updated_at") or "").strip(),
    }


def _find_existing_workspace(
    client: Client,
    user_id: str,
) -> dict[str, Any] | None:
    """Look up the user's earliest authorized workspace without creating duplicates."""
    try:
        member_resp = (
            client.table("workspace_members")
            .select("workspace_id, role, created_at")
            .eq("user_id", user_id)
            .order("created_at", desc=False)
            .limit(1)
            .execute()
        )
        member_rows = member_resp.data if isinstance(member_resp.data, list) else []
        if member_rows and isinstance(member_rows[0], dict):
            ws_id = str(member_rows[0].get("workspace_id") or "").strip()
            if ws_id:
                ws_resp = (
                    client.table("workspaces")
                    .select("id, name, owner_user_id, created_at")
                    .eq("id", ws_id)
                    .limit(1)
                    .execute()
                )
                ws_rows = ws_resp.data if isinstance(ws_resp.data, list) else []
                if ws_rows and isinstance(ws_rows[0], dict):
                    return dict(ws_rows[0])

        owner_resp = (
            client.table("workspaces")
            .select("id, name, owner_user_id, created_at")
            .eq("owner_user_id", user_id)
            .order("created_at", desc=False)
            .limit(1)
            .execute()
        )
        owner_rows = owner_resp.data if isinstance(owner_resp.data, list) else []
        if owner_rows and isinstance(owner_rows[0], dict):
            return dict(owner_rows[0])
    except Exception as exc:
        raise _build_ticket_exception(
            exc, "Unable to verify workspace membership right now."
        ) from exc

    return None


def ensure_default_workspace(
    auth_session: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return the user's existing workspace or create one default workspace."""
    client = auth.create_authenticated_client(auth_session)
    assert isinstance(auth_session, dict)
    user_id = _resolve_authenticated_user_id(client, auth_session)

    existing = _find_existing_workspace(client, user_id)
    if existing is not None:
        return existing

    try:
        insert_resp = (
            client.table("workspaces")
            .insert(
                {
                    "name": DEFAULT_WORKSPACE_NAME,
                    "owner_user_id": user_id,
                }
            )
            .execute()
        )
    except Exception as exc:
        raise _build_ticket_exception(
            exc, "Unable to create your default workspace right now."
        ) from exc

    rows = insert_resp.data if isinstance(insert_resp.data, list) else []
    if rows and isinstance(rows[0], dict) and str(rows[0].get("id") or "").strip():
        return dict(rows[0])

    # Fallback lookup in case insert representation was omitted by the backend.
    resolved = _find_existing_workspace(client, user_id)
    if resolved is not None:
        return resolved

    raise RuntimeError("Unable to create your default workspace right now.")


def resolve_authorized_workspace(
    auth_session: dict[str, Any] | None,
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Verify user access for an explicit workspace_id or return their default workspace."""
    clean_ws_id = str(workspace_id or "").strip()
    if not clean_ws_id:
        return ensure_default_workspace(auth_session)

    client = auth.create_authenticated_client(auth_session)
    assert isinstance(auth_session, dict)
    user_id = _resolve_authenticated_user_id(client, auth_session)

    try:
        member_resp = (
            client.table("workspace_members")
            .select("workspace_id, role")
            .eq("workspace_id", clean_ws_id)
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        member_rows = member_resp.data if isinstance(member_resp.data, list) else []
        if not member_rows:
            raise PermissionError("You do not have access to the selected workspace.")

        ws_resp = (
            client.table("workspaces")
            .select("id, name, owner_user_id, created_at")
            .eq("id", clean_ws_id)
            .limit(1)
            .execute()
        )
        ws_rows = ws_resp.data if isinstance(ws_resp.data, list) else []
    except PermissionError:
        raise
    except Exception as exc:
        raise _build_ticket_exception(
            exc, "Unable to verify access to the selected workspace."
        ) from exc

    if not ws_rows or not isinstance(ws_rows[0], dict):
        raise PermissionError("You do not have access to the selected workspace.")

    return dict(ws_rows[0])


def create_ticket(
    auth_session: dict[str, Any] | None,
    title: str,
    description: str,
    *,
    workspace_id: str | None = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Create a support ticket in public.tickets under the authenticated user's identity."""
    clean_title = (title or "").strip()
    clean_description = (description or "").strip()
    if not clean_title:
        raise ValueError("Ticket title cannot be empty.")
    if not clean_description:
        raise ValueError("Ticket description cannot be empty.")

    workspace = resolve_authorized_workspace(auth_session, workspace_id=workspace_id)
    authorized_ws_id = str(workspace.get("id") or "").strip()
    if not authorized_ws_id:
        raise PermissionError("Workspace authorization failed.")

    client = auth.create_authenticated_client(auth_session)
    assert isinstance(auth_session, dict)
    user_id = _resolve_authenticated_user_id(client, auth_session)

    rows: list[Any] = []
    ticket_code = ""
    for attempt in range(2):
        ticket_code = generate_ticket_id()
        insert_payload: dict[str, Any] = {
            "ticket_id": ticket_code,
            "workspace_id": authorized_ws_id,
            "created_by": user_id,
            "title": clean_title,
            "description": clean_description,
            "status": "open",
        }
        clean_project_id = str(project_id or "").strip()
        if clean_project_id:
            insert_payload["project_id"] = clean_project_id

        try:
            response = client.table("tickets").insert(insert_payload).execute()
            rows = response.data if isinstance(response.data, list) else []
            break
        except Exception as exc:
            if _is_duplicate_key_error(exc) and attempt == 0:
                _logger.warning(
                    "Ticket ID '%s' collided (23505); retrying once with a new ID.",
                    ticket_code,
                )
                continue
            raise _build_ticket_exception(
                exc, "Unable to create support ticket right now."
            ) from exc

    if not rows or not isinstance(rows[0], dict):
        raise RuntimeError("Ticket database did not confirm the created ticket.")

    normalized = _normalize_ticket_row(rows[0])
    created_id = normalized["ticket_id"] or ticket_code
    normalized["ticket_id"] = created_id
    normalized["message"] = f"Support ticket {created_id} created successfully."
    return normalized


def list_tickets(
    auth_session: dict[str, Any] | None,
    *,
    workspace_id: str | None = None,
) -> list[dict[str, Any]]:
    """List tickets belonging to the user's verified workspace in chronological order."""
    workspace = resolve_authorized_workspace(auth_session, workspace_id=workspace_id)
    authorized_ws_id = str(workspace.get("id") or "").strip()

    client = auth.create_authenticated_client(auth_session)
    try:
        response = (
            client.table("tickets")
            .select(_TICKET_SELECT_COLUMNS)
            .eq("workspace_id", authorized_ws_id)
            .order("created_at", desc=False)
            .execute()
        )
    except Exception as exc:
        raise _build_ticket_exception(
            exc, "Unable to load support tickets right now."
        ) from exc

    rows = response.data if isinstance(response.data, list) else []
    return [_normalize_ticket_row(row) for row in rows if isinstance(row, dict)]


def update_ticket_status(
    auth_session: dict[str, Any] | None,
    ticket_id: str,
    status: str,
    *,
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Update a ticket's status within the caller's verified workspace."""
    clean_ticket_id = str(ticket_id or "").strip()
    if not clean_ticket_id:
        raise ValueError("Ticket ID cannot be empty.")

    clean_status = _normalize_status(status)
    workspace = resolve_authorized_workspace(auth_session, workspace_id=workspace_id)
    authorized_ws_id = str(workspace.get("id") or "").strip()

    client = auth.create_authenticated_client(auth_session)
    try:
        response = (
            client.table("tickets")
            .update({"status": clean_status})
            .eq("ticket_id", clean_ticket_id)
            .eq("workspace_id", authorized_ws_id)
            .execute()
        )
    except Exception as exc:
        raise _build_ticket_exception(
            exc, "Unable to update ticket status right now."
        ) from exc

    rows = response.data if isinstance(response.data, list) else []
    if not rows or not isinstance(rows[0], dict):
        raise ValueError(f"Ticket '{clean_ticket_id}' was not found.")

    normalized = _normalize_ticket_row(rows[0])
    status_display = clean_status.replace("_", " ").title()
    normalized["message"] = f"Support ticket {clean_ticket_id} updated to {status_display}."
    return normalized


def delete_ticket(
    auth_session: dict[str, Any] | None,
    ticket_id: str,
    *,
    workspace_id: str | None = None,
) -> dict[str, str]:
    """Delete a ticket by ticket_id within the caller's verified workspace."""
    clean_ticket_id = str(ticket_id or "").strip()
    if not clean_ticket_id:
        raise ValueError("Ticket ID cannot be empty.")

    workspace = resolve_authorized_workspace(auth_session, workspace_id=workspace_id)
    authorized_ws_id = str(workspace.get("id") or "").strip()

    client = auth.create_authenticated_client(auth_session)
    try:
        response = (
            client.table("tickets")
            .delete()
            .eq("ticket_id", clean_ticket_id)
            .eq("workspace_id", authorized_ws_id)
            .execute()
        )
    except Exception as exc:
        raise _build_ticket_exception(
            exc, "Unable to delete support ticket right now."
        ) from exc

    rows = response.data if isinstance(response.data, list) else []
    if not rows:
        raise ValueError(f"Ticket '{clean_ticket_id}' was not found.")

    return {
        "ticket_id": clean_ticket_id,
        "message": f"Support ticket {clean_ticket_id} deleted successfully.",
    }
