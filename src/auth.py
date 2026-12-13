"""Supabase email/password authentication and per-user session helpers."""

import re
import time
from typing import Any

from supabase import Client

from src import config, supabase_client
from src.logging_utils import get_logger

_logger = get_logger("opspilot.auth")


class SessionExpiredError(RuntimeError):
    """Raised when an authenticated Supabase session is confirmed expired or revoked."""

_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_SAFE_CODE_PATTERN = re.compile(r"^[a-z0-9_-]{1,64}$")
_MIN_PASSWORD_LENGTH = 6
_REFRESH_LEEWAY_SECONDS = 60


def _validate_email(email: str) -> str:
    """Validate and normalize an email address for authentication requests."""
    clean_email = (email or "").strip().lower()
    if not clean_email or not _EMAIL_PATTERN.match(clean_email):
        raise ValueError("Please enter a valid email address.")
    return clean_email


def _validate_signup_passwords(
    password: str,
    confirm_password: str | None = None,
) -> str:
    """Validate password strength and confirmation match during sign up."""
    if not password:
        raise ValueError("Password cannot be empty.")
    if len(password) < _MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"Password must be at least {_MIN_PASSWORD_LENGTH} characters long."
        )
    if confirm_password is not None and password != confirm_password:
        raise ValueError("Passwords do not match.")
    return password


def _format_auth_error(exc: Exception, fallback: str) -> str:
    """Map Supabase Auth exceptions to safe user messages without leaking secrets."""
    raw_code = str(getattr(exc, "code", "") or "").strip().lower()
    safe_code = raw_code if _SAFE_CODE_PATTERN.match(raw_code) else ""

    raw_status = getattr(exc, "status", None)
    safe_status = (
        raw_status
        if isinstance(raw_status, int)
        and not isinstance(raw_status, bool)
        and 0 <= raw_status <= 599
        else None
    )

    raw_message = str(getattr(exc, "message", None) or exc or "").strip().lower()
    error_name = type(exc).__name__.strip().lower()

    if "missing" in raw_message or "supabase_url" in raw_message or "supabase_key" in raw_message:
        return "Supabase authentication is not configured properly."
    if safe_code == "invalid_credentials" or "invalid login credentials" in raw_message or "invalid_credentials" in raw_message:
        return "Invalid email or password."
    if safe_code == "email_not_confirmed" or "email not confirmed" in raw_message or "email_not_confirmed" in raw_message:
        return "Please confirm your email address before signing in."
    if (
        safe_code == "email_address_invalid"
        or "unable to validate email address" in raw_message
        or "invalid email" in raw_message
        or (safe_code == "validation_failed" and "email" in raw_message)
    ):
        return "Please enter a valid email address."
    if (
        safe_code in {"user_already_exists", "email_exists"}
        or "already registered" in raw_message
        or "user already registered" in raw_message
        or "already exists" in raw_message
    ):
        return "An account with this email already exists. Please sign in instead."
    if (
        safe_code == "weak_password"
        or error_name == "authweakpassworderror"
        or (
            "password" in raw_message
            and any(word in raw_message for word in ("least", "weak", "short", "character"))
        )
    ):
        return f"Password does not meet security requirements (minimum {_MIN_PASSWORD_LENGTH} characters)."
    if (
        safe_code in {"signup_disabled", "email_provider_disabled", "provider_disabled"}
        or "signups not allowed" in raw_message
        or "email signups are disabled" in raw_message
    ):
        return "New account registration is currently disabled in Supabase Auth settings."
    if (
        safe_code == "email_address_not_authorized"
        or "confirmation email" in raw_message
        or "sending confirmation" in raw_message
    ):
        return (
            "Unable to send the confirmation email. Check Supabase Auth email/SMTP "
            "settings or try an authorized email address."
        )
    if (
        safe_code in {"over_email_send_rate_limit", "over_request_rate_limit"}
        or safe_status == 429
        or "rate limit" in raw_message
        or "too many requests" in raw_message
    ):
        return "Too many authentication requests or email limit reached. Please wait a moment and try again."
    if (
        safe_code in {"bad_jwt", "invalid_jwt", "no_authorization"}
        or safe_status in {401, 403}
        or "invalid api key" in raw_message
        or "no api key" in raw_message
        or "api key" in raw_message
    ):
        return (
            "Supabase rejected the request as unauthorized. Check SUPABASE_URL and your "
            "publishable SUPABASE_KEY."
        )
    if (
        safe_code in {"unexpected_failure", "request_timeout"}
        or error_name == "authretryableerror"
        or safe_status == 0
        or (safe_status is not None and safe_status >= 500)
        or any(term in raw_message for term in ("timeout", "timed out", "network", "connection", "connect"))
    ):
        return "The authentication service is temporarily unavailable. Please try again in a moment."

    details: list[str] = []
    if safe_code:
        details.append(f"code: {safe_code}")
    if safe_status is not None:
        details.append(f"status: {safe_status}")
    if details:
        return f"{fallback} ({', '.join(details)})"
    return fallback


def _extract_user_info(user_obj: Any) -> dict[str, str]:
    """Extract safe non-sensitive user identity fields from a Supabase User object."""
    if user_obj is None:
        return {}
    if isinstance(user_obj, dict):
        user_id = str(user_obj.get("id") or "").strip()
        email = str(user_obj.get("email") or "").strip()
    else:
        user_id = str(getattr(user_obj, "id", "") or "").strip()
        email = str(getattr(user_obj, "email", "") or "").strip()

    if not user_id:
        return {}
    return {"id": user_id, "email": email}


def _extract_session_data(response: Any) -> dict[str, Any] | None:
    """Normalize a Supabase AuthResponse into isolated session state data."""
    if response is None:
        return None

    session_obj = (
        response.get("session")
        if isinstance(response, dict)
        else getattr(response, "session", None)
    )
    user_obj = (
        response.get("user")
        if isinstance(response, dict)
        else getattr(response, "user", None)
    )

    if session_obj is None:
        return None

    if isinstance(session_obj, dict):
        access_token = str(session_obj.get("access_token") or "").strip()
        refresh_token = str(session_obj.get("refresh_token") or "").strip()
        expires_at = session_obj.get("expires_at")
        session_user = _extract_user_info(session_obj.get("user"))
    else:
        access_token = str(getattr(session_obj, "access_token", "") or "").strip()
        refresh_token = str(getattr(session_obj, "refresh_token", "") or "").strip()
        expires_at = getattr(session_obj, "expires_at", None)
        session_user = _extract_user_info(getattr(session_obj, "user", None))

    user_info = session_user or _extract_user_info(user_obj)
    if not access_token or not user_info:
        return None

    normalized_exp: int | None = None
    if expires_at is not None:
        try:
            normalized_exp = int(expires_at)
        except (TypeError, ValueError):
            normalized_exp = None

    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "expires_at": normalized_exp,
        "user": user_info,
    }


def sign_up_user(
    email: str,
    password: str,
    confirm_password: str | None = None,
) -> dict[str, Any]:
    """Create a new OpsPilot AI account through Supabase Auth."""
    clean_email = _validate_email(email)
    valid_password = _validate_signup_passwords(password, confirm_password)

    if not config.has_supabase_config():
        raise RuntimeError(
            "Supabase authentication is not configured. Add SUPABASE_URL and publishable SUPABASE_KEY."
        )

    client = supabase_client.create_supabase_client()
    try:
        response = client.auth.sign_up(
            {"email": clean_email, "password": valid_password}
        )
    except Exception as exc:
        _logger.warning("User sign-up failed (%s).", type(exc).__name__)
        raise RuntimeError(
            _format_auth_error(exc, "Unable to create account right now. Please try again.")
        ) from exc

    user_obj = (
        response.get("user")
        if isinstance(response, dict)
        else getattr(response, "user", None)
    )
    user_info = _extract_user_info(user_obj)
    session_data = _extract_session_data(response)

    if not user_info and session_data is None:
        raise RuntimeError("Unable to create account right now. Please try again.")

    if session_data is not None:
        return {
            "user": session_data["user"],
            "session": session_data,
            "needs_email_confirmation": False,
            "message": "Account created and signed in successfully.",
        }

    return {
        "user": user_info,
        "session": None,
        "needs_email_confirmation": True,
        "message": "Account created! Please check your email to confirm your address before signing in.",
    }


def login_user(email: str, password: str) -> dict[str, Any]:
    """Sign in an existing user via Supabase Auth and return isolated session data."""
    clean_email = _validate_email(email)
    if not password:
        raise ValueError("Password cannot be empty.")

    if not config.has_supabase_config():
        raise RuntimeError(
            "Supabase authentication is not configured. Add SUPABASE_URL and publishable SUPABASE_KEY."
        )

    client = supabase_client.create_supabase_client()
    try:
        response = client.auth.sign_in_with_password(
            {"email": clean_email, "password": password}
        )
    except Exception as exc:
        _logger.warning("User sign-in failed (%s).", type(exc).__name__)
        raise RuntimeError(
            _format_auth_error(exc, "Sign in failed. Please check your credentials and try again.")
        ) from exc

    session_data = _extract_session_data(response)
    if session_data is None:
        raise RuntimeError("Sign in failed. Please check your credentials and try again.")

    return session_data


def _verify_user_with_token(client: Client, access_token: str) -> dict[str, str] | None:
    """Verify an access token directly with Supabase Auth (never trust UI state alone)."""
    try:
        user_response = client.auth.get_user(access_token)
    except Exception:
        return None

    user_obj = (
        user_response.get("user")
        if isinstance(user_response, dict)
        else getattr(user_response, "user", None)
    )
    user_info = _extract_user_info(user_obj)
    return user_info or None


def restore_or_verify_session(
    auth_session: dict[str, Any] | None,
    *,
    now_ts: int | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Verify the current session with Supabase Auth and refresh near-expiry tokens."""
    if not isinstance(auth_session, dict):
        return None, None

    access_token = str(auth_session.get("access_token") or "").strip()
    refresh_token = str(auth_session.get("refresh_token") or "").strip()
    if not access_token:
        return None, None

    if not config.has_supabase_config():
        return None, "Supabase authentication is not configured."

    current_time = int(time.time()) if now_ts is None else int(now_ts)
    expires_at = auth_session.get("expires_at")
    needs_refresh = False
    if expires_at is not None:
        try:
            needs_refresh = int(expires_at) <= (current_time + _REFRESH_LEEWAY_SECONDS)
        except (TypeError, ValueError):
            needs_refresh = False

    client = supabase_client.create_supabase_client()
    active_session = dict(auth_session)
    refreshed_attempted = False

    if needs_refresh:
        if not refresh_token:
            return None, "Your session has expired. Please sign in again."
        refreshed_attempted = True
        try:
            refresh_resp = client.auth.refresh_session(refresh_token)
            refreshed = _extract_session_data(refresh_resp)
        except Exception:
            refreshed = None

        if refreshed is None:
            _logger.warning("Session refresh failed for expiring access token.")
            return None, "Your session has expired. Please sign in again."
        _logger.info("Refreshed expiring Supabase user session.")
        active_session = refreshed
        access_token = active_session["access_token"]
        refresh_token = active_session["refresh_token"]

    verified_user = _verify_user_with_token(client, access_token)
    if verified_user is None and refresh_token and not refreshed_attempted:
        try:
            refresh_resp = client.auth.refresh_session(refresh_token)
            refreshed = _extract_session_data(refresh_resp)
        except Exception:
            refreshed = None

        if refreshed is not None:
            _logger.info("Recovered session via fallback refresh.")
            active_session = refreshed
            verified_user = _verify_user_with_token(
                client, active_session["access_token"]
            )

    if verified_user is None:
        _logger.warning("Supabase session verification failed; rejecting session.")
        return None, "Your session is invalid or expired. Please sign in again."

    active_session["user"] = verified_user
    return active_session, None


def logout_user(auth_session: dict[str, Any] | None) -> None:
    """Revoke the active Supabase session cleanly when possible without raising on expiry."""
    if not isinstance(auth_session, dict) or not config.has_supabase_config():
        return

    access_token = str(auth_session.get("access_token") or "").strip()
    if not access_token:
        return

    refresh_token = str(auth_session.get("refresh_token") or "").strip()
    if not refresh_token:
        _logger.info("Cleared local session during logout without refresh token.")
        return

    client = supabase_client.create_supabase_client()
    try:
        client.auth.set_session(access_token, refresh_token)
        client.auth.sign_out({"scope": "local"})
    except Exception as exc:
        # Still clear local Streamlit state if token already expired or network failed.
        _logger.warning("Remote sign-out failed; clearing local session: %s", exc)
        return


def _extract_error_fields(exc: Exception) -> tuple[str, int | None, str]:
    """Extract normalized safe code, status, and lowercase message from an exception."""
    raw_code = str(getattr(exc, "code", "") or "").strip().lower()
    safe_code = raw_code if _SAFE_CODE_PATTERN.match(raw_code) else ""

    raw_status = getattr(exc, "status", None)
    if raw_status is None:
        raw_status = getattr(exc, "status_code", None)
    safe_status: int | None = None
    if not isinstance(raw_status, bool) and raw_status is not None:
        try:
            parsed = int(raw_status)
            if 0 <= parsed <= 599:
                safe_status = parsed
        except (TypeError, ValueError):
            safe_status = None

    raw_message = str(getattr(exc, "message", None) or exc or "").strip().lower()
    return safe_code, safe_status, raw_message


def is_api_key_error(exc: Exception) -> bool:
    """Return True when Supabase indicates an invalid, missing, or revoked API key."""
    safe_code, _, raw_message = _extract_error_fields(exc)
    if safe_code in {"invalid_api_key", "no_api_key", "missing_api_key"}:
        return True
    return any(
        term in raw_message
        for term in ("invalid api key", "no api key", "invalid apikey", "revoked api key")
    )


def is_confirmed_jwt_expiry(exc: Exception) -> bool:
    """Return True only when PostgREST/Storage/Auth confirms user JWT expiry or invalid JWT."""
    if is_api_key_error(exc):
        return False

    safe_code, safe_status, raw_message = _extract_error_fields(exc)
    if safe_code in {
        "invalid_credentials",
        "email_not_confirmed",
        "signup_disabled",
        "over_request_rate_limit",
        "over_email_send_rate_limit",
    }:
        return False

    if safe_code in {"pgrst301", "pgrst302", "bad_jwt", "invalid_jwt", "invalidjwt", "no_authorization"}:
        return True

    if any(
        term in raw_message
        for term in (
            "jwt expired",
            "invalid jwt",
            "token is expired",
            "expired jwt",
            "token has expired",
            "invalid compact jws",
            '"exp" claim timestamp check failed',
            "signature verification failed",
            "user from sub claim in jwt does not exist",
            "missing authorization header",
        )
    ):
        return True

    if safe_status == 401 and (
        raw_message == "unauthorized"
        or any(term in raw_message for term in ("jwt", "jws", "token", "expired", "session", "authorization", "bearer"))
    ):
        return True

    return False


def resolve_authenticated_user_id(
    client: Client,
    auth_session: dict[str, Any] | None,
) -> str:
    """Return the authenticated caller's user ID, verifying via Supabase Auth if omitted."""
    if not isinstance(auth_session, dict):
        raise PermissionError("Authentication required.")

    user_dict = auth_session.get("user")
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
        _logger.warning(
            "Failed to resolve authenticated user via get_user (%s).",
            type(exc).__name__,
        )
        if is_confirmed_jwt_expiry(exc):
            raise SessionExpiredError(
                "Your session has expired or is unauthorized. Please sign in again."
            ) from exc
        if is_api_key_error(exc):
            raise RuntimeError(
                "Supabase rejected the request as unauthorized. Check SUPABASE_URL and your publishable SUPABASE_KEY."
            ) from exc

        safe_code, safe_status, raw_message = _extract_error_fields(exc)
        error_name = type(exc).__name__.strip().lower()
        if (
            safe_code in {"over_email_send_rate_limit", "over_request_rate_limit"}
            or safe_status == 429
            or "rate limit" in raw_message
            or "too many requests" in raw_message
        ):
            raise RuntimeError(
                "Too many authentication requests right now. Please wait a moment and try again."
            ) from exc
        if (
            safe_code in {"unexpected_failure", "request_timeout"}
            or error_name == "authretryableerror"
            or safe_status == 0
            or (safe_status is not None and safe_status >= 500)
            or any(
                term in raw_message
                for term in ("timeout", "timed out", "connection", "connect", "network", "unavailable")
            )
        ):
            raise RuntimeError(
                "Unable to verify your session right now. Please try again shortly."
            ) from exc
        raise RuntimeError(
            _format_auth_error(exc, "Unable to verify your session right now. Please try again.")
        ) from exc

    user_obj = (
        user_response.get("user")
        if isinstance(user_response, dict)
        else getattr(user_response, "user", None)
    )
    resolved_id = _extract_user_info(user_obj).get("id", "")
    if not resolved_id:
        raise PermissionError("Authentication required.")
    return resolved_id


def create_authenticated_client(auth_session: dict[str, Any] | None) -> Client:
    """Return a fresh per-user Supabase client bound to the caller's access token for RLS."""
    if not isinstance(auth_session, dict):
        raise PermissionError("Authentication required.")

    access_token = str(auth_session.get("access_token") or "").strip()
    if not access_token or any(ord(ch) < 32 or ord(ch) == 127 for ch in access_token):
        raise PermissionError("Authentication required.")

    client = supabase_client.create_supabase_client()
    options = getattr(client, "options", None)
    headers = getattr(options, "headers", None)
    if headers is not None and hasattr(headers, "__setitem__"):
        # Storage and PostgREST initialize HTTP headers from client.options.headers;
        # postgrest.auth() alone does not update client.options.headers used by Storage.
        headers["Authorization"] = f"Bearer {access_token}"

    # Clear cached lazy sub-clients on real Supabase Clients so they bind the updated headers.
    client_cls = type(client)
    for prop_name, attr_name in (
        ("postgrest", "_postgrest"),
        ("storage", "_storage"),
        ("functions", "_functions"),
    ):
        if isinstance(getattr(client_cls, prop_name, None), property):
            setattr(client, attr_name, None)

    client.postgrest.auth(access_token)
    return client
