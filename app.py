"""Streamlit web UI for OpsPilot AI."""

from datetime import datetime, timezone
from typing import Any

import streamlit as st

from src import (
    auth,
    config,
    documents,
    graph,
    ingestion,
    logging_utils,
    tickets,
    ui_helpers,
    vector_store,
)

_logger = logging_utils.get_logger("opspilot.app")

_PLACEHOLDER_API_KEY = "your_groq_api_key_here"

SUGGESTED_QUESTIONS: list[tuple[str, str, str]] = [
    ("How do I reset my password?", ":material/lock:", "suggestion_btn_0"),
    ("How can I troubleshoot network issues?", ":material/wifi:", "suggestion_btn_1"),
    ("How do I request IT support?", ":material/support_agent:", "suggestion_btn_2"),
]

SIDEBAR_BRAND_HTML = """
<div class="opspilot-brand">
  <svg width="38" height="38" viewBox="0 0 64 64" fill="none" aria-hidden="true">
    <defs>
      <linearGradient id="sidebarBotBg" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stop-color="#6366F1"/>
        <stop offset="100%" stop-color="#8B5CF6"/>
      </linearGradient>
    </defs>
    <rect width="64" height="64" rx="16" fill="url(#sidebarBotBg)"/>
    <rect x="15" y="19" width="34" height="26" rx="10" fill="#0B1020"/>
    <circle cx="26" cy="31" r="4" fill="#38BDF8"/>
    <circle cx="38" cy="31" r="4" fill="#38BDF8"/>
    <path d="M26 39C28.5 41.5 35.5 41.5 38 39" stroke="#A5B4FC" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="32" y1="12" x2="32" y2="19" stroke="#E0E7FF" stroke-width="3" stroke-linecap="round"/>
    <circle cx="32" cy="11" r="3" fill="#38BDF8"/>
  </svg>
  <div>
    <div class="opspilot-brand-title">OpsPilot AI</div>
    <div class="opspilot-brand-subtitle">IT Support Assistant</div>
  </div>
</div>
""".strip()

HERO_BOT_HTML = """
<div style="display:flex;justify-content:flex-start;align-items:center;padding:0;margin:0;">
  <svg width="76" height="76" viewBox="0 0 120 120" fill="none" aria-hidden="true">
    <defs>
      <linearGradient id="heroBodyGrad" x1="20" y1="20" x2="100" y2="108" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stop-color="#E0E7FF"/>
        <stop offset="100%" stop-color="#A5B4FC"/>
      </linearGradient>
    </defs>
    <circle cx="60" cy="60" r="52" fill="rgba(99,102,241,0.18)" stroke="rgba(165,180,252,0.35)" stroke-width="1.5"/>
    <line x1="60" y1="17" x2="60" y2="29" stroke="#C7D2FE" stroke-width="4" stroke-linecap="round"/>
    <circle cx="60" cy="15" r="5" fill="#38BDF8"/>
    <rect x="27" y="29" width="66" height="48" rx="18" fill="url(#heroBodyGrad)"/>
    <rect x="36" y="38" width="48" height="28" rx="10" fill="#0B1020"/>
    <circle cx="49" cy="51" r="5" fill="#38BDF8"/>
    <circle cx="71" cy="51" r="5" fill="#38BDF8"/>
    <path d="M51 60C55 64 65 64 69 60" stroke="#818CF8" stroke-width="3" stroke-linecap="round"/>
    <rect x="34" y="82" width="52" height="20" rx="8" fill="#1E293B" stroke="#6366F1" stroke-width="1.5"/>
    <circle cx="60" cy="92" r="3" fill="#38BDF8"/>
  </svg>
</div>
""".strip()

WELCOME_HTML = """
<div class="opspilot-welcome-box">
  <svg width="68" height="68" viewBox="0 0 96 96" fill="none" aria-hidden="true">
    <defs>
      <linearGradient id="welcomeHalo" x1="16" y1="16" x2="80" y2="80" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stop-color="#6366F1" stop-opacity="0.28"/>
        <stop offset="100%" stop-color="#8B5CF6" stop-opacity="0.18"/>
      </linearGradient>
    </defs>
    <circle cx="48" cy="48" r="42" fill="url(#welcomeHalo)" stroke="rgba(129,140,248,0.45)" stroke-width="1.5"/>
    <line x1="48" y1="15" x2="48" y2="24" stroke="#C7D2FE" stroke-width="3" stroke-linecap="round"/>
    <circle cx="48" cy="13" r="4" fill="#38BDF8"/>
    <rect x="23" y="24" width="50" height="36" rx="14" fill="#E0E7FF"/>
    <rect x="30" y="31" width="36" height="22" rx="8" fill="#0B1020"/>
    <circle cx="40" cy="41" r="3.6" fill="#38BDF8"/>
    <circle cx="56" cy="41" r="3.6" fill="#38BDF8"/>
    <path d="M41 48C44 51 52 51 55 48" stroke="#A5B4FC" stroke-width="2.4" stroke-linecap="round"/>
    <circle cx="18" cy="42" r="4" fill="#818CF8"/>
    <circle cx="78" cy="42" r="4" fill="#818CF8"/>
    <rect x="33" y="64" width="30" height="12" rx="6" fill="#6366F1"/>
    <circle cx="77" cy="21" r="2.5" fill="#A5B4FC"/>
    <circle cx="19" cy="24" r="2" fill="#38BDF8"/>
  </svg>
  <div class="opspilot-welcome-title">Welcome to OpsPilot AI!</div>
  <p class="opspilot-welcome-sub">I'm your IT support assistant. Pick a suggested question below or ask your own.</p>
</div>
""".strip()


def toggle_theme() -> None:
    """Toggle between Dark Mode and Light Mode without resetting session state."""
    st.session_state["dark_mode"] = not bool(st.session_state.get("dark_mode", True))


def set_pending_delete_ticket(ticket_id: str | None) -> None:
    """Store or clear the ticket ID currently awaiting delete confirmation."""
    st.session_state["pending_delete_ticket_id"] = ticket_id


def _reset_workspace_data() -> None:
    """Clear non-widget user workspace data in session state."""
    st.session_state["messages"] = []
    st.session_state["indexed_files"] = {}
    st.session_state["pending_delete_ticket_id"] = None
    st.session_state["ticket_feedback"] = None
    st.session_state["active_workspace_id"] = None
    st.session_state["hydrated_workspaces"] = set()
    st.session_state["workspace_documents_cache"] = {}
    st.session_state["doc_feedback"] = None


def clear_user_workspace_state() -> None:
    """Reset user-scoped workspace state when signing out or switching users."""
    _reset_workspace_data()
    st.session_state["active_page"] = "AI Assistant"
    for field_key in (
        "doc_uploader",
        "ticket_search",
        "ticket_status_filter",
        "chat_prompt",
        "login_password",
        "signup_password",
        "signup_confirm",
        "new_ticket_title",
        "new_ticket_description",
    ):
        st.session_state.pop(field_key, None)


def clear_auth_session_state() -> None:
    """Clear stored authentication tokens and user workspace state."""
    st.session_state["auth_session"] = None
    clear_user_workspace_state()


def _handle_session_expired(message: str | None = None) -> None:
    """Clear stale auth state and defer widget cleanup until pre-render rerun."""
    _logger.warning("Confirmed mid-session JWT expiry; clearing active session.")
    st.session_state["auth_session"] = None
    _reset_workspace_data()
    # Defer widget key resets until top-of-script rerun to avoid mutating instantiated widgets.
    st.session_state["_clear_workspace_on_rerun"] = True
    st.session_state["auth_notice"] = (
        "warning",
        (message or "").strip()
        or "Your session has expired or is unauthorized. Please sign in again.",
    )
    st.rerun()


def handle_logout() -> None:
    """Sign out of Supabase Auth and clear user state before widgets rerun."""
    auth.logout_user(st.session_state.get("auth_session"))
    clear_auth_session_state()
    st.session_state["auth_notice"] = (
        "info",
        "You have been logged out safely.",
    )


def render_auth_page(session_notice: str | None = None) -> None:
    """Render Login and Sign Up forms aligned with OpsPilot AI theming."""
    with st.container(border=True, key="auth_hero"):
        with st.container(
            horizontal=True,
            horizontal_alignment="left",
            vertical_alignment="center",
            gap="small",
        ):
            st.html(HERO_BOT_HTML, width="content")
            with st.container(horizontal_alignment="left", gap="xsmall"):
                st.title("OpsPilot AI", anchor=False, text_alignment="left")
                st.markdown("**IT Support Workspace Sign In**", text_alignment="left")
                st.caption(
                    "Sign in or create an account to access the AI Assistant and Support Tickets.",
                    text_alignment="left",
                )

    _, form_col, _ = st.columns([1, 2.2, 1])
    with form_col:
        notice = st.session_state.get("auth_notice")
        if isinstance(notice, tuple) and len(notice) == 2:
            notice_level, notice_text = notice
            st.session_state["auth_notice"] = None
            if notice_level == "info":
                st.info(notice_text, icon=":material/info:")
            elif notice_level == "success":
                st.success(notice_text, icon=":material/check_circle:")
            elif notice_level == "warning":
                st.warning(notice_text, icon=":material/warning:")
        elif session_notice:
            st.warning(session_notice, icon=":material/lock:")

        supabase_ready = config.has_supabase_config()
        if not supabase_ready:
            st.warning(
                "Configure `SUPABASE_URL` and your publishable `SUPABASE_KEY` in `.streamlit/secrets.toml` or `.env` to enable login and sign up.",
                title="Supabase configuration missing",
            )

        login_tab, signup_tab = st.tabs(["Sign In", "Create Account"])

        with login_tab:
            with st.form("login_form"):
                login_email = st.text_input(
                    "Email",
                    placeholder="you@company.com",
                    key="login_email",
                )
                login_password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password",
                    key="login_password",
                )
                login_submitted = st.form_submit_button(
                    "Sign In",
                    type="primary",
                    icon=":material/login:",
                    width="stretch",
                    disabled=not supabase_ready,
                )

            if login_submitted:
                try:
                    new_session = auth.login_user(login_email, login_password)
                    workspace = tickets.ensure_default_workspace(new_session)
                    clear_user_workspace_state()
                    st.session_state["auth_session"] = new_session
                    st.session_state["active_workspace_id"] = workspace.get("id")
                    st.session_state["auth_notice"] = None
                    st.rerun()
                except (ValueError, PermissionError, RuntimeError) as exc:
                    st.error(str(exc), title="Sign in failed")

        with signup_tab:
            with st.form("signup_form"):
                signup_email = st.text_input(
                    "Email",
                    placeholder="you@company.com",
                    key="signup_email",
                )
                signup_password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Minimum 6 characters",
                    key="signup_password",
                )
                signup_confirm = st.text_input(
                    "Confirm Password",
                    type="password",
                    placeholder="Re-enter your password",
                    key="signup_confirm",
                )
                signup_submitted = st.form_submit_button(
                    "Create Account",
                    type="primary",
                    icon=":material/person_add:",
                    width="stretch",
                    disabled=not supabase_ready,
                )

            if signup_submitted:
                try:
                    signup_result = auth.sign_up_user(
                        signup_email,
                        signup_password,
                        signup_confirm,
                    )
                    if signup_result.get("session") is not None:
                        new_session = signup_result["session"]
                        workspace = tickets.ensure_default_workspace(new_session)
                        clear_user_workspace_state()
                        st.session_state["auth_session"] = new_session
                        st.session_state["active_workspace_id"] = workspace.get("id")
                        st.session_state["auth_notice"] = None
                        st.rerun()
                    else:
                        st.success(
                            signup_result["message"],
                            icon=":material/mark_email_read:",
                        )
                except (ValueError, PermissionError, RuntimeError) as exc:
                    st.error(str(exc), title="Sign up failed")


def has_groq_api_key() -> bool:
    """Return True if a non-placeholder GROQ_API_KEY is available."""
    key = config.get_config_value("GROQ_API_KEY", config.GROQ_API_KEY).strip()
    return bool(key) and key != _PLACEHOLDER_API_KEY


@st.cache_resource(show_spinner="Loading embedding model and vector store...")
def load_vector_store():
    """Initialize and cache the persistent Chroma vector store."""
    config.ensure_directories()
    return vector_store.get_vector_store()


def render_sources(sources: list[dict[str, Any]], card_prefix: str = "sources") -> None:
    """Display source citation cards under an assistant response."""
    if not sources:
        return
    st.caption("Sources")
    with st.grid("auto", min_column_width=220, gap="small"):
        for index, src in enumerate(sources):
            if not isinstance(src, dict):
                continue
            source_name = str(src.get("source") or "Unknown")
            page = src.get("page")
            file_type = str(src.get("file_type") or "").strip().upper()
            location_label = (
                f"Page {page}"
                if page is not None
                else (f"{file_type} document" if file_type else "Full document")
            )
            with st.container(border=True, key=f"citation_card_{card_prefix}_{index}"):
                st.markdown(f":material/description: **{source_name}**")
                st.markdown(f"`{location_label}`")


def has_created_ticket(ticket_details: dict[str, Any] | None) -> bool:
    """Return True only when an MCP support ticket was actually created."""
    if not isinstance(ticket_details, dict):
        return False
    ticket_id = str(ticket_details.get("ticket_id") or "").strip()
    status = str(ticket_details.get("status") or "").strip().lower()
    return bool(ticket_id) and status != "error"


def render_ticket_card(
    answer_text: str,
    ticket_details: dict[str, Any],
    card_prefix: str = "ticket",
) -> None:
    """Render a clear confirmation card for a created MCP support ticket."""
    ticket_id = str(ticket_details.get("ticket_id") or "").strip()
    title = str(ticket_details.get("title") or "").strip()
    status = str(ticket_details.get("status") or "open").strip().upper()
    confirmation = str(ticket_details.get("message") or answer_text).strip()

    with st.container(border=True, key=f"created_ticket_card_{card_prefix}"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f":material/confirmation_number: **Ticket `{ticket_id}`**")
            st.badge(status, icon=":material/check_circle:", color="green")
        if title:
            st.markdown(f"**Title:** {title}")
        st.markdown(confirmation)


def render_assistant_message_body(
    answer_text: str,
    sources: list[dict[str, Any]] | None = None,
    ticket_details: dict[str, Any] | None = None,
    card_prefix: str = "msg",
) -> None:
    """Render an assistant reply, ticket confirmation card if created, and sources."""
    if has_created_ticket(ticket_details):
        render_ticket_card(answer_text, ticket_details or {}, card_prefix=card_prefix)
    else:
        st.markdown(answer_text)

    if sources:
        render_sources(sources, card_prefix=card_prefix)


def _validate_upload_byte_length(clean_name: str, byte_count: int) -> None:
    """Reject empty or oversized upload payloads before reading or writing."""
    if byte_count <= 0:
        raise ValueError(f"File '{clean_name}' is empty.")
    if byte_count > config.MAX_UPLOAD_FILE_BYTES:
        raise ValueError(
            f"File '{clean_name}' exceeds the maximum allowed size of "
            f"{config.MAX_UPLOAD_FILE_MB} MB."
        )


def _resolve_active_workspace_id(verified_session: dict[str, Any] | None) -> str:
    """Verify and store the caller's authorized active workspace ID."""
    workspace = tickets.resolve_authorized_workspace(
        verified_session,
        workspace_id=st.session_state.get("active_workspace_id"),
    )
    authorized_ws_id = str(workspace.get("id") or "").strip()
    if not authorized_ws_id:
        raise PermissionError("Workspace authorization failed.")
    st.session_state["active_workspace_id"] = authorized_ws_id
    return authorized_ws_id


def _sanitize_document_ui_error(exc: Exception, fallback: str) -> str:
    """Return a safe user-facing document error without paths, tokens, or internals."""
    if not isinstance(
        exc,
        (
            documents.DocumentNotFoundError,
            PermissionError,
            ValueError,
            RuntimeError,
        ),
    ):
        return fallback

    message = str(getattr(exc, "message", None) or exc or "").strip()
    lower = message.lower()
    blocked_markers = (
        "storage_path",
        f"{documents.DOCUMENT_STORAGE_BUCKET}/",
        "bearer ",
        "service_role",
        "traceback",
        "\\",
        "://",
    )
    if not message or any(marker in lower for marker in blocked_markers):
        return fallback
    return message


def _ensure_workspace_hydrated(
    verified_session: dict[str, Any] | None,
    workspace_id: str,
    *,
    store: Any,
) -> dict[str, Any] | None:
    """Hydrate missing active-workspace documents into ChromaDB before retrieval."""
    hydrated_workspaces = st.session_state.setdefault("hydrated_workspaces", set())
    if workspace_id in hydrated_workspaces:
        return None

    report = documents.hydrate_workspace_documents(
        verified_session,
        workspace_id,
        vector_store=store,
    )
    if not report.get("failed_documents") and not report.get("missing_storage_ids"):
        hydrated_workspaces.add(workspace_id)
    return report


def process_uploaded_files(
    uploaded_files: list[Any],
    verified_session: dict[str, Any] | None,
) -> tuple[int, int, list[str]]:
    """Validate, persist to Storage, parse in-memory, and index workspace uploads."""
    authorized_ws_id = _resolve_active_workspace_id(verified_session)

    if not uploaded_files:
        return 0, 0, []

    if len(uploaded_files) > config.MAX_UPLOAD_FILES:
        _logger.warning(
            "Rejected upload batch in workspace '%s': %d files exceeds limit %d.",
            authorized_ws_id,
            len(uploaded_files),
            config.MAX_UPLOAD_FILES,
        )
        return (
            0,
            0,
            [
                f"Too many files selected ({len(uploaded_files)}). "
                f"Upload at most {config.MAX_UPLOAD_FILES} file(s) at a time."
            ],
        )

    indexed_files: dict[str, dict[str, Any]] = st.session_state["indexed_files"]
    seen_batch_names: set[str] = set()
    all_errors: list[str] = []
    skipped_count = 0
    total_added_chunks = 0
    store: Any = None

    for uploaded_file in uploaded_files:
        raw_name = getattr(uploaded_file, "name", "")
        try:
            clean_name = ingestion.validate_upload_filename(raw_name)
        except ValueError as exc:
            _logger.warning("Rejected invalid upload filename: %s", exc)
            all_errors.append(str(exc))
            continue

        if clean_name in seen_batch_names:
            all_errors.append(
                f"Duplicate filename '{clean_name}' in the same upload batch was skipped."
            )
            continue
        seen_batch_names.add(clean_name)

        reported_size = getattr(uploaded_file, "size", None)
        if isinstance(reported_size, int) and not isinstance(reported_size, bool):
            try:
                _validate_upload_byte_length(clean_name, reported_size)
            except ValueError as exc:
                _logger.warning("Rejected upload before reading bytes: %s", exc)
                all_errors.append(str(exc))
                continue

        raw_bytes = uploaded_file.getvalue()
        if not isinstance(raw_bytes, (bytes, bytearray)):
            all_errors.append(f"File '{clean_name}' could not be read.")
            continue
        file_bytes = bytes(raw_bytes)

        try:
            _validate_upload_byte_length(clean_name, len(file_bytes))
            chunks = ingestion.ingest_bytes(
                file_bytes,
                clean_name,
                max_bytes=config.MAX_UPLOAD_FILE_BYTES,
            )
        except ValueError as exc:
            _logger.warning("Rejected invalid document '%s': %s", clean_name, exc)
            all_errors.append(str(exc))
            continue

        if not chunks:
            all_errors.append(f"No readable text found in '{clean_name}'.")
            continue

        try:
            doc_record = documents.upload_workspace_document(
                verified_session,
                authorized_ws_id,
                clean_name,
                file_bytes,
                chunk_count=len(chunks),
                max_bytes=config.MAX_UPLOAD_FILE_BYTES,
            )
        except documents.DuplicateDocumentError:
            skipped_count += 1
            continue
        except (auth.SessionExpiredError, PermissionError):
            raise
        except Exception as exc:
            _logger.error("Persistent upload failed for '%s': %s", clean_name, exc)
            all_errors.append(
                _sanitize_document_ui_error(
                    exc,
                    f"Unable to upload '{clean_name}' right now. Please try again.",
                )
            )
            continue

        doc_id = str(doc_record.get("id") or "").strip()
        doc_sha256 = str(doc_record.get("sha256_hash") or "").strip()
        try:
            if store is None:
                store = load_vector_store()
            vector_store.add_documents(
                chunks,
                vector_store=store,
                workspace_id=authorized_ws_id,
                document_id=doc_id,
                sha256_hash=doc_sha256,
            )
        except Exception as exc:
            _logger.error(
                "Chroma indexing failed after Storage upload for document %s: %s",
                doc_id or clean_name,
                exc,
            )
            if doc_id:
                try:
                    documents.delete_workspace_document_and_chunks(
                        verified_session,
                        authorized_ws_id,
                        doc_id,
                        vector_store=store,
                    )
                except auth.SessionExpiredError:
                    raise
                except Exception as rollback_exc:
                    _logger.warning(
                        "Rollback cleanup failed for document %s: %s",
                        doc_id,
                        rollback_exc,
                    )
            all_errors.append(
                _sanitize_document_ui_error(
                    exc,
                    f"Unable to index '{clean_name}' right now. Please try again.",
                )
            )
            continue

        total_added_chunks += len(chunks)
        tracking_key = doc_id or f"{authorized_ws_id}:{clean_name}"
        indexed_files[tracking_key] = {
            "id": doc_id,
            "workspace_id": authorized_ws_id,
            "name": clean_name,
            "chunks": len(chunks),
            "sha256_hash": doc_sha256,
        }
        st.session_state.setdefault("workspace_documents_cache", {}).pop(authorized_ws_id, None)

    return total_added_chunks, skipped_count, all_errors


def render_assistant_page(verified_session: dict[str, Any]) -> None:
    """Render the SaaS AI Assistant workspace, welcome cards, chat history, and export."""
    # Top utility row with Online indicator and Export Chat slot
    top_left, top_right = st.columns([4, 2], vertical_alignment="center")
    with top_left:
        st.caption("AI Support Copilot")
    with top_right:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
            st.html(
                '<span class="opspilot-online-pill">'
                '<span class="opspilot-status-dot"></span>Online</span>'
            )
            export_slot = st.empty()

    # Branded hero banner
    with st.container(border=True, key="hero_banner"):
        with st.container(
            horizontal=True,
            horizontal_alignment="left",
            vertical_alignment="center",
            gap="small",
        ):
            st.html(HERO_BOT_HTML, width="content")
            with st.container(horizontal_alignment="left", gap="xsmall"):
                st.title("OpsPilot AI", anchor=False, text_alignment="left")
                st.markdown("**Your Intelligent IT Support Assistant**", text_alignment="left")
                st.caption(
                    "Ask questions, get grounded answers with source citations, "
                    "and create IT support tickets with AI.",
                    text_alignment="left",
                )
                with st.container(
                    horizontal=True,
                    horizontal_alignment="left",
                    gap="xsmall",
                ):
                    st.badge("Knowledge Base RAG", icon=":material/menu_book:", color="blue")
                    st.badge("MCP Ticket Tool", icon=":material/confirmation_number:", color="violet")

    # Welcome section and clickable suggested questions shown only while chat is empty
    welcome_slot = st.empty()
    selected_suggestion: str | None = None
    if not st.session_state["messages"]:
        with welcome_slot.container():
            st.html(WELCOME_HTML)
            suggestion_cols = st.columns(3)
            for col, (question_text, icon_name, btn_key) in zip(
                suggestion_cols, SUGGESTED_QUESTIONS
            ):
                if col.button(
                    question_text,
                    icon=icon_name,
                    width="stretch",
                    key=btn_key,
                ):
                    selected_suggestion = question_text

    # Existing conversation messages
    for msg_idx, message in enumerate(st.session_state["messages"]):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.caption("You")
                st.markdown(message["content"])
            else:
                st.caption("OpsPilot AI")
                render_assistant_message_body(
                    answer_text=message["content"],
                    sources=message.get("sources", []),
                    ticket_details=message.get("ticket_details"),
                    card_prefix=f"hist_{msg_idx}",
                )

    typed_prompt = st.chat_input(
        placeholder="Ask a question about IT support...",
        submit_mode="disable",
        key="chat_prompt",
    )
    st.caption("Supports PDF, TXT files · Get accurate answers with source citations")

    # Route both typed chat prompts and clicked suggestion cards through one shared workflow
    active_prompt = typed_prompt or selected_suggestion
    if active_prompt:
        clean_prompt = active_prompt.strip()
        if clean_prompt:
            welcome_slot.empty()
            st.session_state["messages"].append({"role": "user", "content": clean_prompt})
            with st.chat_message("user"):
                st.caption("You")
                st.markdown(clean_prompt)

            with st.chat_message("assistant"):
                try:
                    authorized_ws_id = _resolve_active_workspace_id(verified_session)

                    def _create_authenticated_ticket(
                        title: str, description: str
                    ) -> dict[str, Any]:
                        return tickets.create_ticket(
                            verified_session,
                            title=title,
                            description=description,
                            workspace_id=authorized_ws_id,
                        )

                    with st.spinner("Processing your request..."):
                        store = load_vector_store()
                        hydration_report = _ensure_workspace_hydrated(
                            verified_session,
                            authorized_ws_id,
                            store=store,
                        )
                        result = graph.run_assistant(
                            question=clean_prompt,
                            vector_store=store,
                            workspace_id=authorized_ws_id,
                            require_workspace=True,
                            ticket_creator=_create_authenticated_ticket,
                        )
                    ticket_details = result.get("ticket_details") or {}
                    if isinstance(ticket_details, dict) and ticket_details.get("session_expired"):
                        _handle_session_expired(ticket_details.get("error"))

                    if isinstance(hydration_report, dict) and (
                        hydration_report.get("failed_documents")
                        or hydration_report.get("missing_storage_ids")
                    ):
                        st.warning(
                            "Some stored workspace documents could not be synchronized. Answers may use only available documents.",
                            title="Document synchronization issue",
                            icon=":material/warning:",
                        )

                    answer_text = result["answer"]
                    sources = result.get("sources", [])

                    st.caption("OpsPilot AI")
                    render_assistant_message_body(
                        answer_text=answer_text,
                        sources=sources,
                        ticket_details=ticket_details,
                        card_prefix="live",
                    )
                    st.session_state["messages"].append(
                        {
                            "role": "assistant",
                            "content": answer_text,
                            "sources": sources,
                            "ticket_details": ticket_details,
                        }
                    )
                except auth.SessionExpiredError as exc:
                    _handle_session_expired(str(exc))
                except PermissionError as exc:
                    st.error(str(exc), title="Workspace access denied")
                except ValueError as exc:
                    st.error(str(exc), title="Configuration or input error")
                except Exception as exc:
                    _logger.error("Assistant request failed: %s", exc)
                    st.error(str(exc), title="Unable to generate answer")

    current_messages = st.session_state["messages"]
    export_slot.download_button(
        "Export Chat",
        data=ui_helpers.format_chat_export(current_messages),
        file_name="opspilot_chat_export.txt",
        mime="text/plain",
        icon=":material/download:",
        disabled=not bool(current_messages),
        help=(
            "Download the conversation and source citations as a TXT file."
            if current_messages
            else "Start a conversation first to export chat history."
        ),
        width="content",
        key="export_chat_btn",
    )


def format_ticket_date(raw_timestamp: Any) -> str:
    """Format an ISO timestamp string into a clean UTC date and time string."""
    text = str(raw_timestamp or "").strip()
    if not text:
        return "N/A"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return text
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc)
    return parsed.strftime("%Y-%m-%d %H:%M UTC")


def render_tickets_page(verified_session: dict[str, Any]) -> None:
    """Render the Support Ticket Dashboard backed by authenticated Supabase RLS."""
    with st.container(
        border=True,
        key="tickets_hero",
        horizontal_alignment="left",
        gap="xsmall",
    ):
        st.title(
            "Support Tickets",
            icon=":material/confirmation_number:",
            anchor=False,
            text_alignment="left",
        )
        st.caption(
            "View, search, filter, and manage IT support tickets in your workspace.",
            text_alignment="left",
        )

    feedback = st.session_state.get("ticket_feedback")
    if isinstance(feedback, tuple) and len(feedback) == 2:
        feedback_level, feedback_message = feedback
        st.session_state["ticket_feedback"] = None
        if feedback_level == "success":
            st.success(feedback_message, icon=":material/check_circle:")
        elif feedback_level == "error":
            st.error(feedback_message, title="Ticket action failed")

    try:
        active_workspace_id = _resolve_active_workspace_id(verified_session)
        raw_tickets = tickets.list_tickets(
            verified_session,
            workspace_id=active_workspace_id,
        )
    except auth.SessionExpiredError as exc:
        _handle_session_expired(str(exc))
        return
    except Exception as exc:
        _logger.error("Failed to load support tickets: %s", exc)
        st.error(f"Could not load tickets: {exc}", title="Failed to load support tickets")
        return

    with st.expander("Create Support Ticket", icon=":material/add_circle:"):
        with st.form("create_ticket_form", clear_on_submit=True):
            new_title = st.text_input(
                "Ticket Title",
                placeholder="Short summary of the IT issue",
                key="new_ticket_title",
            )
            new_description = st.text_area(
                "Description",
                placeholder="Describe the problem and any troubleshooting steps tried...",
                key="new_ticket_description",
            )
            create_submitted = st.form_submit_button(
                "Create Ticket",
                type="primary",
                icon=":material/add:",
            )

        if create_submitted:
            try:
                created = tickets.create_ticket(
                    verified_session,
                    title=new_title,
                    description=new_description,
                    workspace_id=active_workspace_id,
                )
                st.session_state["ticket_feedback"] = (
                    "success",
                    created.get("message")
                    or f"Support ticket {created.get('ticket_id', '')} created successfully.",
                )
                st.rerun()
            except auth.SessionExpiredError as exc:
                _handle_session_expired(str(exc))
            except Exception as exc:
                _logger.error("Ticket form creation failed: %s", exc)
                st.error(f"Could not create ticket: {exc}", title="Failed to create ticket")

    ticket_rows = [row for row in raw_tickets if isinstance(row, dict)]

    stats = ui_helpers.compute_ticket_stats(ticket_rows)
    col_total, col_open, col_latest = st.columns(3)
    col_total.metric("Total Tickets", str(stats["total_tickets"]), border=True, height="stretch")
    col_open.metric("Open Tickets", str(stats["open_tickets"]), border=True, height="stretch")
    col_latest.metric("Latest Ticket ID", stats["latest_ticket_id"], border=True, height="stretch")

    status_options = ["All", "Open", "In Progress", "Closed"]
    for ticket_row in ticket_rows:
        raw_status = str(ticket_row.get("status") or "").strip()
        if raw_status and raw_status.lower().replace(" ", "_") not in {
            opt.lower().replace(" ", "_") for opt in status_options
        }:
            status_options.append(raw_status.replace("_", " ").title())

    search_col, status_col, refresh_col = st.columns([3, 1.5, 1], vertical_alignment="bottom")
    search_query = search_col.text_input(
        "Search tickets",
        placeholder="Search by ticket ID or title...",
        key="ticket_search",
    )
    status_filter = status_col.selectbox(
        "Status filter",
        status_options,
        key="ticket_status_filter",
    )
    if refresh_col.button(
        "Refresh",
        icon=":material/refresh:",
        width="stretch",
        key="refresh_tickets_btn",
    ):
        st.session_state["pending_delete_ticket_id"] = None
        st.toast("Tickets reloaded.", icon=":material/refresh:")

    if not ticket_rows:
        with st.container(border=True, key="ticket_empty_card"):
            st.info(
                "No support tickets found yet. Ask OpsPilot AI to create a support ticket in the AI Assistant tab.",
                icon=":material/confirmation_number:",
            )
        return

    filtered_tickets = ui_helpers.filter_tickets(
        ticket_rows,
        search_query=search_query,
        status_filter=status_filter,
    )
    if not filtered_tickets:
        with st.container(border=True, key="ticket_empty_card"):
            st.info(
                "No support tickets match your current search or status filter.",
                icon=":material/search:",
            )
        return

    st.caption(f"Showing {len(filtered_tickets)} of {len(ticket_rows)} ticket(s)")
    pending_delete_id = st.session_state.get("pending_delete_ticket_id")
    seen_card_keys: set[str] = set()

    for ticket_idx, ticket_row in enumerate(reversed(filtered_tickets)):
        raw_ticket_id = str(ticket_row.get("ticket_id") or "").strip()
        ticket_id = raw_ticket_id or "Unknown ID"
        title = str(ticket_row.get("title") or "Untitled support ticket").strip()
        description = str(ticket_row.get("description") or "").strip()
        raw_status = str(ticket_row.get("status") or "open").strip().lower()
        status_label = raw_status.replace("_", " ").upper()
        badge_color = (
            "green"
            if raw_status == "open"
            else ("gray" if raw_status == "closed" else "blue")
        )
        created_display = format_ticket_date(ticket_row.get("created_at"))

        base_card_key = raw_ticket_id if raw_ticket_id else f"row_{ticket_idx}"
        safe_card_key = "".join(
            ch if ch.isalnum() or ch in "-_" else "_" for ch in base_card_key
        )
        card_key = safe_card_key
        if card_key in seen_card_keys:
            card_key = f"{safe_card_key}_{ticket_idx}"
        seen_card_keys.add(card_key)

        is_confirming = bool(raw_ticket_id and pending_delete_id == raw_ticket_id)

        with st.container(border=True, key=f"ticket_card_{card_key}"):
            with st.container(
                horizontal=True,
                horizontal_alignment="distribute",
                vertical_alignment="center",
            ):
                with st.container(
                    horizontal=True, vertical_alignment="center", width="content"
                ):
                    st.markdown(f":material/confirmation_number: **`{ticket_id}`**")
                    st.badge(status_label, color=badge_color)
                if not is_confirming:
                    st.button(
                        "Delete",
                        icon=":material/delete:",
                        key=f"delete_ticket_btn_{card_key}",
                        disabled=not raw_ticket_id,
                        on_click=set_pending_delete_ticket,
                        args=(raw_ticket_id or None,),
                        help=(
                            f"Delete ticket {ticket_id}"
                            if raw_ticket_id
                            else "Cannot delete a ticket with a missing ticket ID."
                        ),
                    )
            st.markdown(f"**{title}**")
            if description and description != title:
                st.markdown(description)
            st.caption(f"Created: {created_display}")

            if raw_ticket_id and not is_confirming:
                editable_statuses = list(tickets.ALLOWED_TICKET_STATUSES)
                default_status_idx = (
                    editable_statuses.index(raw_status)
                    if raw_status in editable_statuses
                    else 0
                )
                with st.container(horizontal=True, vertical_alignment="center"):
                    selected_status = st.selectbox(
                        "Ticket status",
                        editable_statuses,
                        index=default_status_idx,
                        format_func=lambda s: s.replace("_", " ").title(),
                        key=f"status_select_{card_key}",
                        label_visibility="collapsed",
                    )
                    if st.button(
                        "Update Status",
                        icon=":material/sync:",
                        key=f"update_status_btn_{card_key}",
                        disabled=(selected_status == raw_status),
                    ):
                        try:
                            updated = tickets.update_ticket_status(
                                verified_session,
                                raw_ticket_id,
                                selected_status,
                                workspace_id=active_workspace_id,
                            )
                            st.session_state["ticket_feedback"] = (
                                "success",
                                updated.get("message")
                                or f"Support ticket {raw_ticket_id} status updated.",
                            )
                        except auth.SessionExpiredError as exc:
                            _handle_session_expired(str(exc))
                        except Exception as exc:
                            _logger.error("Failed to update ticket %s: %s", raw_ticket_id, exc)
                            st.session_state["ticket_feedback"] = (
                                "error",
                                f"Could not update ticket {raw_ticket_id}: {exc}",
                            )
                        st.rerun()

            if is_confirming:
                st.warning(
                    f"Are you sure you want to delete ticket `{raw_ticket_id}`? This action cannot be undone.",
                    title="Confirm deletion",
                    icon=":material/warning:",
                )
                with st.container(horizontal=True):
                    if st.button(
                        "Confirm Delete",
                        type="primary",
                        icon=":material/delete_forever:",
                        key=f"confirm_delete_btn_{card_key}",
                    ):
                        try:
                            result = tickets.delete_ticket(
                                verified_session,
                                raw_ticket_id,
                                workspace_id=active_workspace_id,
                            )
                            st.session_state["pending_delete_ticket_id"] = None
                            st.session_state["ticket_feedback"] = (
                                "success",
                                result.get("message")
                                or f"Support ticket {raw_ticket_id} deleted successfully.",
                            )
                        except auth.SessionExpiredError as exc:
                            _handle_session_expired(str(exc))
                        except Exception as exc:
                            _logger.error("Failed to delete ticket %s: %s", raw_ticket_id, exc)
                            st.session_state["pending_delete_ticket_id"] = None
                            st.session_state["ticket_feedback"] = (
                                "error",
                                f"Could not delete ticket {raw_ticket_id}: {exc}",
                            )
                        st.rerun()

                    st.button(
                        "Cancel",
                        icon=":material/close:",
                        key=f"cancel_delete_btn_{card_key}",
                        on_click=set_pending_delete_ticket,
                        args=(None,),
                    )


st.set_page_config(
    page_title="OpsPilot AI — IT support assistant",
    page_icon=":material/support_agent:",
    layout="wide",
)

if st.session_state.pop("_clear_workspace_on_rerun", False):
    clear_user_workspace_state()

st.session_state.setdefault("auth_session", None)
st.session_state.setdefault("auth_notice", None)
st.session_state.setdefault("messages", [])
st.session_state.setdefault("indexed_files", {})
st.session_state.setdefault("dark_mode", True)
st.session_state.setdefault("active_page", "AI Assistant")
st.session_state.setdefault("pending_delete_ticket_id", None)
st.session_state.setdefault("ticket_feedback", None)
st.session_state.setdefault("active_workspace_id", None)
st.session_state.setdefault("hydrated_workspaces", set())
st.session_state.setdefault("workspace_documents_cache", {})
st.session_state.setdefault("doc_feedback", None)

with st.sidebar:
    is_dark = bool(st.session_state["dark_mode"])
    brand_col, theme_col = st.columns([4, 1], vertical_alignment="center")
    with brand_col:
        st.html(SIDEBAR_BRAND_HTML)
    with theme_col:
        st.button(
            "",
            icon=":material/dark_mode:" if is_dark else ":material/light_mode:",
            help="Switch to Light Mode" if is_dark else "Switch to Dark Mode",
            key="theme_toggle_btn",
            on_click=toggle_theme,
        )

    # Apply the selected Dark or Light theme CSS right away without modifying config.toml.
    st.html(f"<style>{ui_helpers.build_theme_css(is_dark)}</style>")

verified_session, session_notice = auth.restore_or_verify_session(
    st.session_state.get("auth_session")
)
if verified_session is None:
    if st.session_state.get("auth_session") is not None:
        clear_auth_session_state()
    with st.sidebar:
        st.caption("Sign in to access OpsPilot AI.")
    render_auth_page(session_notice=session_notice)
    st.stop()

previous_session = st.session_state.get("auth_session") or {}
previous_uid = str((previous_session.get("user") or {}).get("id") or "")
verified_uid = str((verified_session.get("user") or {}).get("id") or "")
if previous_uid and verified_uid and previous_uid != verified_uid:
    clear_user_workspace_state()
st.session_state["auth_session"] = verified_session
current_user = verified_session["user"]

with st.sidebar:
    st.html('<div class="opspilot-sidebar-label">Navigation</div>')
    active_page = st.radio(
        "Select workspace section",
        ["AI Assistant", "Support Tickets"],
        key="active_page",
        label_visibility="collapsed",
    )

    if has_groq_api_key():
        st.html(
            '<div class="opspilot-status-card">'
            '<span class="opspilot-status-dot"></span>'
            '<div><div class="opspilot-status-title">Groq API Connected</div>'
            '<div class="opspilot-status-sub">Fast &amp; Reliable</div></div>'
            "</div>"
        )
    else:
        st.warning(
            "Set `GROQ_API_KEY` in `.streamlit/secrets.toml` or `.env` before asking questions.",
            title="Groq API key missing",
        )

    st.html('<div class="opspilot-sidebar-label">Knowledge Base</div>')

    uploaded_files = st.file_uploader(
        "Upload IT support documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key="doc_uploader",
        help=(
            f"Upload up to {config.MAX_UPLOAD_FILES} PDF or TXT files "
            f"(max {config.MAX_UPLOAD_FILE_MB} MB each)."
        ),
    )

    if st.button(
        "Process Documents",
        type="primary",
        icon=":material/upload_file:",
        width="stretch",
        key="process_docs_btn",
    ):
        if not uploaded_files:
            st.warning("Select at least one PDF or TXT file first.")
        else:
            try:
                with st.spinner("Loading, splitting, and indexing documents..."):
                    added_chunks, skipped_files, errors = process_uploaded_files(
                        uploaded_files, verified_session
                    )

                if added_chunks > 0:
                    st.success(
                        f"Added {added_chunks} chunk(s) to the vector store.",
                        icon=":material/check_circle:",
                    )
                if skipped_files > 0:
                    st.info(
                        f"Skipped {skipped_files} already-indexed file(s) to avoid duplicates."
                    )
                for err in errors:
                    st.error(err, title="Document ingestion issue")
            except auth.SessionExpiredError as exc:
                _handle_session_expired(str(exc))
            except PermissionError as exc:
                st.error(str(exc), title="Workspace access denied")
            except Exception as exc:
                _logger.error("Document processing failed: %s", exc)
                st.error(str(exc), title="Failed to process documents")

    doc_feedback = st.session_state.get("doc_feedback")
    if isinstance(doc_feedback, tuple) and len(doc_feedback) == 2:
        doc_fb_level, doc_fb_msg = doc_feedback
        st.session_state["doc_feedback"] = None
        if doc_fb_level == "success":
            st.success(doc_fb_msg, icon=":material/check_circle:")
        elif doc_fb_level == "error":
            st.error(doc_fb_msg, title="Document action failed")
        else:
            st.info(doc_fb_msg)

    sidebar_docs_error: str | None = None
    sidebar_ws_id = ""
    workspace_docs: list[dict[str, Any]] = []
    docs_cache = st.session_state.setdefault("workspace_documents_cache", {})

    try:
        sidebar_ws_id = _resolve_active_workspace_id(verified_session)
        if sidebar_ws_id not in docs_cache:
            docs_cache[sidebar_ws_id] = documents.list_document_metadata(
                verified_session,
                sidebar_ws_id,
            )
        workspace_docs = [
            row for row in docs_cache.get(sidebar_ws_id, []) if isinstance(row, dict)
        ]
    except auth.SessionExpiredError as exc:
        _handle_session_expired(str(exc))
    except PermissionError as exc:
        sidebar_docs_error = str(exc)
    except Exception as exc:
        _logger.error("Failed to list workspace documents: %s", exc)
        sidebar_docs_error = _sanitize_document_ui_error(
            exc, "Unable to load workspace documents right now."
        )

    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        st.caption(f"Workspace Documents ({len(workspace_docs)})")
        if st.button(
            "",
            icon=":material/refresh:",
            help="Refresh workspace documents",
            key="refresh_docs_btn",
            disabled=not bool(sidebar_ws_id),
        ):
            docs_cache.pop(sidebar_ws_id, None)
            st.session_state.setdefault("hydrated_workspaces", set()).discard(sidebar_ws_id)
            st.rerun()

    if sidebar_docs_error:
        st.error(sidebar_docs_error, title="Workspace document issue")
    elif not workspace_docs:
        st.caption("No stored documents in this workspace yet.")
    else:
        seen_doc_keys: set[str] = set()
        for doc_idx, doc_row in enumerate(workspace_docs):
            raw_doc_id = str(doc_row.get("id") or "").strip()
            filename = str(doc_row.get("filename") or "Unknown document").strip()
            file_type = str(doc_row.get("file_type") or "").strip().upper() or "FILE"
            created_display = format_ticket_date(doc_row.get("created_at"))

            base_doc_key = raw_doc_id if raw_doc_id else f"doc_{doc_idx}"
            safe_doc_key = "".join(
                ch if ch.isalnum() or ch in "-_" else "_" for ch in base_doc_key
            )
            doc_key = safe_doc_key
            if doc_key in seen_doc_keys:
                doc_key = f"{safe_doc_key}_{doc_idx}"
            seen_doc_keys.add(doc_key)

            with st.container(border=True, key=f"kb_doc_card_{doc_key}"):
                info_col, action_col = st.columns([5, 1], vertical_alignment="center")
                with info_col:
                    st.markdown(f":material/description: **{filename}**")
                    st.caption(f"{file_type} · {created_display}")
                with action_col:
                    if st.button(
                        "",
                        icon=":material/delete:",
                        help=f"Delete {filename}",
                        key=f"delete_doc_btn_{doc_key}",
                        disabled=not bool(raw_doc_id and sidebar_ws_id),
                    ):
                        try:
                            auth_ws_id = _resolve_active_workspace_id(verified_session)
                            store = load_vector_store()
                            documents.delete_workspace_document_and_chunks(
                                verified_session,
                                auth_ws_id,
                                raw_doc_id,
                                vector_store=store,
                            )
                            docs_cache.pop(auth_ws_id, None)
                            st.session_state["indexed_files"].pop(raw_doc_id, None)
                            st.session_state["indexed_files"].pop(f"{auth_ws_id}:{filename}", None)
                            st.session_state["doc_feedback"] = (
                                "success",
                                f"Deleted '{filename}' from the workspace Knowledge Base.",
                            )
                        except auth.SessionExpiredError as exc:
                            _handle_session_expired(str(exc))
                        except Exception as exc:
                            _logger.error(
                                "Failed to delete workspace document %s: %s",
                                raw_doc_id,
                                exc,
                            )
                            st.session_state["doc_feedback"] = (
                                "error",
                                _sanitize_document_ui_error(
                                    exc,
                                    "Unable to delete document right now. Please try again.",
                                ),
                            )
                        st.rerun()

    st.divider()
    st.html('<div class="opspilot-sidebar-label">Account</div>')
    user_label = current_user.get("email") or "Authenticated User"
    st.markdown(f":material/account_circle: **{user_label}**")
    st.button(
        "Log Out",
        icon=":material/logout:",
        width="stretch",
        key="logout_btn",
        on_click=handle_logout,
    )

    st.html('<div class="opspilot-sidebar-label">Session</div>')
    if st.button(
        "Clear Chat",
        icon=":material/delete:",
        width="stretch",
        key="clear_chat_btn",
    ):
        st.session_state["messages"] = []
        st.rerun()

    st.caption("OpsPilot AI v1.0 · Smarter Support. Faster Solutions.")

if active_page == "AI Assistant":
    st.session_state["pending_delete_ticket_id"] = None
    render_assistant_page(verified_session)
else:
    render_tickets_page(verified_session)
