"""Minimal non-cached Supabase client factory for OpsPilot AI."""

from supabase import Client, create_client

from src import config


def create_supabase_client(
    url: str | None = None,
    key: str | None = None,
) -> Client:
    """Create a fresh Supabase client from config or explicit credentials.

    Intentionally does not use @st.cache_resource because Supabase clients hold
    per-user session tokens and must stay isolated across Streamlit sessions.
    """
    configured_url, configured_key = config.get_supabase_config()
    resolved_url = url if url is not None else configured_url
    resolved_key = key if key is not None else configured_key

    clean_url, clean_key = config.validate_supabase_config(resolved_url, resolved_key)
    return create_client(clean_url, clean_key)
