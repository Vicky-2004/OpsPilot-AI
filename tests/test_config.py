"""Unit tests for LangSmith tracing configuration (Day 3 - Task 1)."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langsmith import utils as ls_utils

from src import config, supabase_client


class TestLangSmithConfig(unittest.TestCase):
    """Verify LangSmith tracing defaults and API key safeguards."""

    def tearDown(self) -> None:
        ls_utils.get_env_var.cache_clear()

    def test_tracing_disabled_by_default_and_when_false(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            ls_utils.get_env_var.cache_clear()
            enabled = config.configure_langsmith()
            self.assertFalse(enabled)
            self.assertEqual(os.environ["LANGSMITH_TRACING"], "false")
            self.assertFalse(ls_utils.tracing_is_enabled())

        with patch.dict(
            os.environ,
            {"LANGSMITH_TRACING": "false", "LANGSMITH_API_KEY": "lsv2_test_key"},
            clear=True,
        ):
            ls_utils.get_env_var.cache_clear()
            enabled = config.configure_langsmith()
            self.assertFalse(enabled)
            self.assertEqual(os.environ["LANGSMITH_TRACING"], "false")
            self.assertFalse(ls_utils.tracing_is_enabled())

    def test_tracing_stays_disabled_for_missing_or_placeholder_api_key(self) -> None:
        for bad_key in ("", "   ", "your_langsmith_api_key_here"):
            with patch.dict(
                os.environ,
                {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": bad_key},
                clear=True,
            ):
                ls_utils.get_env_var.cache_clear()
                enabled = config.configure_langsmith()
                self.assertFalse(enabled)
                self.assertEqual(os.environ["LANGSMITH_TRACING"], "false")
                self.assertFalse(ls_utils.tracing_is_enabled())

    def test_tracing_enabled_with_valid_api_key_and_project_default(self) -> None:
        with patch.dict(
            os.environ,
            {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "lsv2_test_key"},
            clear=True,
        ):
            ls_utils.get_env_var.cache_clear()
            enabled = config.configure_langsmith()
            self.assertTrue(enabled)
            self.assertEqual(os.environ["LANGSMITH_TRACING"], "true")
            self.assertEqual(os.environ["LANGSMITH_PROJECT"], "opspilot-ai")
            self.assertTrue(ls_utils.tracing_is_enabled())

        with patch.dict(
            os.environ,
            {
                "LANGSMITH_TRACING": "True",
                "LANGSMITH_API_KEY": "lsv2_test_key",
                "LANGSMITH_PROJECT": "custom-project",
            },
            clear=True,
        ):
            ls_utils.get_env_var.cache_clear()
            enabled = config.configure_langsmith()
            self.assertTrue(enabled)
            self.assertEqual(os.environ["LANGSMITH_PROJECT"], "custom-project")
            self.assertTrue(ls_utils.tracing_is_enabled())


class TestSupabaseConfig(unittest.TestCase):
    """Verify safe environment/secrets lookup and non-cached Supabase client factory."""

    def test_get_config_value_prefers_env_and_handles_missing_secrets(self) -> None:
        fake_secrets = {"SUPABASE_URL": "https://from-secrets.supabase.co"}

        # Missing secrets.toml error must never crash CLI or test runs.
        with patch.dict(os.environ, {}, clear=True), patch(
            "streamlit.secrets",
            new=SimpleNamespace(
                get=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                    FileNotFoundError("secrets.toml not found")
                )
            ),
        ):
            self.assertEqual(config.get_config_value("SUPABASE_URL", "fallback"), "fallback")

        # Falls back to st.secrets when env var is missing or whitespace.
        with patch.dict(os.environ, {"SUPABASE_URL": "   "}, clear=True), patch(
            "streamlit.secrets", new=fake_secrets
        ):
            self.assertEqual(
                config.get_config_value("SUPABASE_URL"),
                "https://from-secrets.supabase.co",
            )

        # Environment variables take precedence over st.secrets.
        with patch.dict(
            os.environ,
            {"SUPABASE_URL": " https://from-env.supabase.co "},
            clear=True,
        ), patch("streamlit.secrets", new=fake_secrets):
            self.assertEqual(
                config.get_config_value("SUPABASE_URL"),
                "https://from-env.supabase.co",
            )

    def test_supabase_config_validation_and_secret_key_guard(self) -> None:
        with patch.dict(os.environ, {}, clear=True), patch(
            "src.config._read_streamlit_secret", return_value=""
        ):
            self.assertFalse(config.has_supabase_config())

        for bad_url, bad_key in (
            ("https://your-project-ref.supabase.co", "sb_publishable_valid"),
            ("ftp://invalid.supabase.co", "sb_publishable_valid"),
            ("https://demo.supabase.co", "your_supabase_publishable_key_here"),
            ("https://demo.supabase.co", "sb_secret_not_allowed_here"),
            ("https://demo.supabase.co", ""),
        ):
            with patch.dict(
                os.environ,
                {"SUPABASE_URL": bad_url, "SUPABASE_KEY": bad_key},
                clear=True,
            ), patch("src.config._read_streamlit_secret", return_value=""):
                self.assertFalse(config.has_supabase_config())
                with self.assertRaises(ValueError):
                    config.validate_supabase_config(bad_url, bad_key)

        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "https://demo.supabase.co/",
                "SUPABASE_KEY": "sb_publishable_valid_123",
            },
            clear=True,
        ):
            self.assertEqual(
                config.get_supabase_config(),
                ("https://demo.supabase.co", "sb_publishable_valid_123"),
            )
            self.assertTrue(config.has_supabase_config())

    def test_create_supabase_client_returns_fresh_clients_and_validates(self) -> None:
        with patch.dict(os.environ, {}, clear=True), patch(
            "src.config._read_streamlit_secret", return_value=""
        ):
            with self.assertRaises(ValueError):
                supabase_client.create_supabase_client()

        with self.assertRaises(ValueError):
            supabase_client.create_supabase_client(
                url="https://demo.supabase.co",
                key="sb_secret_forbidden",
            )

        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "https://demo.supabase.co/",
                "SUPABASE_KEY": "sb_publishable_demo_key",
            },
            clear=True,
        ), patch(
            "src.supabase_client.create_client",
            side_effect=lambda u, k: SimpleNamespace(url=u, key=k),
        ) as mock_create:
            client_one = supabase_client.create_supabase_client()
            client_two = supabase_client.create_supabase_client()

        self.assertEqual(mock_create.call_count, 2)
        mock_create.assert_called_with(
            "https://demo.supabase.co", "sb_publishable_demo_key"
        )
        self.assertIsNot(client_one, client_two)


if __name__ == "__main__":
    unittest.main()
