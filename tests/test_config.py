"""Unit tests for LangSmith tracing configuration (Day 3 - Task 1)."""

import os
import unittest
from unittest.mock import patch

from langsmith import utils as ls_utils

from src import config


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


if __name__ == "__main__":
    unittest.main()
