"""Unit tests for safe redacted application logging."""

import logging
import os
import unittest
from unittest.mock import patch

from src import logging_utils


class TestLoggingUtils(unittest.TestCase):
    """Verify standard-library logging redaction across secrets, tokens, and PII."""

    def test_redact_sensitive_text_masks_keys_tokens_passwords_and_emails(self) -> None:
        raw_message = (
            "email=alice.support+it@company.com "
            "Authorization: Bearer abc123.token_value "
            "Authorization: Basic dXNlcjpwYXNz "
            "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.sig123456 "
            "groq=gsk_secret_abc123 "
            "ls=lsv2_pt_secret_xyz789 "
            "sb=sb_publishable_abc12345 "
            "sb_priv=sb_secret_admin9999 "
            '{"password": "MySecretPassword1!", "access_token": "tok_secret"} '
            "max_tokens=100 ticket=TKT-12345678"
        )

        scrubbed = logging_utils.redact_sensitive_text(raw_message)

        for secret_value in (
            "alice.support+it@company.com",
            "abc123.token_value",
            "dXNlcjpwYXNz",
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.sig123456",
            "gsk_secret_abc123",
            "lsv2_pt_secret_xyz789",
            "sb_publishable_abc12345",
            "sb_secret_admin9999",
            "MySecretPassword1!",
            "tok_secret",
        ):
            self.assertNotIn(secret_value, scrubbed)

        self.assertIn("[REDACTED_EMAIL]", scrubbed)
        self.assertIn("Bearer [REDACTED]", scrubbed)
        self.assertIn("Basic [REDACTED]", scrubbed)
        self.assertIn("[REDACTED_JWT]", scrubbed)
        self.assertIn("[REDACTED_GROQ_KEY]", scrubbed)
        self.assertIn("[REDACTED_LANGSMITH_KEY]", scrubbed)
        self.assertIn("[REDACTED_SUPABASE_KEY]", scrubbed)
        self.assertIn('"password": [REDACTED]', scrubbed)
        self.assertIn('"access_token": [REDACTED]', scrubbed)
        # Non-sensitive troubleshooting metadata must remain intact.
        self.assertIn("max_tokens=100 ticket=TKT-12345678", scrubbed)
        self.assertEqual(logging_utils.redact_sensitive_text(None), "")

    def test_logger_redacts_formatted_args_and_exception_tracebacks(self) -> None:
        logger = logging_utils.get_logger("opspilot.test_audit")

        with self.assertLogs("opspilot.test_audit", level="INFO") as captured:
            logger.info(
                "Login failed for %s using key=%s and ls=%s",
                "user@example.com",
                "gsk_supersecret99",
                "lsv2_supersecret99",
            )

        logged_line = "\n".join(captured.output)
        self.assertNotIn("user@example.com", logged_line)
        self.assertNotIn("gsk_supersecret99", logged_line)
        self.assertNotIn("lsv2_supersecret99", logged_line)
        self.assertIn("[REDACTED_EMAIL]", logged_line)
        self.assertIn("[REDACTED_GROQ_KEY]", logged_line)

        formatter = logging_utils.RedactingFormatter("%(levelname)s | %(message)s")
        try:
            raise RuntimeError("Failed with sb_secret_leak999 for admin@example.com")
        except RuntimeError as exc:
            record = logger.makeRecord(
                logger.name,
                logging.ERROR,
                __file__,
                0,
                "Unexpected failure",
                (),
                (type(exc), exc, exc.__traceback__),
            )
            formatted = formatter.format(record)

        self.assertNotIn("sb_secret_leak999", formatted)
        self.assertNotIn("admin@example.com", formatted)
        self.assertIn("[REDACTED_SUPABASE_KEY]", formatted)
        self.assertIn("[REDACTED_EMAIL]", formatted)

    def test_get_logger_is_idempotent_and_validates_log_level(self) -> None:
        base_logger = logging.getLogger("opspilot")
        with patch.dict(os.environ, {"LOG_LEVEL": "DEBUG"}, clear=False):
            first = logging_utils.get_logger("opspilot.child")
            handler_count = len(base_logger.handlers)
            second = logging_utils.get_logger("opspilot.child")
            self.assertIs(first, second)
            self.assertEqual(len(base_logger.handlers), handler_count)
            self.assertEqual(base_logger.level, logging.DEBUG)

        with patch.dict(os.environ, {"LOG_LEVEL": "INVALID_LEVEL"}, clear=False):
            logging_utils.get_logger("opspilot.child")
            self.assertEqual(base_logger.level, logging.INFO)


if __name__ == "__main__":
    unittest.main()
