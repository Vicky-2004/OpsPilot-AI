"""Unit tests for Supabase authentication and session isolation (Task 3)."""

import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from supabase_auth.errors import (
    AuthApiError,
    AuthRetryableError,
    AuthWeakPasswordError,
)

from src import auth


class TestSupabaseAuth(unittest.TestCase):
    """Verify email/password sign up, login, logout, validation, and token checks."""

    def setUp(self) -> None:
        self.env_patcher = patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "https://demo.supabase.co",
                "SUPABASE_KEY": "sb_publishable_demo_key",
            },
            clear=False,
        )
        self.env_patcher.start()

    def tearDown(self) -> None:
        self.env_patcher.stop()

    def _make_mock_client(self) -> MagicMock:
        client = MagicMock()
        client.auth = MagicMock()
        client.postgrest = MagicMock()
        return client

    def test_sign_up_validation_and_confirmation_flow(self) -> None:
        with self.assertRaises(ValueError):
            auth.sign_up_user("invalid-email", "secret123", "secret123")
        with self.assertRaises(ValueError):
            auth.sign_up_user("user@company.com", "123", "123")
        with self.assertRaises(ValueError):
            auth.sign_up_user("user@company.com", "secret123", "different123")

        mock_client = self._make_mock_client()
        mock_client.auth.sign_up.return_value = SimpleNamespace(
            user=SimpleNamespace(id="usr-100", email="new@company.com"),
            session=None,
        )

        with patch(
            "src.supabase_client.create_supabase_client", return_value=mock_client
        ):
            result = auth.sign_up_user(
                " New@Company.com ", "secret123", "secret123"
            )

        mock_client.auth.sign_up.assert_called_once_with(
            {"email": "new@company.com", "password": "secret123"}
        )
        self.assertTrue(result["needs_email_confirmation"])
        self.assertIsNone(result["session"])
        self.assertEqual(result["user"], {"id": "usr-100", "email": "new@company.com"})

    def test_sign_up_with_immediate_session(self) -> None:
        mock_client = self._make_mock_client()
        mock_client.auth.sign_up.return_value = SimpleNamespace(
            user=SimpleNamespace(id="usr-101", email="instant@company.com"),
            session=SimpleNamespace(
                access_token="tok_instant",
                refresh_token="ref_instant",
                expires_at=int(time.time()) + 3600,
                user=SimpleNamespace(id="usr-101", email="instant@company.com"),
            ),
        )

        with patch(
            "src.supabase_client.create_supabase_client", return_value=mock_client
        ):
            result = auth.sign_up_user(
                "instant@company.com", "secret123", "secret123"
            )

        self.assertFalse(result["needs_email_confirmation"])
        self.assertEqual(result["session"]["access_token"], "tok_instant")
        self.assertNotIn("secret123", repr(result))

    def test_login_success_invalid_credentials_and_missing_config(self) -> None:
        with patch("src.config.has_supabase_config", return_value=False):
            with self.assertRaises(RuntimeError):
                auth.login_user("user@company.com", "secret123")

        mock_client = self._make_mock_client()
        mock_client.auth.sign_in_with_password.side_effect = RuntimeError(
            "Invalid login credentials token=secret_raw_leak"
        )
        with patch(
            "src.supabase_client.create_supabase_client", return_value=mock_client
        ):
            with self.assertRaises(RuntimeError) as ctx:
                auth.login_user("user@company.com", "wrong_pass")
        self.assertEqual(str(ctx.exception), "Invalid email or password.")
        self.assertNotIn("secret_raw_leak", str(ctx.exception))

        mock_client = self._make_mock_client()
        mock_client.auth.sign_in_with_password.return_value = SimpleNamespace(
            user=SimpleNamespace(id="usr-200", email="alice@company.com"),
            session=SimpleNamespace(
                access_token="tok_alice",
                refresh_token="ref_alice",
                expires_at=int(time.time()) + 3600,
                user=SimpleNamespace(id="usr-200", email="alice@company.com"),
            ),
        )
        with patch(
            "src.supabase_client.create_supabase_client", return_value=mock_client
        ):
            session_data = auth.login_user("Alice@Company.com", "secret123")

        self.assertEqual(session_data["access_token"], "tok_alice")
        self.assertEqual(session_data["refresh_token"], "ref_alice")
        self.assertEqual(
            session_data["user"],
            {"id": "usr-200", "email": "alice@company.com"},
        )

    def test_session_verification_refresh_and_tamper_rejection(self) -> None:
        self.assertEqual(auth.restore_or_verify_session(None), (None, None))
        self.assertEqual(auth.restore_or_verify_session({}), (None, None))

        # Valid active token verified directly via Supabase Auth get_user.
        mock_client = self._make_mock_client()
        mock_client.auth.get_user.return_value = SimpleNamespace(
            user=SimpleNamespace(id="usr-1", email="alice@company.com")
        )
        with patch(
            "src.supabase_client.create_supabase_client", return_value=mock_client
        ):
            verified, err = auth.restore_or_verify_session(
                {
                    "access_token": "valid_tok",
                    "refresh_token": "valid_ref",
                    "expires_at": 2000,
                    "user": {"id": "usr-1", "email": "alice@company.com"},
                },
                now_ts=1000,
            )
        self.assertIsNone(err)
        self.assertIsNotNone(verified)
        mock_client.auth.get_user.assert_called_once_with("valid_tok")

        # Near-expiry token automatically refreshes via refresh_session.
        refresh_client = self._make_mock_client()
        refresh_client.auth.refresh_session.return_value = SimpleNamespace(
            user=SimpleNamespace(id="usr-1", email="alice@company.com"),
            session=SimpleNamespace(
                access_token="new_tok",
                refresh_token="new_ref",
                expires_at=5000,
                user=SimpleNamespace(id="usr-1", email="alice@company.com"),
            ),
        )
        refresh_client.auth.get_user.return_value = SimpleNamespace(
            user=SimpleNamespace(id="usr-1", email="alice@company.com")
        )
        with patch(
            "src.supabase_client.create_supabase_client", return_value=refresh_client
        ):
            refreshed, err = auth.restore_or_verify_session(
                {
                    "access_token": "old_tok",
                    "refresh_token": "old_ref",
                    "expires_at": 1030,
                    "user": {"id": "usr-1", "email": "alice@company.com"},
                },
                now_ts=1000,
            )
        self.assertIsNone(err)
        self.assertEqual(refreshed["access_token"], "new_tok")
        refresh_client.auth.refresh_session.assert_called_once_with("old_ref")
        refresh_client.auth.get_user.assert_called_once_with("new_tok")

        # Forged/invalid session rejected fail-closed.
        bad_client = self._make_mock_client()
        bad_client.auth.get_user.side_effect = RuntimeError("invalid JWT")
        bad_client.auth.refresh_session.side_effect = RuntimeError("invalid refresh")
        with patch(
            "src.supabase_client.create_supabase_client", return_value=bad_client
        ):
            rejected, err = auth.restore_or_verify_session(
                {
                    "access_token": "forged_tok",
                    "refresh_token": "forged_ref",
                    "expires_at": 9999999999,
                    "user": {"id": "spoofed", "email": "admin@company.com"},
                },
                now_ts=1000,
            )
        self.assertIsNone(rejected)
        self.assertIsNotNone(err)

    def test_logout_and_isolated_per_user_rls_clients(self) -> None:
        mock_client = self._make_mock_client()
        with patch(
            "src.supabase_client.create_supabase_client", return_value=mock_client
        ):
            auth.logout_user(
                {"access_token": "tok_a", "refresh_token": "ref_a"}
            )
        mock_client.auth.set_session.assert_called_once_with("tok_a", "ref_a")
        mock_client.auth.sign_out.assert_called_once_with({"scope": "local"})

        # Logout tolerates expired/offline errors cleanly.
        failing_client = self._make_mock_client()
        failing_client.auth.set_session.side_effect = RuntimeError("network error")
        with patch(
            "src.supabase_client.create_supabase_client", return_value=failing_client
        ):
            auth.logout_user({"access_token": "tok_a", "refresh_token": "ref_a"})

        # Logout without refresh_token skips unsupported auth.admin.sign_out cleanly.
        admin_check_client = self._make_mock_client()
        with patch(
            "src.supabase_client.create_supabase_client", return_value=admin_check_client
        ) as mock_factory:
            auth.logout_user({"access_token": "tok_without_refresh"})
        mock_factory.assert_not_called()
        admin_check_client.auth.admin.sign_out.assert_not_called()

        with self.assertRaises(PermissionError):
            auth.create_authenticated_client(None)
        with self.assertRaises(PermissionError):
            auth.create_authenticated_client({"access_token": ""})

        client_a = self._make_mock_client()
        client_b = self._make_mock_client()
        with patch(
            "src.supabase_client.create_supabase_client",
            side_effect=[client_a, client_b],
        ):
            res_a = auth.create_authenticated_client({"access_token": "jwt_user_a"})
            res_b = auth.create_authenticated_client({"access_token": "jwt_user_b"})

        self.assertIsNot(res_a, res_b)
        client_a.postgrest.auth.assert_called_once_with("jwt_user_a")
        client_b.postgrest.auth.assert_called_once_with("jwt_user_b")

        with self.assertRaises(PermissionError):
            auth.create_authenticated_client({"access_token": "jwt\r\ninjection"})

    def test_create_authenticated_client_sets_storage_and_postgrest_bearer_headers(self) -> None:
        from storage3.exceptions import StorageApiError

        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "https://demo.supabase.co",
                "SUPABASE_KEY": "sb_publishable_demo_key",
            },
            clear=False,
        ):
            client = auth.create_authenticated_client({"access_token": "jwt_storage_user"})

        self.assertEqual(
            client.options.headers.get("Authorization"),
            "Bearer jwt_storage_user",
        )
        self.assertEqual(
            client.options.headers.get("apiKey"),
            "sb_publishable_demo_key",
        )
        self.assertEqual(
            client.storage.session.headers.get("Authorization"),
            "Bearer jwt_storage_user",
        )
        self.assertEqual(
            client.postgrest.session.headers.get("Authorization"),
            "Bearer jwt_storage_user",
        )

        self.assertTrue(
            auth.is_confirmed_jwt_expiry(
                StorageApiError("Invalid Compact JWS", "InvalidJWT", 400)
            )
        )
        self.assertTrue(
            auth.is_confirmed_jwt_expiry(
                StorageApiError("Unauthorized", "Unauthorized", "401")
            )
        )
        self.assertFalse(
            auth.is_confirmed_jwt_expiry(
                StorageApiError("new row violates row-level security policy", "Unauthorized", 403)
            )
        )

        verify_client = self._make_mock_client()
        verify_client.auth.get_user.return_value = SimpleNamespace(
            user=SimpleNamespace(id="usr-resolved", email="user@company.com")
        )
        self.assertEqual(
            auth.resolve_authenticated_user_id(
                verify_client,
                {"access_token": "jwt_valid"},
            ),
            "usr-resolved",
        )

        expired_client = self._make_mock_client()
        expired_client.auth.get_user.side_effect = RuntimeError("JWT expired secret_leak")
        with self.assertRaises(auth.SessionExpiredError) as exp_ctx:
            auth.resolve_authenticated_user_id(
                expired_client,
                {"access_token": "jwt_expired"},
            )
        self.assertNotIn("secret_leak", str(exp_ctx.exception))

        # Invalid/revoked API key HTTP 401 and unrelated 401s must NOT classify as JWT expiry.
        self.assertFalse(
            auth.is_confirmed_jwt_expiry(
                StorageApiError("Invalid API key sb_publishable_secret", "Unauthorized", 401)
            )
        )
        self.assertFalse(
            auth.is_confirmed_jwt_expiry(
                AuthApiError("No API key found in request", 401, "invalid_api_key")
            )
        )
        self.assertFalse(
            auth.is_confirmed_jwt_expiry(
                AuthApiError("Invalid login credentials", 401, "invalid_credentials")
            )
        )
        self.assertFalse(
            auth.is_confirmed_jwt_expiry(
                SimpleNamespace(status=401, code="provider_error", message="Upstream webhook rejected")
            )
        )
        self.assertTrue(
            auth.is_api_key_error(
                StorageApiError("Invalid API key", "Unauthorized", 401)
            )
        )

        # resolve_authenticated_user_id keeps API key 401, 429 rate-limit, and 5xx as RuntimeError.
        bad_key_client = self._make_mock_client()
        bad_key_client.auth.get_user.side_effect = AuthApiError(
            "Invalid API key sb_publishable_leak", 401, None
        )
        with self.assertRaises(RuntimeError) as key_ctx:
            auth.resolve_authenticated_user_id(bad_key_client, {"access_token": "jwt_valid"})
        self.assertNotIsInstance(key_ctx.exception, auth.SessionExpiredError)
        self.assertIn("supabase_key", str(key_ctx.exception).lower())
        self.assertNotIn("sb_publishable_leak", str(key_ctx.exception))

        rate_client = self._make_mock_client()
        rate_client.auth.get_user.side_effect = AuthApiError(
            "Too many requests for user@company.com", 429, "over_request_rate_limit"
        )
        with self.assertRaises(RuntimeError) as rate_ctx:
            auth.resolve_authenticated_user_id(rate_client, {"access_token": "jwt_valid"})
        self.assertNotIsInstance(rate_ctx.exception, auth.SessionExpiredError)
        self.assertIn("too many authentication requests", str(rate_ctx.exception).lower())
        self.assertNotIn("user@company.com", str(rate_ctx.exception))

        for provider_exc in (
            AuthApiError("Internal gateway failure", 500, "unexpected_failure"),
            AuthRetryableError("Upstream Auth 503 Service Unavailable", 503),
            SimpleNamespace(status_code=502, message="Bad Gateway"),
        ):
            outage_client = self._make_mock_client()
            outage_client.auth.get_user.side_effect = provider_exc
            with self.assertRaises(RuntimeError) as srv_ctx:
                auth.resolve_authenticated_user_id(outage_client, {"access_token": "jwt_valid"})
            self.assertNotIsInstance(srv_ctx.exception, auth.SessionExpiredError)

    def test_sign_up_maps_structured_supabase_errors_safely(self) -> None:
        cases = [
            (
                AuthApiError("Email address leak@secret.com is invalid", 400, "email_address_invalid"),
                "valid email address",
            ),
            (
                AuthApiError("User already exists", 422, "user_already_exists"),
                "already exists",
            ),
            (
                AuthWeakPasswordError("Password must include symbol", 422, ["symbol"]),
                "security requirements",
            ),
            (
                AuthApiError("Signups not allowed for this instance", 422, "signup_disabled"),
                "currently disabled",
            ),
            (
                AuthApiError("Error sending confirmation email", 500, "unexpected_failure"),
                "confirmation email",
            ),
            (
                AuthApiError("Email rate limit exceeded", 429, "over_email_send_rate_limit"),
                "limit reached",
            ),
            (
                AuthApiError("Invalid API key sb_publishable_leak", 401, None),
                "rejected the request as unauthorized",
            ),
            (
                AuthRetryableError("Connection failed to https://host", 503),
                "temporarily unavailable",
            ),
            (
                AuthApiError("Database trigger error", 500, "unexpected_failure"),
                "temporarily unavailable",
            ),
        ]

        for error_obj, expected_snippet in cases:
            mock_client = self._make_mock_client()
            mock_client.auth.sign_up.side_effect = error_obj
            with patch(
                "src.supabase_client.create_supabase_client",
                return_value=mock_client,
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    auth.sign_up_user("user@company.com", "Secret123!", "Secret123!")

            msg = str(ctx.exception)
            self.assertIn(expected_snippet, msg.lower())
            self.assertNotIn("Secret123!", msg)
            self.assertNotIn("sb_publishable_leak", msg)
            self.assertNotIn("leak@secret.com", msg)
            self.assertNotIn("user@company.com", msg)

    def test_unknown_auth_error_shows_safe_code_and_status_without_secrets(self) -> None:
        mock_client = self._make_mock_client()
        mock_client.auth.sign_up.side_effect = AuthApiError(
            "Sensitive payload token=jwt_123 password=pass api_key=key_abc email=me@site.com",
            418,
            "custom_signup_code",
        )
        with patch(
            "src.supabase_client.create_supabase_client", return_value=mock_client
        ):
            with self.assertRaises(RuntimeError) as ctx:
                auth.sign_up_user("user@company.com", "Secret123!", "Secret123!")

        msg = str(ctx.exception)
        self.assertIn("Unable to create account right now. Please try again.", msg)
        self.assertIn("code: custom_signup_code", msg)
        self.assertIn("status: 418", msg)
        for sensitive in ("jwt_123", "key_abc", "me@site.com", "Secret123!"):
            self.assertNotIn(sensitive, msg)

        # Poisoned non-identifier code attributes must not be echoed either.
        poisoned_client = self._make_mock_client()
        poisoned_client.auth.sign_up.side_effect = AuthApiError(
            "Raw failure",
            418,
            "secret_token=leaked_value",  # type: ignore[arg-type]
        )
        with patch(
            "src.supabase_client.create_supabase_client", return_value=poisoned_client
        ):
            with self.assertRaises(RuntimeError) as ctx2:
                auth.sign_up_user("user@company.com", "Secret123!", "Secret123!")
        self.assertNotIn("leaked_value", str(ctx2.exception))
        self.assertIn("status: 418", str(ctx2.exception))


if __name__ == "__main__":
    unittest.main()
