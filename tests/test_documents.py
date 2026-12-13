"""Unit tests for authenticated workspace Storage and document metadata service (Task 8 Phase 2)."""

import gc
import hashlib
import io
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from chromadb.api.client import SharedSystemClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from postgrest.exceptions import APIError
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from storage3.exceptions import StorageApiError

from src import auth, documents, rag_chain, vector_store

ALICE_USER_ID = "00000000-0000-4000-8000-000000000001"
BOB_USER_ID = "00000000-0000-4000-8000-000000000002"
ALICE_WS_ID = "11111111-1111-4111-8111-111111111111"
BOB_WS_ID = "22222222-2222-4222-8222-222222222222"
DOC_ID_1 = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
DOC_ID_2 = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"


class _FakeStorageBucket:
    """In-memory Storage bucket enforcing bucket name, x-upsert, and workspace RLS."""

    def __init__(self, store: "_FakeDocumentBackend", bucket_id: str, client: "_FakeSupabaseClient") -> None:
        self._store = store
        self._bucket_id = bucket_id
        self._client = client

    def upload(self, path: str, file: bytes, file_options: dict | None = None) -> dict:
        return self._store.storage_upload(self._client, self._bucket_id, path, file, file_options)

    def download(self, path: str) -> bytes:
        return self._store.storage_download(self._client, self._bucket_id, path)

    def remove(self, paths: list[str]) -> list[dict]:
        return self._store.storage_remove(self._client, self._bucket_id, paths)

    def list(self, path: str | None = None, options: dict | None = None) -> list[dict]:
        return self._store.storage_list(self._client, self._bucket_id, path, options)


class _FakeStorageProxy:
    def __init__(self, store: "_FakeDocumentBackend", client: "_FakeSupabaseClient") -> None:
        self._store = store
        self._client = client

    def from_(self, bucket_id: str) -> _FakeStorageBucket:
        return _FakeStorageBucket(self._store, bucket_id, self._client)


class _FakeTableQuery:
    def __init__(self, store: "_FakeDocumentBackend", table_name: str, client: "_FakeSupabaseClient") -> None:
        self._store = store
        self._table_name = table_name
        self._client = client
        self._op = "select"
        self._payload: dict | None = None
        self._filters: list[tuple[str, object]] = []
        self._order_col: str | None = None
        self._order_desc = False
        self._limit: int | None = None

    def select(self, *_args, **_kwargs) -> "_FakeTableQuery":
        self._op = "select"
        return self

    def insert(self, payload: dict) -> "_FakeTableQuery":
        self._op = "insert"
        self._payload = dict(payload)
        return self

    def delete(self) -> "_FakeTableQuery":
        self._op = "delete"
        return self

    def eq(self, column: str, value: object) -> "_FakeTableQuery":
        self._filters.append((column, value))
        return self

    def order(self, column: str, *, desc: bool = False) -> "_FakeTableQuery":
        self._order_col = column
        self._order_desc = desc
        return self

    def limit(self, count: int) -> "_FakeTableQuery":
        self._limit = count
        return self

    def execute(self) -> SimpleNamespace:
        return self._store.table_execute(
            client=self._client,
            table_name=self._table_name,
            op=self._op,
            payload=self._payload,
            filters=self._filters,
            order_col=self._order_col,
            order_desc=self._order_desc,
            limit=self._limit,
        )


class _FakeDocumentBackend:
    """In-memory Storage + PostgreSQL simulator enforcing Bearer JWT & workspace RLS."""

    def __init__(self, token_to_user: dict[str, str], memberships: set[tuple[str, str]]) -> None:
        self.token_to_user = token_to_user
        self.memberships = memberships
        self.objects: dict[tuple[str, str], dict] = {}
        self.rows: list[dict] = []
        self.upload_calls: list[dict] = []
        self.download_calls: list[str] = []
        self._seq = 0

    def _next_timestamp(self) -> str:
        self._seq += 1
        return f"2026-12-13T12:00:{self._seq:02d}+00:00"

    def _require_storage_user(self, client: "_FakeSupabaseClient") -> str:
        # Storage uses client.options.headers['Authorization'], NOT postgrest.auth().
        auth_header = str(client.options.headers.get("Authorization") or "")
        if not auth_header.startswith("Bearer "):
            raise StorageApiError("Missing Authorization header", "Unauthorized", 401)
        token = auth_header.removeprefix("Bearer ").strip()
        user_id = self.token_to_user.get(token)
        if not user_id:
            raise StorageApiError("Invalid Compact JWS", "InvalidJWT", 401)
        return user_id

    def _require_postgrest_user(self, client: "_FakeSupabaseClient") -> str:
        user_id = self.token_to_user.get(client.postgrest.access_token)
        if not user_id:
            raise APIError({"code": "PGRST301", "message": "JWT expired"})
        return user_id

    def storage_upload(
        self,
        client: "_FakeSupabaseClient",
        bucket_id: str,
        path: str,
        file_bytes: bytes,
        file_options: dict | None,
    ) -> dict:
        user_id = self._require_storage_user(client)
        opts = dict(file_options or {})
        self.upload_calls.append({"bucket": bucket_id, "path": path, "file_options": opts})

        if bucket_id != documents.DOCUMENT_STORAGE_BUCKET:
            raise StorageApiError("Bucket not found", "NotFound", 404)
        ws_id = path.split("/", 1)[0]
        if (ws_id, user_id) not in self.memberships:
            raise StorageApiError("new row violates row-level security policy", "Unauthorized", 403)
        if str(opts.get("upsert", "")).lower() == "true" or str(opts.get("x-upsert", "")).lower() == "true":
            raise StorageApiError("UPDATE policy missing for upsert", "Unauthorized", 403)
        if (bucket_id, path) in self.objects:
            raise StorageApiError("The resource already exists", "Duplicate", 409)

        self.objects[(bucket_id, path)] = {
            "bytes": bytes(file_bytes),
            "owner_id": user_id,
            "content_type": opts.get("content-type"),
        }
        return {"Key": f"{bucket_id}/{path}"}

    def storage_download(self, client: "_FakeSupabaseClient", bucket_id: str, path: str) -> bytes:
        user_id = self._require_storage_user(client)
        ws_id = path.split("/", 1)[0]
        if (ws_id, user_id) not in self.memberships:
            raise StorageApiError("Unauthorized", "Unauthorized", 403)
        self.download_calls.append(path)
        record = self.objects.get((bucket_id, path))
        if record is None:
            raise StorageApiError("Object not found", "NoSuchKey", 404)
        return bytes(record["bytes"])

    def storage_remove(self, client: "_FakeSupabaseClient", bucket_id: str, paths: list[str]) -> list[dict]:
        user_id = self._require_storage_user(client)
        removed = []
        for path in paths:
            ws_id = path.split("/", 1)[0]
            if (ws_id, user_id) not in self.memberships:
                raise StorageApiError("Unauthorized", "Unauthorized", 403)
            if self.objects.pop((bucket_id, path), None) is not None:
                removed.append({"name": path})
        return removed

    def storage_list(
        self,
        client: "_FakeSupabaseClient",
        bucket_id: str,
        path: str | None = None,
        _options: dict | None = None,
    ) -> list[dict]:
        user_id = self._require_storage_user(client)
        prefix = str(path or "").strip("/")
        if not prefix:
            return []
        ws_id = prefix.split("/", 1)[0]
        if (ws_id, user_id) not in self.memberships:
            raise StorageApiError("Unauthorized", "Unauthorized", 403)

        entries: dict[str, dict] = {}
        full_prefix = f"{prefix}/"
        for (obj_bucket, obj_path), meta in self.objects.items():
            if obj_bucket != bucket_id or not obj_path.startswith(full_prefix):
                continue
            remainder = obj_path[len(full_prefix) :]
            if "/" in remainder:
                folder_name = remainder.split("/", 1)[0]
                entries.setdefault(folder_name, {"name": folder_name, "id": None, "metadata": None})
            else:
                entries[remainder] = {
                    "name": remainder,
                    "id": f"obj-{obj_path}",
                    "metadata": {"mimetype": meta.get("content_type")},
                }
        return list(entries.values())

    def table_execute(
        self,
        *,
        client: "_FakeSupabaseClient",
        table_name: str,
        op: str,
        payload: dict | None,
        filters: list[tuple[str, object]],
        order_col: str | None,
        order_desc: bool,
        limit: int | None,
    ) -> SimpleNamespace:
        user_id = self._require_postgrest_user(client)
        if table_name == "workspace_members" and op == "select":
            member_rows = [
                {
                    "workspace_id": ws_id,
                    "user_id": uid,
                    "role": "owner",
                    "created_at": "2026-12-12T00:00:00+00:00",
                }
                for (ws_id, uid) in sorted(self.memberships)
                if uid == user_id
                and all(
                    {"workspace_id": ws_id, "user_id": uid}.get(col) == val
                    for col, val in filters
                )
            ]
            if limit is not None:
                member_rows = member_rows[:limit]
            return SimpleNamespace(data=member_rows)

        if table_name == "workspaces" and op == "select":
            ws_rows = [
                {
                    "id": ws_id,
                    "name": "Default Workspace",
                    "owner_user_id": uid,
                    "created_at": "2026-12-12T00:00:00+00:00",
                }
                for (ws_id, uid) in sorted(self.memberships)
                if uid == user_id
                and all(
                    {"id": ws_id, "owner_user_id": uid}.get(col) == val
                    for col, val in filters
                )
            ]
            if limit is not None:
                ws_rows = ws_rows[:limit]
            return SimpleNamespace(data=ws_rows)

        if table_name != "workspace_documents":
            raise AssertionError(f"Unexpected table {table_name}")
        if op == "insert":
            assert payload is not None
            ws_id = str(payload.get("workspace_id") or "")
            if payload.get("uploaded_by") != user_id or (ws_id, user_id) not in self.memberships:
                raise APIError({"code": "42501", "message": "new row violates row-level security policy"})
            for existing in self.rows:
                if existing["workspace_id"] == ws_id and existing["sha256_hash"] == payload["sha256_hash"]:
                    raise APIError({"code": "23505", "message": "duplicate key value violates unique constraint"})
                if existing["storage_path"] == payload["storage_path"]:
                    raise APIError({"code": "23505", "message": "duplicate key value violates unique constraint"})
            saved = {**payload, "created_at": self._next_timestamp()}
            self.rows.append(saved)
            return SimpleNamespace(data=[dict(saved)])

        if op == "select":
            matched = [
                dict(row)
                for row in self.rows
                if (row["workspace_id"], user_id) in self.memberships
                and all(row.get(col) == val for col, val in filters)
            ]
            if order_col:
                matched.sort(key=lambda r: str(r.get(order_col) or ""), reverse=order_desc)
            if limit is not None:
                matched = matched[:limit]
            return SimpleNamespace(data=matched)

        if op == "delete":
            kept = []
            deleted = []
            for row in self.rows:
                if (row["workspace_id"], user_id) in self.memberships and all(
                    row.get(col) == val for col, val in filters
                ):
                    deleted.append(dict(row))
                else:
                    kept.append(row)
            self.rows = kept
            return SimpleNamespace(data=deleted)

        raise AssertionError(f"Unexpected op {op}")


class _FakePostgrest:
    def __init__(self) -> None:
        self.access_token = ""

    def auth(self, token: str) -> "_FakePostgrest":
        self.access_token = token
        return self


class _FakeSupabaseClient:
    def __init__(self, backend: _FakeDocumentBackend) -> None:
        self._backend = backend
        self.options = SimpleNamespace(headers={"Authorization": "Bearer sb_publishable_anon"})
        self.postgrest = _FakePostgrest()
        self.storage = _FakeStorageProxy(backend, self)
        self.auth = MagicMock()
        self.auth.get_user.side_effect = lambda jwt: SimpleNamespace(
            user=SimpleNamespace(
                id=backend.token_to_user[jwt],
                email=f"{backend.token_to_user[jwt]}@company.com",
            )
        )

    def table(self, table_name: str) -> _FakeTableQuery:
        return _FakeTableQuery(self._backend, table_name, self)


class TestWorkspaceDocumentsService(unittest.TestCase):
    """Verify Storage client auth headers, CRUD, isolation, validation, and safe errors."""

    def setUp(self) -> None:
        self.backend = _FakeDocumentBackend(
            token_to_user={
                "jwt_alice": ALICE_USER_ID,
                "jwt_bob": BOB_USER_ID,
            },
            memberships={
                (ALICE_WS_ID, ALICE_USER_ID),
                (BOB_WS_ID, BOB_USER_ID),
            },
        )
        self.alice_session = {
            "access_token": "jwt_alice",
            "refresh_token": "ref_alice",
            "user": {"id": ALICE_USER_ID, "email": "alice@company.com"},
        }
        self.bob_session = {
            "access_token": "jwt_bob",
            "refresh_token": "ref_bob",
            "user": {"id": BOB_USER_ID, "email": "bob@company.com"},
        }
        self.created_clients: list[_FakeSupabaseClient] = []

    def _client_factory(self) -> _FakeSupabaseClient:
        client = _FakeSupabaseClient(self.backend)
        self.created_clients.append(client)
        return client

    def test_authenticated_storage_client_sets_bearer_headers_without_service_role(self) -> None:
        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "https://demo.supabase.co",
                "SUPABASE_KEY": "sb_publishable_demo_key",
            },
            clear=False,
        ):
            client_a = auth.create_authenticated_client(self.alice_session)
            client_b = auth.create_authenticated_client(self.bob_session)

        self.assertIsNot(client_a, client_b)
        self.assertEqual(client_a.options.headers["Authorization"], "Bearer jwt_alice")
        self.assertEqual(client_a.storage.session.headers["Authorization"], "Bearer jwt_alice")
        self.assertEqual(client_a.postgrest.session.headers["Authorization"], "Bearer jwt_alice")
        self.assertEqual(client_b.storage.session.headers["Authorization"], "Bearer jwt_bob")
        self.assertNotIn("service_role", str(client_a.options.headers).lower())

    def test_storage_upload_download_delete_and_path_sanitization(self) -> None:
        sample_pdf = b"%PDF-1.4\nVPN troubleshooting steps."
        expected_hash = hashlib.sha256(sample_pdf).hexdigest()

        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            uploaded = documents.upload_document_bytes(
                self.alice_session,
                ALICE_WS_ID,
                "My VPN Guide (2026).pdf",
                sample_pdf,
                document_id=DOC_ID_1,
            )
            downloaded = documents.download_document_bytes(
                self.alice_session,
                ALICE_WS_ID,
                uploaded["storage_path"],
            )
            removed = documents.delete_storage_object(
                self.alice_session,
                ALICE_WS_ID,
                uploaded["storage_path"],
            )

        self.assertEqual(
            uploaded["storage_path"],
            f"{ALICE_WS_ID}/{DOC_ID_1}/My_VPN_Guide_2026.pdf",
        )
        self.assertEqual(uploaded["storage_bucket"], "workspace-documents")
        self.assertEqual(uploaded["filename"], "My VPN Guide (2026).pdf")
        self.assertEqual(uploaded["file_type"], "pdf")
        self.assertEqual(uploaded["file_size_bytes"], len(sample_pdf))
        self.assertEqual(uploaded["sha256_hash"], expected_hash)
        self.assertEqual(self.backend.upload_calls[0]["file_options"]["content-type"], "application/pdf")
        self.assertEqual(self.backend.upload_calls[0]["file_options"]["x-upsert"], "false")
        self.assertNotIn("upsert", self.backend.upload_calls[0]["file_options"])
        self.assertEqual(downloaded, sample_pdf)
        self.assertEqual(removed["storage_path"], uploaded["storage_path"])
        self.assertEqual(self.backend.objects, {})
        self.assertEqual(self.created_clients[0].options.headers["Authorization"], "Bearer jwt_alice")

    def test_metadata_insert_read_delete_and_cross_workspace_isolation(self) -> None:
        txt_bytes = b"Reset corporate SSO password at https://sso.company.com"
        sha256_hex = documents.compute_sha256(txt_bytes)
        storage_path = documents.build_storage_path(ALICE_WS_ID, DOC_ID_1, "sso_reset.txt")

        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            saved = documents.insert_document_metadata(
                {"access_token": "jwt_alice"},  # Resolves user_id via client.auth.get_user
                workspace_id=ALICE_WS_ID,
                document_id=DOC_ID_1,
                filename="sso_reset.txt",
                file_type="txt",
                file_size_bytes=len(txt_bytes),
                sha256_hash=sha256_hex,
                storage_path=storage_path,
                chunk_count=3,
            )
            listed = documents.list_document_metadata(self.alice_session, ALICE_WS_ID)
            fetched = documents.get_document_metadata(self.alice_session, ALICE_WS_ID, DOC_ID_1)
            by_hash = documents.get_document_by_hash(self.alice_session, ALICE_WS_ID, sha256_hex)

            # Bob cannot access Alice's workspace metadata or insert into Alice's workspace.
            self.assertEqual(documents.list_document_metadata(self.bob_session, ALICE_WS_ID), [])
            self.assertIsNone(documents.get_document_metadata(self.bob_session, ALICE_WS_ID, DOC_ID_1))
            with self.assertRaises(RuntimeError):
                documents.insert_document_metadata(
                    self.bob_session,
                    workspace_id=ALICE_WS_ID,
                    document_id=DOC_ID_2,
                    filename="rogue.txt",
                    file_type="txt",
                    file_size_bytes=10,
                    sha256_hash=sha256_hex,
                    storage_path=documents.build_storage_path(ALICE_WS_ID, DOC_ID_2, "rogue.txt"),
                )

            deleted = documents.delete_document_metadata(self.alice_session, ALICE_WS_ID, DOC_ID_1)
            self.assertEqual(documents.list_document_metadata(self.alice_session, ALICE_WS_ID), [])

        expected_keys = {
            "id",
            "workspace_id",
            "uploaded_by",
            "filename",
            "file_type",
            "file_size_bytes",
            "sha256_hash",
            "storage_bucket",
            "storage_path",
            "chunk_count",
            "created_at",
        }
        self.assertEqual(set(saved.keys()), expected_keys)
        self.assertEqual(saved["uploaded_by"], ALICE_USER_ID)
        self.assertEqual(saved["chunk_count"], 3)
        self.assertEqual(len(listed), 1)
        self.assertEqual(fetched["id"], DOC_ID_1)
        self.assertEqual(by_hash["sha256_hash"], sha256_hex)
        self.assertEqual(deleted["id"], DOC_ID_1)

        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            with self.assertRaises(ValueError):
                documents.delete_document_metadata(self.alice_session, ALICE_WS_ID, DOC_ID_1)

    def test_duplicate_document_handling_and_metadata_rollback(self) -> None:
        pdf_bytes = b"%PDF-1.4\nShared IT policy content."

        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            first = documents.upload_workspace_document(
                self.alice_session,
                ALICE_WS_ID,
                "policy.pdf",
                pdf_bytes,
                document_id=DOC_ID_1,
                chunk_count=4,
            )

            # Duplicate content in the same workspace is rejected before Storage upload.
            upload_count_before = len(self.backend.upload_calls)
            with self.assertRaises(documents.DuplicateDocumentError):
                documents.upload_workspace_document(
                    self.alice_session,
                    ALICE_WS_ID,
                    "policy_copy.pdf",
                    pdf_bytes,
                )
            self.assertEqual(len(self.backend.upload_calls), upload_count_before)

            # Same document content is allowed in a separate workspace.
            bob_copy = documents.upload_workspace_document(
                self.bob_session,
                BOB_WS_ID,
                "policy.pdf",
                pdf_bytes,
                document_id=DOC_ID_2,
            )

        self.assertEqual(first["workspace_id"], ALICE_WS_ID)
        self.assertEqual(bob_copy["workspace_id"], BOB_WS_ID)
        self.assertEqual(len(self.backend.objects), 2)

        # Simulate concurrent 23505 metadata collision after Storage upload succeeds:
        # upload_workspace_document must delete the newly uploaded orphaned Storage object.
        race_pdf = b"%PDF-1.4\nConcurrent duplicate upload."
        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory), patch(
            "src.documents.get_document_by_hash",
            return_value=None,
        ), patch(
            "src.documents.insert_document_metadata",
            side_effect=documents.DuplicateDocumentError("duplicate"),
        ):
            with self.assertRaises(documents.DuplicateDocumentError):
                documents.upload_workspace_document(
                    self.alice_session,
                    ALICE_WS_ID,
                    "concurrent.pdf",
                    race_pdf,
                )

        race_paths = [
            path for (_bucket, path) in self.backend.objects if "concurrent.pdf" in path
        ]
        self.assertEqual(race_paths, [])

        # Generic metadata insert failure also removes uploaded blob, and cleanup errors do not mask it.
        fail_pdf = b"%PDF-1.4\nMetadata failure rollback."
        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory), patch(
            "src.documents.get_document_by_hash",
            return_value=None,
        ), patch(
            "src.documents.insert_document_metadata",
            side_effect=auth.SessionExpiredError("expired"),
        ), patch(
            "src.documents.delete_storage_object",
            side_effect=RuntimeError("cleanup failed"),
        ) as mock_cleanup:
            with self.assertRaises(auth.SessionExpiredError) as fail_ctx:
                documents.upload_workspace_document(
                    self.alice_session,
                    ALICE_WS_ID,
                    "rollback.pdf",
                    fail_pdf,
                    document_id=DOC_ID_1,
                )
        mock_cleanup.assert_called_once()
        self.assertEqual(
            fail_ctx.exception.orphan_storage_object["storage_path"],
            f"{ALICE_WS_ID}/{DOC_ID_1}/rollback.pdf",
        )

        # Recoverable JWT expiry: expired token would fail Storage 401, but refresh succeeds ->
        # orphaned blob deleted via refreshed user JWT, and original SessionExpiredError preserved.
        expiring_session = {
            "access_token": "jwt_alice_expired",
            "refresh_token": "ref_alice_valid",
            "user": {"id": ALICE_USER_ID, "email": "alice@company.com"},
        }
        refresh_pdf = b"%PDF-1.4\nRefreshed rollback content."

        def _client_with_expiry_and_refresh() -> _FakeSupabaseClient:
            c = self._client_factory()
            c.auth.get_user.side_effect = lambda jwt: (
                SimpleNamespace(user=SimpleNamespace(id=ALICE_USER_ID, email="alice@company.com"))
                if jwt == "jwt_alice"
                else (_ for _ in ()).throw(RuntimeError("JWT expired"))
            )
            c.auth.refresh_session.return_value = SimpleNamespace(
                user=SimpleNamespace(id=ALICE_USER_ID, email="alice@company.com"),
                session=SimpleNamespace(
                    access_token="jwt_alice",
                    refresh_token="ref_alice_next",
                    expires_at=9999999999,
                    user=SimpleNamespace(id=ALICE_USER_ID, email="alice@company.com"),
                ),
            )
            return c

        # Seed Storage object uploaded just before the token expired.
        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            seed_upload = documents.upload_document_bytes(
                self.alice_session,
                ALICE_WS_ID,
                "recoverable.pdf",
                refresh_pdf,
                document_id=DOC_ID_2,
            )

        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "https://demo.supabase.co",
                "SUPABASE_KEY": "sb_publishable_demo_key",
            },
            clear=False,
        ), patch(
            "src.supabase_client.create_supabase_client",
            side_effect=_client_with_expiry_and_refresh,
        ), patch(
            "src.documents.get_document_by_hash",
            return_value=None,
        ), patch(
            "src.documents.upload_document_bytes",
            return_value=seed_upload,
        ), patch(
            "src.documents.insert_document_metadata",
            side_effect=auth.SessionExpiredError("Your session has expired."),
        ):
            with self.assertRaises(auth.SessionExpiredError) as rec_ctx:
                documents.upload_workspace_document(
                    expiring_session,
                    ALICE_WS_ID,
                    "recoverable.pdf",
                    refresh_pdf,
                    document_id=DOC_ID_2,
                )
        self.assertIsNone(getattr(rec_ctx.exception, "orphan_storage_object", None))
        self.assertNotIn(
            (documents.DOCUMENT_STORAGE_BUCKET, f"{ALICE_WS_ID}/{DOC_ID_2}/recoverable.pdf"),
            self.backend.objects,
        )

        # Unrecoverable expired JWT during metadata insert: original SessionExpiredError preserved
        # and orphan descriptor enables safe reconciliation after user re-authenticates.
        unrecoverable_pdf = b"%PDF-1.4\nOrphaned until re-login."
        no_refresh_session = {
            "access_token": "jwt_alice",
            "user": {"id": ALICE_USER_ID, "email": "alice@company.com"},
        }
        token_expired_after_upload = {"expired": False}

        def _expire_after_upload() -> _FakeSupabaseClient:
            c = _FakeSupabaseClient(self.backend)
            orig_upload = c.storage.from_

            def _wrapped_from(bucket_id: str):
                bucket = orig_upload(bucket_id)
                orig_up = bucket.upload
                orig_rm = bucket.remove

                def _upload(*args, **kwargs):
                    res = orig_up(*args, **kwargs)
                    token_expired_after_upload["expired"] = True
                    return res

                def _remove(*args, **kwargs):
                    if token_expired_after_upload["expired"]:
                        raise StorageApiError("JWT expired", "InvalidJWT", 401)
                    return orig_rm(*args, **kwargs)

                bucket.upload = _upload
                bucket.remove = _remove
                return bucket

            c.storage.from_ = _wrapped_from
            orig_table = c.table

            def _table(name: str):
                q = orig_table(name)
                orig_exec = q.execute

                def _exec():
                    if token_expired_after_upload["expired"] and q._op == "insert":
                        raise APIError({"code": "PGRST301", "message": "JWT expired"})
                    return orig_exec()

                q.execute = _exec
                return q

            c.table = _table
            return c

        orphan_doc_id = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
        with patch("src.supabase_client.create_supabase_client", side_effect=_expire_after_upload):
            with self.assertRaises(auth.SessionExpiredError) as orphan_ctx:
                documents.upload_workspace_document(
                    no_refresh_session,
                    ALICE_WS_ID,
                    "orphan_pending.pdf",
                    unrecoverable_pdf,
                    document_id=orphan_doc_id,
                )

        orphan_record = getattr(orphan_ctx.exception, "orphan_storage_object", None)
        self.assertIsNotNone(orphan_record)
        self.assertEqual(
            orphan_record["storage_path"],
            f"{ALICE_WS_ID}/{orphan_doc_id}/orphan_pending.pdf",
        )
        self.assertIn(
            (documents.DOCUMENT_STORAGE_BUCKET, orphan_record["storage_path"]),
            self.backend.objects,
        )

        # Reconciliation with a fresh session deletes the orphaned blob safely,
        # and refuses to delete an object whose metadata row actually exists.
        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            in_use_res = documents.reconcile_orphaned_storage_object(
                self.alice_session,
                {
                    "id": DOC_ID_1,
                    "workspace_id": ALICE_WS_ID,
                    "storage_path": first["storage_path"],
                    "sha256_hash": first["sha256_hash"],
                },
            )
            self.assertEqual(in_use_res, {
                "reconciled": False,
                "status": "in_use",
                "storage_bucket": documents.DOCUMENT_STORAGE_BUCKET,
                "storage_path": first["storage_path"],
            })

            cleaned_res = documents.reconcile_orphaned_storage_object(
                self.alice_session,
                orphan_record,
            )
            self.assertEqual(cleaned_res["reconciled"], True)
            self.assertEqual(cleaned_res["status"], "deleted")
            self.assertNotIn(
                (documents.DOCUMENT_STORAGE_BUCKET, orphan_record["storage_path"]),
                self.backend.objects,
            )

    def test_delete_workspace_document_handles_missing_blob_and_rejects_missing_row(self) -> None:
        txt_bytes = b"Delete workflow sample."
        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            saved = documents.upload_workspace_document(
                self.alice_session,
                ALICE_WS_ID,
                "cleanup.txt",
                txt_bytes,
                document_id=DOC_ID_1,
            )
            deleted = documents.delete_workspace_document(self.alice_session, ALICE_WS_ID, DOC_ID_1)
            self.assertEqual(deleted["id"], saved["id"])
            self.assertEqual(self.backend.objects, {})
            self.assertEqual(self.backend.rows, [])

            # Complete delete retry sequence:
            # a) Storage deletion succeeds, b) Metadata deletion fails,
            # c) Retry delete, d) Missing Storage object tolerated & metadata deleted.
            fail_once = {"triggered": False}
            saved_retry = documents.upload_workspace_document(
                self.alice_session,
                ALICE_WS_ID,
                "retry_doc.txt",
                txt_bytes,
                document_id=DOC_ID_2,
            )

            def _client_with_one_metadata_delete_failure() -> _FakeSupabaseClient:
                c = self._client_factory()
                orig_table = c.table

                def _table(name: str):
                    q = orig_table(name)
                    orig_exec = q.execute

                    def _exec():
                        if q._op == "delete" and not fail_once["triggered"]:
                            fail_once["triggered"] = True
                            raise RuntimeError("Transient database connection failure")
                        return orig_exec()

                    q.execute = _exec
                    return q

                c.table = _table
                return c

            with patch(
                "src.supabase_client.create_supabase_client",
                side_effect=_client_with_one_metadata_delete_failure,
            ):
                # (a) Storage removed, (b) Metadata delete fails; metadata remains queryable.
                with self.assertRaises(RuntimeError):
                    documents.delete_workspace_document(self.alice_session, ALICE_WS_ID, DOC_ID_2)

                self.assertNotIn(
                    (documents.DOCUMENT_STORAGE_BUCKET, saved_retry["storage_path"]),
                    self.backend.objects,
                )
                remaining_meta = documents.get_document_metadata(
                    self.alice_session, ALICE_WS_ID, DOC_ID_2
                )
                self.assertIsNotNone(remaining_meta)

                # (c) Retry succeeds cleanly when Storage remove returns [] for already-removed blob.
                retried = documents.delete_workspace_document(
                    self.alice_session, ALICE_WS_ID, DOC_ID_2
                )
                self.assertEqual(retried["id"], DOC_ID_2)
                self.assertEqual(self.backend.rows, [])

            # Also verify retry tolerates explicit 404/NoSuchKey from Storage remove().
            saved_404 = documents.upload_workspace_document(
                self.alice_session,
                ALICE_WS_ID,
                "retry_404.txt",
                txt_bytes,
                document_id=DOC_ID_2,
            )
            self.backend.objects.clear()
            with patch(
                "src.documents.delete_storage_object",
                side_effect=documents.DocumentNotFoundError("not found"),
            ):
                deleted_404 = documents.delete_workspace_document(
                    self.alice_session, ALICE_WS_ID, DOC_ID_2
                )
            self.assertEqual(deleted_404["id"], saved_404["id"])
            self.assertEqual(self.backend.rows, [])

            with self.assertRaises(ValueError):
                documents.delete_workspace_document(self.alice_session, ALICE_WS_ID, DOC_ID_1)

    def test_validation_rejects_bad_ids_filenames_types_paths_and_oversized_files(self) -> None:
        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            with self.assertRaises(ValueError):
                documents.upload_document_bytes(self.alice_session, "not-a-uuid", "doc.pdf", b"%PDF")
            with self.assertRaises(ValueError):
                documents.upload_document_bytes(
                    self.alice_session, ALICE_WS_ID, "doc.pdf", b"%PDF", document_id="bad-doc-id"
                )
            with self.assertRaises(ValueError):
                documents.upload_document_bytes(self.alice_session, ALICE_WS_ID, "malware.exe", b"abc")
            with self.assertRaises(ValueError):
                documents.upload_document_bytes(self.alice_session, ALICE_WS_ID, "../secret.pdf", b"abc")
            with self.assertRaises(ValueError):
                documents.upload_document_bytes(self.alice_session, ALICE_WS_ID, "empty.txt", b"")
            with self.assertRaises(ValueError):
                documents.upload_document_bytes(
                    self.alice_session, ALICE_WS_ID, "too_big.txt", b"abcdef", max_bytes=5
                )

            oversized = b"x" * (documents.MAX_STORAGE_DOCUMENT_BYTES + 1)
            with self.assertRaises(ValueError):
                documents.upload_document_bytes(
                    self.alice_session,
                    ALICE_WS_ID,
                    "over_50mb.pdf",
                    oversized,
                    max_bytes=documents.MAX_STORAGE_DOCUMENT_BYTES * 2,
                )

            with self.assertRaises(ValueError):
                documents.download_document_bytes(
                    self.alice_session, ALICE_WS_ID, f"{ALICE_WS_ID}/{DOC_ID_1}/evil%2f.pdf"
                )
            with self.assertRaises(PermissionError):
                documents.download_document_bytes(
                    self.bob_session, BOB_WS_ID, f"{ALICE_WS_ID}/{DOC_ID_1}/secret.pdf"
                )
            with self.assertRaises(ValueError):
                documents.insert_document_metadata(
                    self.alice_session,
                    workspace_id=ALICE_WS_ID,
                    document_id=DOC_ID_1,
                    filename="notes.txt",
                    file_type="pdf",  # Mismatch with .txt extension
                    file_size_bytes=12,
                    sha256_hash="a" * 64,
                    storage_path=f"{ALICE_WS_ID}/{DOC_ID_1}/notes.txt",
                )
            with self.assertRaises(PermissionError):
                documents.insert_document_metadata(
                    self.alice_session,
                    workspace_id=ALICE_WS_ID,
                    document_id=DOC_ID_1,
                    filename="notes.txt",
                    file_type="txt",
                    file_size_bytes=12,
                    sha256_hash="a" * 64,
                    storage_path=f"{ALICE_WS_ID}/{DOC_ID_1}/notes.txt",
                    uploaded_by=BOB_USER_ID,
                )

    def test_auth_expiry_and_sanitized_storage_and_database_errors(self) -> None:
        for bad_session in (None, {}, {"access_token": "   "}):
            with self.assertRaises(PermissionError):
                documents.upload_document_bytes(bad_session, ALICE_WS_ID, "a.txt", b"hello")
            with self.assertRaises(PermissionError):
                documents.list_document_metadata(bad_session, ALICE_WS_ID)

        # Expired JWT via StorageApiError maps to SessionExpiredError without leaking token.
        storage_exp_client = MagicMock()
        storage_exp_client.postgrest = MagicMock()
        storage_exp_client.options = SimpleNamespace(headers={})
        storage_exp_client.storage.from_.return_value.download.side_effect = StorageApiError(
            "Invalid Compact JWS Bearer jwt_secret_leak",
            "InvalidJWT",
            400,
        )
        with patch("src.supabase_client.create_supabase_client", return_value=storage_exp_client):
            with self.assertRaises(auth.SessionExpiredError) as exp_ctx:
                documents.download_document_bytes(
                    self.alice_session,
                    ALICE_WS_ID,
                    f"{ALICE_WS_ID}/{DOC_ID_1}/doc.pdf",
                )
        self.assertNotIn("jwt_secret_leak", str(exp_ctx.exception))

        # RLS / forbidden Storage error stays RuntimeError (not SessionExpiredError) and redacts secrets.
        storage_rls_client = MagicMock()
        storage_rls_client.postgrest = MagicMock()
        storage_rls_client.options = SimpleNamespace(headers={})
        storage_rls_client.storage.from_.return_value.upload.side_effect = StorageApiError(
            "new row violates row-level security for C:/secret/path jwt_secret_leak",
            "Unauthorized",
            403,
        )
        with patch("src.supabase_client.create_supabase_client", return_value=storage_rls_client):
            with self.assertRaises(RuntimeError) as rls_ctx:
                documents.upload_document_bytes(self.alice_session, ALICE_WS_ID, "doc.txt", b"hello")
        self.assertNotIsInstance(rls_ctx.exception, auth.SessionExpiredError)
        self.assertIn("permission", str(rls_ctx.exception).lower())
        self.assertNotIn("jwt_secret_leak", str(rls_ctx.exception))
        self.assertNotIn("C:/secret/path", str(rls_ctx.exception))

        # PostgREST PGRST301 JWT expiry maps to SessionExpiredError.
        db_exp_client = MagicMock()
        db_exp_client.postgrest = MagicMock()
        db_exp_client.options = SimpleNamespace(headers={})
        db_exp_client.table.return_value.select.return_value.eq.return_value.order.return_value.execute.side_effect = APIError(
            {"code": "PGRST301", "message": "JWT expired token=eyJ_raw_leak"}
        )
        with patch("src.supabase_client.create_supabase_client", return_value=db_exp_client):
            with self.assertRaises(auth.SessionExpiredError) as db_ctx:
                documents.list_document_metadata(self.alice_session, ALICE_WS_ID)
        self.assertNotIn("eyJ_raw_leak", str(db_ctx.exception))

        # Network failures map safely.
        net_fail_client = MagicMock()
        net_fail_client.postgrest = MagicMock()
        net_fail_client.options = SimpleNamespace(headers={})
        net_fail_client.storage.from_.return_value.remove.side_effect = RuntimeError(
            "Connection timed out at https://internal.supabase.co"
        )
        with patch("src.supabase_client.create_supabase_client", return_value=net_fail_client):
            with self.assertRaises(RuntimeError) as net_ctx:
                documents.delete_storage_object(
                    self.alice_session,
                    ALICE_WS_ID,
                    f"{ALICE_WS_ID}/{DOC_ID_1}/doc.pdf",
                )
        self.assertNotIn("internal.supabase.co", str(net_ctx.exception))

        # 404 / 413 Storage errors map safely to user-facing errors without leaking raw details.
        not_found_client = MagicMock()
        not_found_client.postgrest = MagicMock()
        not_found_client.options = SimpleNamespace(headers={})
        not_found_client.storage.from_.return_value.download.side_effect = StorageApiError(
            "Object not found at internal/bucket/path", "NoSuchKey", 404
        )
        with patch("src.supabase_client.create_supabase_client", return_value=not_found_client):
            with self.assertRaises(documents.DocumentNotFoundError) as nf_ctx:
                documents.download_document_bytes(
                    self.alice_session,
                    ALICE_WS_ID,
                    f"{ALICE_WS_ID}/{DOC_ID_1}/missing.pdf",
                )
        self.assertNotIn("internal/bucket/path", str(nf_ctx.exception))

        too_large_client = MagicMock()
        too_large_client.postgrest = MagicMock()
        too_large_client.options = SimpleNamespace(headers={})
        too_large_client.storage.from_.return_value.upload.side_effect = StorageApiError(
            "The object exceeded the maximum allowed size", "PayloadTooLarge", 413
        )
        with patch("src.supabase_client.create_supabase_client", return_value=too_large_client):
            with self.assertRaises(RuntimeError) as size_ctx:
                documents.upload_document_bytes(self.alice_session, ALICE_WS_ID, "big.pdf", b"%PDF")
        self.assertIn("50 mb", str(size_ctx.exception).lower())

        # Invalid API key 401 and 429 rate-limit do NOT map to SessionExpiredError.
        bad_key_storage_client = MagicMock()
        bad_key_storage_client.postgrest = MagicMock()
        bad_key_storage_client.options = SimpleNamespace(headers={})
        bad_key_storage_client.storage.from_.return_value.upload.side_effect = StorageApiError(
            "Invalid API key sb_publishable_secret", "Unauthorized", 401
        )
        with patch("src.supabase_client.create_supabase_client", return_value=bad_key_storage_client):
            with self.assertRaises(RuntimeError) as bad_key_ctx:
                documents.upload_document_bytes(self.alice_session, ALICE_WS_ID, "doc.txt", b"hello")
        self.assertNotIsInstance(bad_key_ctx.exception, auth.SessionExpiredError)
        self.assertIn("supabase_key", str(bad_key_ctx.exception).lower())
        self.assertNotIn("sb_publishable_secret", str(bad_key_ctx.exception))

        rate_limit_client = MagicMock()
        rate_limit_client.postgrest = MagicMock()
        rate_limit_client.options = SimpleNamespace(headers={})
        rate_limit_client.table.return_value.select.return_value.eq.return_value.order.return_value.execute.side_effect = APIError(
            {"code": "over_request_rate_limit", "message": "Too many requests", "status": 429}
        )
        with patch("src.supabase_client.create_supabase_client", return_value=rate_limit_client):
            with self.assertRaises(RuntimeError) as rl_ctx:
                documents.list_document_metadata(self.alice_session, ALICE_WS_ID)
        self.assertNotIsInstance(rl_ctx.exception, auth.SessionExpiredError)
        self.assertIn("too many", str(rl_ctx.exception).lower())


class _CountingEmbeddings(Embeddings):
    """Fast deterministic embeddings that count embed_documents calls offline."""

    def __init__(self) -> None:
        self.embed_doc_calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embed_doc_calls += 1
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if ("vpn" in lower or "alpha" in lower or "beta" in lower) else 0.0,
            1.0 if "wifi" in lower or "sso" in lower else 0.0,
            1.0 if "printer" in lower else 0.0,
            1.0 if "password" in lower or "okta" in lower else 0.0,
        ]


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create valid in-memory PDF bytes with extractable text on each page."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)

    for text in page_texts:
        page = writer.add_blank_page(width=400, height=400)
        if text:
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
            )
            stream = DecodedStreamObject()
            safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream.set_data(f"BT /F1 12 Tf 20 350 Td ({safe_text}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)

    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class TestWorkspaceDocumentHydrationAndDeletion(unittest.TestCase):
    """Verify ChromaDB tracking metadata, lazy hydration, isolation, deletion, and concurrency."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.chroma_dir = Path(self.temp_dir.name) / "chroma_db"
        self.embeddings = _CountingEmbeddings()
        self.store = vector_store.get_vector_store(
            persist_directory=self.chroma_dir,
            collection_name="test_hydration_collection",
            embeddings=self.embeddings,
        )
        self.backend = _FakeDocumentBackend(
            token_to_user={
                "jwt_alice": ALICE_USER_ID,
                "jwt_bob": BOB_USER_ID,
            },
            memberships={
                (ALICE_WS_ID, ALICE_USER_ID),
                (BOB_WS_ID, BOB_USER_ID),
            },
        )
        self.alice_session = {
            "access_token": "jwt_alice",
            "refresh_token": "ref_alice",
            "user": {"id": ALICE_USER_ID, "email": "alice@company.com"},
        }
        self.bob_session = {
            "access_token": "jwt_bob",
            "refresh_token": "ref_bob",
            "user": {"id": BOB_USER_ID, "email": "bob@company.com"},
        }

    def tearDown(self) -> None:
        del self.store
        SharedSystemClient.clear_system_cache()
        gc.collect()
        self.temp_dir.cleanup()

    def _client_factory(self) -> _FakeSupabaseClient:
        return _FakeSupabaseClient(self.backend)

    def test_empty_chroma_hydration_pdf_txt_idempotency_and_hash_skip(self) -> None:
        pdf_bytes = _make_pdf_bytes(["Alpha VPN setup on page one via vpn-alpha.company.com."])
        txt_bytes = b"Alpha WiFi requires SSO certificate renewal every 90 days."

        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            doc_pdf = documents.upload_workspace_document(
                self.alice_session,
                ALICE_WS_ID,
                "alpha_vpn.pdf",
                pdf_bytes,
                document_id=DOC_ID_1,
            )
            doc_txt = documents.upload_workspace_document(
                self.alice_session,
                ALICE_WS_ID,
                "alpha_wifi.txt",
                txt_bytes,
                document_id=DOC_ID_2,
            )

            # Local Chroma is initially empty (simulating Cloud restart).
            self.assertEqual(
                vector_store.get_indexed_document_hashes(ALICE_WS_ID, vector_store=self.store),
                {},
            )

            first_report = documents.hydrate_workspace_documents(
                self.alice_session,
                ALICE_WS_ID,
                vector_store=self.store,
            )
            downloads_after_first = len(self.backend.download_calls)
            embeds_after_first = self.embeddings.embed_doc_calls

            # Repeated hydration must skip downloads & re-embedding when hashes match.
            second_report = documents.hydrate_workspace_documents(
                self.alice_session,
                ALICE_WS_ID,
                vector_store=self.store,
            )

        self.assertEqual(first_report["total_documents"], 2)
        self.assertEqual(set(first_report["hydrated_ids"]), {DOC_ID_1, DOC_ID_2})
        self.assertEqual(first_report["already_indexed_ids"], [])
        self.assertEqual(first_report["missing_storage_ids"], [])
        self.assertEqual(first_report["failed_documents"], [])
        self.assertEqual(first_report["indexed_chunks"], 2)
        self.assertEqual(downloads_after_first, 2)
        self.assertEqual(embeds_after_first, 2)

        self.assertEqual(set(second_report["already_indexed_ids"]), {DOC_ID_1, DOC_ID_2})
        self.assertEqual(second_report["hydrated_ids"], [])
        self.assertEqual(second_report["indexed_chunks"], 0)
        self.assertEqual(len(self.backend.download_calls), downloads_after_first)
        self.assertEqual(self.embeddings.embed_doc_calls, embeds_after_first)

        # Verify stored Chroma metadata fields and zero duplicate chunks.
        raw_rows = self.store.get(where={"workspace_id": ALICE_WS_ID}, include=["metadatas"])
        self.assertEqual(len(raw_rows["ids"]), 2)
        meta_by_doc = {m["document_id"]: m for m in raw_rows["metadatas"]}
        self.assertEqual(
            meta_by_doc[DOC_ID_1],
            {
                "workspace_id": ALICE_WS_ID,
                "document_id": DOC_ID_1,
                "sha256_hash": doc_pdf["sha256_hash"],
                "source": "alpha_vpn.pdf",
                "page": 1,
                "file_type": "pdf",
            },
        )
        self.assertEqual(
            meta_by_doc[DOC_ID_2],
            {
                "workspace_id": ALICE_WS_ID,
                "document_id": DOC_ID_2,
                "sha256_hash": doc_txt["sha256_hash"],
                "source": "alpha_wifi.txt",
                "file_type": "txt",
            },
        )

        # RAG answer_question retrieves hydrated chunks strictly scoped to ALICE_WS_ID.
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="Connect via vpn-alpha.company.com.")
        qa = rag_chain.answer_question(
            "How do I connect to the Alpha VPN?",
            vector_store=self.store,
            llm=mock_llm,
            workspace_id=ALICE_WS_ID,
            require_workspace=True,
        )
        self.assertIn({"source": "alpha_vpn.pdf", "page": 1, "file_type": "pdf"}, qa["sources"])

    def test_cross_workspace_isolation_legacy_exclusion_and_unauthorized_fail_closed(self) -> None:
        # Plant a legacy untagged chunk that must NEVER leak into any workspace RAG retrieval.
        vector_store.add_documents(
            [Document(page_content="Legacy secret VPN gateway", metadata={"source": "legacy.txt", "file_type": "txt"})],
            vector_store=self.store,
        )

        alice_pdf = _make_pdf_bytes(["Alice confidential VPN gateway is vpn-alice.internal."])
        bob_pdf = _make_pdf_bytes(["Bob confidential VPN gateway is vpn-bob.internal."])

        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            documents.upload_workspace_document(
                self.alice_session, ALICE_WS_ID, "alice_vpn.pdf", alice_pdf, document_id=DOC_ID_1
            )
            documents.upload_workspace_document(
                self.bob_session, BOB_WS_ID, "bob_vpn.pdf", bob_pdf, document_id=DOC_ID_2
            )
            documents.hydrate_workspace_documents(
                self.alice_session, ALICE_WS_ID, vector_store=self.store
            )
            documents.hydrate_workspace_documents(
                self.bob_session, BOB_WS_ID, vector_store=self.store
            )

            # Bob cannot hydrate Alice's workspace.
            with self.assertRaises(PermissionError):
                documents.hydrate_workspace_documents(
                    self.bob_session, ALICE_WS_ID, vector_store=self.store
                )

        alice_chunks = vector_store.similarity_search(
            "VPN gateway", k=10, vector_store=self.store, workspace_id=ALICE_WS_ID, require_workspace=True
        )
        bob_chunks = vector_store.similarity_search(
            "VPN gateway", k=10, vector_store=self.store, workspace_id=BOB_WS_ID, require_workspace=True
        )
        self.assertEqual([c.metadata["source"] for c in alice_chunks], ["alice_vpn.pdf"])
        self.assertEqual([c.metadata["source"] for c in bob_chunks], ["bob_vpn.pdf"])
        self.assertNotIn("Legacy", "\n".join(c.page_content for c in alice_chunks + bob_chunks))

    def test_missing_storage_parse_download_and_partial_index_failures(self) -> None:
        good_txt = b"Good Alpha VPN reset instructions."
        missing_txt = b"Blob will vanish from Storage before hydration."
        corrupt_pdf = b"not a valid binary pdf stream"
        doc_id_3 = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
        doc_id_4 = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"

        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            documents.upload_workspace_document(
                self.alice_session, ALICE_WS_ID, "good.txt", good_txt, document_id=DOC_ID_1
            )
            missing_row = documents.upload_workspace_document(
                self.alice_session, ALICE_WS_ID, "missing.txt", missing_txt, document_id=DOC_ID_2
            )
            documents.upload_workspace_document(
                self.alice_session, ALICE_WS_ID, "corrupt.pdf", corrupt_pdf, document_id=doc_id_3
            )
            documents.upload_workspace_document(
                self.alice_session, ALICE_WS_ID, "dl_fail.txt", b"Transient download failure test.", document_id=doc_id_4
            )

            # Remove Storage object for DOC_ID_2 to simulate dangling DB metadata (404 NoSuchKey).
            self.backend.objects.pop((documents.DOCUMENT_STORAGE_BUCKET, missing_row["storage_path"]))

            orig_download = documents.download_document_bytes

            def _download_with_one_transient_error(session, ws_id, path):
                if "dl_fail.txt" in path:
                    raise RuntimeError("Unable to reach document storage right now.")
                return orig_download(session, ws_id, path)

            with patch("src.documents.download_document_bytes", side_effect=_download_with_one_transient_error):
                report = documents.hydrate_workspace_documents(
                    self.alice_session, ALICE_WS_ID, vector_store=self.store
                )

            self.assertEqual(report["total_documents"], 4)
            self.assertEqual(report["hydrated_ids"], [DOC_ID_1])
            self.assertEqual(report["missing_storage_ids"], [DOC_ID_2])
            self.assertEqual(len(report["failed_documents"]), 3)
            reasons = {item["id"]: item["reason"] for item in report["failed_documents"]}
            self.assertEqual(reasons[DOC_ID_2], "missing_storage")
            self.assertEqual(reasons[doc_id_3], "parse_failed")
            self.assertEqual(reasons[doc_id_4], "download_failed")

            # Only good.txt is indexed; failed documents are NOT marked indexed and retry cleanly.
            self.assertEqual(
                set(vector_store.get_indexed_document_hashes(ALICE_WS_ID, vector_store=self.store).keys()),
                {DOC_ID_1},
            )

            # Now simulate add_documents failure for dl_fail.txt on next attempt ->
            # failed doc must leave zero partial chunks and NOT be marked indexed.
            orig_add = vector_store.add_documents

            def _failing_add(docs, **kwargs):
                if kwargs.get("document_id") == doc_id_4:
                    raise RuntimeError("Chroma write failure")
                return orig_add(docs, **kwargs)

            with patch("src.vector_store.add_documents", side_effect=_failing_add):
                retry_report = documents.hydrate_workspace_documents(
                    self.alice_session, ALICE_WS_ID, vector_store=self.store
                )
            self.assertEqual(retry_report["already_indexed_ids"], [DOC_ID_1])
            self.assertEqual(retry_report["hydrated_ids"], [])
            self.assertEqual(
                set(vector_store.get_indexed_document_hashes(ALICE_WS_ID, vector_store=self.store).keys()),
                {DOC_ID_1},
            )

            # Fixing transient failure allows dl_fail.txt to hydrate cleanly on next pass.
            recovered_report = documents.hydrate_workspace_documents(
                self.alice_session, ALICE_WS_ID, vector_store=self.store
            )
            self.assertEqual(recovered_report["hydrated_ids"], [doc_id_4])
            self.assertEqual(recovered_report["already_indexed_ids"], [DOC_ID_1])
            self.assertEqual(
                set(vector_store.get_indexed_document_hashes(ALICE_WS_ID, vector_store=self.store).keys()),
                {DOC_ID_1, doc_id_4},
            )

            # SessionExpiredError must fail closed immediately rather than being swallowed per document.
            expired_row_id = "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"
            documents.upload_workspace_document(
                self.alice_session, ALICE_WS_ID, "exp.txt", b"Triggers session expiry.", document_id=expired_row_id
            )
            with patch(
                "src.documents.download_document_bytes",
                side_effect=auth.SessionExpiredError("expired"),
            ):
                with self.assertRaises(auth.SessionExpiredError):
                    documents.hydrate_workspace_documents(
                        self.alice_session, ALICE_WS_ID, vector_store=self.store
                    )

    def test_hash_mismatch_refreshes_chunks_and_orphan_reconciliation(self) -> None:
        fresh_txt = b"Updated VPN gateway is vpn-v2.company.com."
        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            saved = documents.upload_workspace_document(
                self.alice_session, ALICE_WS_ID, "vpn_v2.txt", fresh_txt, document_id=DOC_ID_1
            )
            # Pre-seed stale chunk for DOC_ID_1 with an old SHA-256 hash.
            vector_store.add_documents(
                [Document(page_content="Old VPN gateway vpn-v1", metadata={"source": "vpn_v2.txt", "file_type": "txt"})],
                vector_store=self.store,
                workspace_id=ALICE_WS_ID,
                document_id=DOC_ID_1,
                sha256_hash="0" * 64,
            )

            report = documents.hydrate_workspace_documents(
                self.alice_session, ALICE_WS_ID, vector_store=self.store
            )
            self.assertEqual(report["hydrated_ids"], [DOC_ID_1])
            self.assertEqual(
                vector_store.get_indexed_document_hashes(ALICE_WS_ID, vector_store=self.store),
                {DOC_ID_1: {saved["sha256_hash"]}},
            )
            results = vector_store.similarity_search(
                "VPN gateway", vector_store=self.store, workspace_id=ALICE_WS_ID, require_workspace=True
            )
            self.assertEqual(len(results), 1)
            self.assertIn("vpn-v2.company.com", results[0].page_content)

            # Orphaned Storage object in Alice's bucket without metadata is cleaned up via user RLS.
            orphan_upload = documents.upload_document_bytes(
                self.alice_session, ALICE_WS_ID, "orphan_blob.txt", b"Orphan bytes", document_id=DOC_ID_2
            )
            cleanup = documents.reconcile_workspace_orphaned_objects(self.alice_session, ALICE_WS_ID)
            self.assertEqual(cleanup["deleted_paths"], [orphan_upload["storage_path"]])
            self.assertEqual(cleanup["failed_paths"], [])
            # Committed document remains intact in Storage.
            self.assertIn((documents.DOCUMENT_STORAGE_BUCKET, saved["storage_path"]), self.backend.objects)

    def test_coordinated_document_deletion_isolation_and_retry(self) -> None:
        doc_a1_pdf = _make_pdf_bytes(["Alice doc one VPN guide."])
        doc_a2_txt = b"Alice doc two stays untouched."
        doc_b1_txt = b"Bob workspace doc stays untouched."
        doc_id_3 = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"

        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            saved_a1 = documents.upload_workspace_document(
                self.alice_session, ALICE_WS_ID, "a1.pdf", doc_a1_pdf, document_id=DOC_ID_1
            )
            saved_a2 = documents.upload_workspace_document(
                self.alice_session, ALICE_WS_ID, "a2.txt", doc_a2_txt, document_id=DOC_ID_2
            )
            saved_b1 = documents.upload_workspace_document(
                self.bob_session, BOB_WS_ID, "b1.txt", doc_b1_txt, document_id=doc_id_3
            )
            documents.hydrate_workspace_documents(
                self.alice_session, ALICE_WS_ID, vector_store=self.store
            )
            documents.hydrate_workspace_documents(
                self.bob_session, BOB_WS_ID, vector_store=self.store
            )

            # Fail metadata deletion once after Chroma + Storage deletion succeed -> retry completes cleanly.
            fail_meta_delete_once = {"triggered": False}

            def _client_with_delete_failure() -> _FakeSupabaseClient:
                c = self._client_factory()
                orig_table = c.table

                def _table(name: str):
                    q = orig_table(name)
                    orig_exec = q.execute

                    def _exec():
                        if name == "workspace_documents" and q._op == "delete" and not fail_meta_delete_once["triggered"]:
                            fail_meta_delete_once["triggered"] = True
                            raise RuntimeError("Transient DB error during delete")
                        return orig_exec()

                    q.execute = _exec
                    return q

                c.table = _table
                return c

            with patch(
                "src.supabase_client.create_supabase_client",
                side_effect=_client_with_delete_failure,
            ):
                with self.assertRaises(RuntimeError):
                    documents.delete_workspace_document_and_chunks(
                        self.alice_session, ALICE_WS_ID, DOC_ID_1, vector_store=self.store
                    )

                # Chroma chunks and Storage blob were removed; metadata row remains for retry.
                self.assertEqual(
                    vector_store.get_indexed_document_hashes(ALICE_WS_ID, vector_store=self.store),
                    {DOC_ID_2: {saved_a2["sha256_hash"]}},
                )
                self.assertNotIn(
                    (documents.DOCUMENT_STORAGE_BUCKET, saved_a1["storage_path"]),
                    self.backend.objects,
                )
                self.assertIsNotNone(
                    documents.get_document_metadata(self.alice_session, ALICE_WS_ID, DOC_ID_1)
                )

                # Retrying completes metadata deletion cleanly.
                deleted_res = documents.delete_workspace_document_and_chunks(
                    self.alice_session, ALICE_WS_ID, DOC_ID_1, vector_store=self.store
                )

            self.assertEqual(deleted_res["id"], DOC_ID_1)
            self.assertEqual(deleted_res["deleted_chunks"], 0)
            self.assertIsNone(
                documents.get_document_metadata(self.alice_session, ALICE_WS_ID, DOC_ID_1)
            )
            # Sibling document in Alice's workspace and Bob's document remain untouched everywhere.
            self.assertEqual(
                vector_store.get_indexed_document_hashes(ALICE_WS_ID, vector_store=self.store),
                {DOC_ID_2: {saved_a2["sha256_hash"]}},
            )
            self.assertEqual(
                vector_store.get_indexed_document_hashes(BOB_WS_ID, vector_store=self.store),
                {doc_id_3: {saved_b1["sha256_hash"]}},
            )
            self.assertIn((documents.DOCUMENT_STORAGE_BUCKET, saved_a2["storage_path"]), self.backend.objects)
            self.assertIn((documents.DOCUMENT_STORAGE_BUCKET, saved_b1["storage_path"]), self.backend.objects)

    def test_concurrent_hydration_protection_prevents_duplicate_downloads_and_embeddings(self) -> None:
        pdf_bytes = _make_pdf_bytes(["Concurrent hydration lock test content for VPN."])

        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            documents.upload_workspace_document(
                self.alice_session, ALICE_WS_ID, "concurrent_lock.pdf", pdf_bytes, document_id=DOC_ID_1
            )

            barrier = threading.Barrier(2)
            entered_first = threading.Event()
            orig_download = documents.download_document_bytes

            def _coordinated_download(session, ws_id, path):
                entered_first.set()
                return orig_download(session, ws_id, path)

            def _run_concurrent_hydrate() -> dict:
                barrier.wait(timeout=5)
                return documents.hydrate_workspace_documents(
                    self.alice_session, ALICE_WS_ID, vector_store=self.store
                )

            with patch("src.documents.download_document_bytes", side_effect=_coordinated_download):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_1 = pool.submit(_run_concurrent_hydrate)
                    fut_2 = pool.submit(_run_concurrent_hydrate)
                    report_1 = fut_1.result(timeout=10)
                    report_2 = fut_2.result(timeout=10)

        # Exactly one thread hydrated the doc; the second waited on the lock and skipped it.
        total_hydrated = len(report_1["hydrated_ids"]) + len(report_2["hydrated_ids"])
        total_skipped = len(report_1["already_indexed_ids"]) + len(report_2["already_indexed_ids"])
        self.assertEqual(total_hydrated, 1)
        self.assertEqual(total_skipped, 1)
        self.assertEqual(len(self.backend.download_calls), 1)
        self.assertEqual(self.embeddings.embed_doc_calls, 1)
        self.assertEqual(
            len(self.store.get(where={"workspace_id": ALICE_WS_ID})["ids"]),
            1,
        )

    def test_corrupted_storage_bytes_fail_sha256_verification(self) -> None:
        healthy_bytes = b"Healthy VPN reset guide content."
        original_bytes = b"Expected legitimate IT manual contents."

        with patch("src.supabase_client.create_supabase_client", side_effect=self._client_factory):
            healthy_row = documents.upload_workspace_document(
                self.alice_session, ALICE_WS_ID, "healthy.txt", healthy_bytes, document_id=DOC_ID_1
            )
            tampered_row = documents.upload_workspace_document(
                self.alice_session, ALICE_WS_ID, "tampered.txt", original_bytes, document_id=DOC_ID_2
            )

            # Corrupt stored object payload so downloaded SHA-256 no longer matches metadata.
            self.backend.objects[(documents.DOCUMENT_STORAGE_BUCKET, tampered_row["storage_path"])][
                "bytes"
            ] = b"corrupted bytes from storage"

            report = documents.hydrate_workspace_documents(
                self.alice_session, ALICE_WS_ID, vector_store=self.store
            )

        self.assertEqual(report["hydrated_ids"], [DOC_ID_1])
        self.assertEqual(len(report["failed_documents"]), 1)
        self.assertEqual(report["failed_documents"][0]["id"], DOC_ID_2)
        self.assertEqual(report["failed_documents"][0]["filename"], "tampered.txt")
        self.assertEqual(report["failed_documents"][0]["reason"], "hash_mismatch")
        self.assertEqual(
            vector_store.get_indexed_document_hashes(ALICE_WS_ID, vector_store=self.store),
            {DOC_ID_1: {healthy_row["sha256_hash"]}},
        )


if __name__ == "__main__":
    unittest.main()
