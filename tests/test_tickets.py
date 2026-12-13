"""Unit tests for authenticated Supabase ticket and workspace CRUD (Task 5)."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from postgrest.exceptions import APIError

from src import auth, tickets


class _InMemorySupabaseTableQuery:
    """Minimal query builder simulating PostgREST filters and RLS checks in memory."""

    def __init__(self, store: "_InMemorySupabaseStore", table_name: str, user_id: str) -> None:
        self._store = store
        self._table_name = table_name
        self._user_id = user_id
        self._op = "select"
        self._payload: dict | None = None
        self._filters: list[tuple[str, object]] = []
        self._order_col: str | None = None
        self._order_desc = False
        self._limit: int | None = None

    def select(self, *_args, **_kwargs) -> "_InMemorySupabaseTableQuery":
        self._op = "select"
        return self

    def insert(self, payload: dict) -> "_InMemorySupabaseTableQuery":
        self._op = "insert"
        self._payload = dict(payload)
        return self

    def update(self, payload: dict) -> "_InMemorySupabaseTableQuery":
        self._op = "update"
        self._payload = dict(payload)
        return self

    def delete(self) -> "_InMemorySupabaseTableQuery":
        self._op = "delete"
        return self

    def eq(self, column: str, value: object) -> "_InMemorySupabaseTableQuery":
        self._filters.append((column, value))
        return self

    def order(self, column: str, *, desc: bool = False) -> "_InMemorySupabaseTableQuery":
        self._order_col = column
        self._order_desc = desc
        return self

    def limit(self, count: int) -> "_InMemorySupabaseTableQuery":
        self._limit = count
        return self

    def execute(self) -> SimpleNamespace:
        return self._store.execute(
            table_name=self._table_name,
            user_id=self._user_id,
            op=self._op,
            payload=self._payload,
            filters=self._filters,
            order_col=self._order_col,
            order_desc=self._order_desc,
            limit=self._limit,
        )


class _InMemorySupabaseStore:
    """In-memory database + RLS simulator keyed by bearer JWT user identity."""

    def __init__(self) -> None:
        self.workspaces: list[dict] = []
        self.workspace_members: list[dict] = []
        self.tickets: list[dict] = []
        self._seq = 0

    def _next_timestamp(self) -> str:
        self._seq += 1
        return f"2026-12-12T10:00:{self._seq:02d}+00:00"

    def _is_member(self, workspace_id: str, user_id: str) -> bool:
        return any(
            m["workspace_id"] == workspace_id and m["user_id"] == user_id
            for m in self.workspace_members
        )

    def _matches(self, row: dict, filters: list[tuple[str, object]]) -> bool:
        return all(row.get(col) == val for col, val in filters)

    def execute(
        self,
        *,
        table_name: str,
        user_id: str,
        op: str,
        payload: dict | None,
        filters: list[tuple[str, object]],
        order_col: str | None,
        order_desc: bool,
        limit: int | None,
    ) -> SimpleNamespace:
        if table_name == "workspace_members":
            if op == "select":
                rows = [
                    dict(row)
                    for row in self.workspace_members
                    if self._matches(row, filters)
                    and (row["user_id"] == user_id or self._is_member(row["workspace_id"], user_id))
                ]
            else:
                raise AssertionError(f"Unexpected op {op} on workspace_members")
        elif table_name == "workspaces":
            if op == "select":
                rows = [
                    dict(row)
                    for row in self.workspaces
                    if self._matches(row, filters)
                    and (row["owner_user_id"] == user_id or self._is_member(row["id"], user_id))
                ]
            elif op == "insert":
                assert payload is not None
                if payload.get("owner_user_id") != user_id:
                    raise APIError({"code": "42501", "message": "new row violates row-level security policy"})
                self._seq += 1
                ws_id = f"ws-{self._seq}"
                now_ts = self._next_timestamp()
                ws_row = {
                    "id": ws_id,
                    "name": payload["name"],
                    "owner_user_id": user_id,
                    "created_at": now_ts,
                }
                self.workspaces.append(ws_row)
                # Mirror DB trigger private.handle_new_workspace().
                self.workspace_members.append(
                    {
                        "workspace_id": ws_id,
                        "user_id": user_id,
                        "role": "owner",
                        "created_at": now_ts,
                    }
                )
                return SimpleNamespace(data=[dict(ws_row)])
            else:
                raise AssertionError(f"Unexpected op {op} on workspaces")
        elif table_name == "tickets":
            if op == "select":
                rows = [
                    dict(row)
                    for row in self.tickets
                    if self._matches(row, filters)
                    and self._is_member(row["workspace_id"], user_id)
                ]
            elif op == "insert":
                assert payload is not None
                ws_id = str(payload.get("workspace_id") or "")
                if payload.get("created_by") != user_id or not self._is_member(ws_id, user_id):
                    raise APIError({"code": "42501", "message": "new row violates row-level security policy"})
                now_ts = self._next_timestamp()
                row = {
                    "id": f"row-{self._seq}",
                    "ticket_id": payload["ticket_id"],
                    "workspace_id": ws_id,
                    "project_id": payload.get("project_id"),
                    "created_by": user_id,
                    "title": payload["title"],
                    "description": payload["description"],
                    "status": payload.get("status", "open"),
                    "created_at": now_ts,
                    "updated_at": now_ts,
                }
                self.tickets.append(row)
                return SimpleNamespace(data=[dict(row)])
            elif op == "update":
                assert payload is not None
                updated_rows: list[dict] = []
                for row in self.tickets:
                    if self._matches(row, filters) and self._is_member(row["workspace_id"], user_id):
                        row.update(payload)
                        row["updated_at"] = self._next_timestamp()
                        updated_rows.append(dict(row))
                return SimpleNamespace(data=updated_rows)
            elif op == "delete":
                kept: list[dict] = []
                deleted_rows: list[dict] = []
                for row in self.tickets:
                    if self._matches(row, filters) and self._is_member(row["workspace_id"], user_id):
                        deleted_rows.append(dict(row))
                    else:
                        kept.append(row)
                self.tickets = kept
                return SimpleNamespace(data=deleted_rows)
            else:
                raise AssertionError(f"Unexpected op {op} on tickets")
        else:
            raise AssertionError(f"Unexpected table {table_name}")

        if order_col:
            rows.sort(key=lambda r: str(r.get(order_col) or ""), reverse=order_desc)
        if limit is not None:
            rows = rows[:limit]
        return SimpleNamespace(data=rows)


class _FakePostgrest:
    def __init__(self, store: _InMemorySupabaseStore, token_map: dict[str, str]) -> None:
        self._store = store
        self._token_map = token_map
        self.access_token = ""

    def auth(self, token: str) -> "_FakePostgrest":
        self.access_token = token
        return self


class _FakeSupabaseClient:
    def __init__(self, store: _InMemorySupabaseStore, token_map: dict[str, str]) -> None:
        self.postgrest = _FakePostgrest(store, token_map)
        self.auth = MagicMock()
        self.auth.get_user.side_effect = lambda jwt: SimpleNamespace(
            user=SimpleNamespace(id=token_map[jwt], email=f"{token_map[jwt]}@company.com")
        )
        self._store = store
        self._token_map = token_map

    def table(self, table_name: str) -> _InMemorySupabaseTableQuery:
        user_id = self._token_map.get(self.postgrest.access_token, "")
        return _InMemorySupabaseTableQuery(self._store, table_name, user_id)


class TestSupabaseTickets(unittest.TestCase):
    """Verify workspace auto-creation, ticket CRUD, RLS isolation, and safe errors."""

    def setUp(self) -> None:
        self.store = _InMemorySupabaseStore()
        self.token_map = {
            "jwt_alice": "uid-alice",
            "jwt_bob": "uid-bob",
        }
        self.alice_session = {
            "access_token": "jwt_alice",
            "refresh_token": "ref_alice",
            "user": {"id": "uid-alice", "email": "alice@company.com"},
        }
        self.bob_session = {
            "access_token": "jwt_bob",
            "refresh_token": "ref_bob",
            "user": {"id": "uid-bob", "email": "bob@company.com"},
        }

    def _client_factory(self) -> _FakeSupabaseClient:
        return _FakeSupabaseClient(self.store, self.token_map)

    def test_default_workspace_created_once_and_reused_across_reruns(self) -> None:
        with patch(
            "src.supabase_client.create_supabase_client",
            side_effect=lambda: self._client_factory(),
        ):
            ws_first = tickets.ensure_default_workspace(self.alice_session)
            ws_second = tickets.ensure_default_workspace(self.alice_session)
            ws_third = tickets.resolve_authorized_workspace(self.alice_session)

        self.assertEqual(len(self.store.workspaces), 1)
        self.assertEqual(ws_first["id"], ws_second["id"])
        self.assertEqual(ws_first["id"], ws_third["id"])
        self.assertEqual(ws_first["name"], tickets.DEFAULT_WORKSPACE_NAME)
        self.assertEqual(ws_first["owner_user_id"], "uid-alice")
        self.assertEqual(len(self.store.workspace_members), 1)
        self.assertEqual(self.store.workspace_members[0]["role"], "owner")

    def test_ticket_crud_lifecycle_and_validation(self) -> None:
        with patch(
            "src.supabase_client.create_supabase_client",
            side_effect=lambda: self._client_factory(),
        ):
            with self.assertRaises(ValueError):
                tickets.create_ticket(self.alice_session, "   ", "Valid description")
            with self.assertRaises(ValueError):
                tickets.create_ticket(self.alice_session, "Valid title", "  ")

            first = tickets.create_ticket(
                self.alice_session,
                "VPN login fails",
                "AnyConnect rejects corporate SSO credentials.",
            )
            second = tickets.create_ticket(
                self.alice_session,
                "Laptop keyboard sticky",
                "Spacebar double-types characters.",
            )

            self.assertTrue(first["ticket_id"].startswith("TKT-"))
            self.assertEqual(first["created_by"], "uid-alice")
            self.assertEqual(first["status"], "open")
            self.assertIn(first["ticket_id"], first["message"])

            listed = tickets.list_tickets(
                self.alice_session, workspace_id=first["workspace_id"]
            )
            self.assertEqual(
                [t["ticket_id"] for t in listed],
                [first["ticket_id"], second["ticket_id"]],
            )

            with self.assertRaises(ValueError):
                tickets.update_ticket_status(self.alice_session, first["ticket_id"], "invalid")

            updated = tickets.update_ticket_status(
                self.alice_session,
                first["ticket_id"],
                "in_progress",
                workspace_id=first["workspace_id"],
            )
            self.assertEqual(updated["status"], "in_progress")

            deleted = tickets.delete_ticket(
                self.alice_session,
                first["ticket_id"],
                workspace_id=first["workspace_id"],
            )
            self.assertEqual(deleted["ticket_id"], first["ticket_id"])

            remaining = tickets.list_tickets(self.alice_session)
            self.assertEqual([t["ticket_id"] for t in remaining], [second["ticket_id"]])

            with self.assertRaises(ValueError):
                tickets.delete_ticket(self.alice_session, first["ticket_id"])

    def test_untrusted_workspace_id_rejected_and_cross_user_isolation_enforced(self) -> None:
        with patch(
            "src.supabase_client.create_supabase_client",
            side_effect=lambda: self._client_factory(),
        ):
            alice_ticket = tickets.create_ticket(
                self.alice_session,
                "Alice confidential laptop issue",
                "Cannot access internal payroll dashboard.",
            )
            bob_workspace = tickets.ensure_default_workspace(self.bob_session)

            # Bob cannot pass Alice's workspace_id to any operation.
            with self.assertRaises(PermissionError):
                tickets.list_tickets(self.bob_session, workspace_id=alice_ticket["workspace_id"])
            with self.assertRaises(PermissionError):
                tickets.create_ticket(
                    self.bob_session,
                    "Sneaky ticket",
                    "Should fail.",
                    workspace_id=alice_ticket["workspace_id"],
                )
            with self.assertRaises(PermissionError):
                tickets.update_ticket_status(
                    self.bob_session,
                    alice_ticket["ticket_id"],
                    "closed",
                    workspace_id=alice_ticket["workspace_id"],
                )
            with self.assertRaises(PermissionError):
                tickets.delete_ticket(
                    self.bob_session,
                    alice_ticket["ticket_id"],
                    workspace_id=alice_ticket["workspace_id"],
                )

            # Bob also cannot see, update, or delete Alice's ticket inside his own workspace.
            self.assertEqual(tickets.list_tickets(self.bob_session, workspace_id=bob_workspace["id"]), [])
            with self.assertRaises(ValueError):
                tickets.update_ticket_status(self.bob_session, alice_ticket["ticket_id"], "closed")
            with self.assertRaises(ValueError):
                tickets.delete_ticket(self.bob_session, alice_ticket["ticket_id"])

            # Alice's ticket remains completely intact.
            alice_rows = tickets.list_tickets(self.alice_session)
            self.assertEqual(len(alice_rows), 1)
            self.assertEqual(alice_rows[0]["status"], "open")

    def test_unauthenticated_and_per_user_access_token_binding(self) -> None:
        for bad_session in (None, {}, {"access_token": "   "}):
            with self.assertRaises(PermissionError):
                tickets.list_tickets(bad_session)
            with self.assertRaises(PermissionError):
                tickets.create_ticket(bad_session, "Title", "Description")

        created_clients: list[_FakeSupabaseClient] = []

        def _capture_client() -> _FakeSupabaseClient:
            client = self._client_factory()
            created_clients.append(client)
            return client

        with patch(
            "src.supabase_client.create_supabase_client",
            side_effect=_capture_client,
        ):
            tickets.ensure_default_workspace(self.alice_session)
            tickets.ensure_default_workspace(self.bob_session)

        tokens_used = {client.postgrest.access_token for client in created_clients}
        self.assertEqual(tokens_used, {"jwt_alice", "jwt_bob"})

    def test_database_errors_are_mapped_safely_without_leaking_tokens(self) -> None:
        failing_client = MagicMock()
        failing_client.postgrest = MagicMock()
        failing_client.table.return_value.select.return_value.eq.return_value.order.return_value.limit.return_value.execute.side_effect = APIError(
            {
                "code": "42501",
                "message": "new row violates row-level security for Bearer jwt_alice_secret",
            }
        )

        with patch(
            "src.supabase_client.create_supabase_client",
            return_value=failing_client,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                tickets.ensure_default_workspace(self.alice_session)

        msg = str(ctx.exception)
        self.assertIn("permission", msg.lower())
        self.assertNotIn("jwt_alice_secret", msg)

        expired_client = MagicMock()
        expired_client.postgrest = MagicMock()
        expired_client.table.return_value.select.return_value.eq.return_value.order.return_value.execute.side_effect = APIError(
            {"code": "PGRST301", "message": "JWT expired token=jwt_alice_leak"}
        )

        with patch(
            "src.supabase_client.create_supabase_client",
            return_value=expired_client,
        ), patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": "ws-1", "name": "Default Workspace"},
        ):
            with self.assertRaises(RuntimeError) as ctx2:
                tickets.list_tickets(self.alice_session, workspace_id="ws-1")

        self.assertIn("session has expired", str(ctx2.exception).lower())
        self.assertIsInstance(ctx2.exception, auth.SessionExpiredError)
        self.assertNotIn("jwt_alice_leak", str(ctx2.exception))

    def test_create_ticket_retries_once_on_23505_and_distinguishes_jwt_expiry(self) -> None:
        retry_client = MagicMock()
        retry_client.postgrest = MagicMock()
        retry_client.table.return_value.insert.return_value.execute.side_effect = [
            APIError({"code": "23505", "message": "duplicate key value violates unique constraint"}),
            SimpleNamespace(
                data=[
                    {
                        "id": "uuid-2",
                        "ticket_id": "TKT-RETRY002",
                        "workspace_id": "ws-1",
                        "created_by": "uid-alice",
                        "title": "Printer offline",
                        "description": "3rd floor printer offline",
                        "status": "open",
                        "created_at": "2026-12-13T10:00:00+00:00",
                        "updated_at": "2026-12-13T10:00:00+00:00",
                    }
                ]
            ),
        ]

        with patch(
            "src.supabase_client.create_supabase_client",
            return_value=retry_client,
        ), patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": "ws-1", "name": "Default Workspace"},
        ), patch(
            "src.tickets.generate_ticket_id",
            side_effect=["TKT-DUP00001", "TKT-RETRY002"],
        ):
            created = tickets.create_ticket(
                self.alice_session,
                "Printer offline",
                "3rd floor printer offline",
                workspace_id="ws-1",
            )

        self.assertEqual(retry_client.table.return_value.insert.call_count, 2)
        inserted_ticket_ids = [
            call_obj.args[0]["ticket_id"]
            for call_obj in retry_client.table.return_value.insert.call_args_list
        ]
        self.assertEqual(inserted_ticket_ids, ["TKT-DUP00001", "TKT-RETRY002"])
        self.assertEqual(created["ticket_id"], "TKT-RETRY002")

        # Persistent 23505 collisions stop after at most one retry (2 attempts total).
        always_dup_client = MagicMock()
        always_dup_client.postgrest = MagicMock()
        always_dup_client.table.return_value.insert.return_value.execute.side_effect = APIError(
            {"code": "23505", "message": "duplicate key value violates unique constraint"}
        )
        with patch(
            "src.supabase_client.create_supabase_client",
            return_value=always_dup_client,
        ), patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": "ws-1", "name": "Default Workspace"},
        ):
            with self.assertRaises(RuntimeError) as dup_ctx:
                tickets.create_ticket(self.alice_session, "Title", "Desc", workspace_id="ws-1")
        self.assertEqual(always_dup_client.table.return_value.insert.call_count, 2)
        collided_ids = [
            call_obj.args[0]["ticket_id"]
            for call_obj in always_dup_client.table.return_value.insert.call_args_list
        ]
        self.assertEqual(len(set(collided_ids)), 2)
        self.assertNotIsInstance(dup_ctx.exception, auth.SessionExpiredError)

        # Unrelated DB/network failures must not retry.
        net_fail_client = MagicMock()
        net_fail_client.postgrest = MagicMock()
        net_fail_client.table.return_value.insert.return_value.execute.side_effect = RuntimeError(
            "Connection timed out"
        )
        with patch(
            "src.supabase_client.create_supabase_client",
            return_value=net_fail_client,
        ), patch(
            "src.tickets.resolve_authorized_workspace",
            return_value={"id": "ws-1", "name": "Default Workspace"},
        ):
            with self.assertRaises(RuntimeError) as net_ctx:
                tickets.create_ticket(self.alice_session, "Title", "Desc", workspace_id="ws-1")
        self.assertEqual(net_fail_client.table.return_value.insert.call_count, 1)
        self.assertNotIsInstance(net_ctx.exception, auth.SessionExpiredError)


if __name__ == "__main__":
    unittest.main()
