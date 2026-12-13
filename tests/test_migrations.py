"""Focused tests validating the Task 4 Supabase SQL migration and RLS policies."""

import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import mcp_server

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MIGRATIONS_DIR = PROJECT_ROOT / "supabase" / "migrations"
INITIAL_MIGRATION = MIGRATIONS_DIR / "202612120001_initial_schema_and_rls.sql"
DOCUMENTS_MIGRATION = (
    MIGRATIONS_DIR / "202612130001_persistent_workspace_documents_and_storage.sql"
)

EXPECTED_TABLES = (
    "profiles",
    "workspaces",
    "workspace_members",
    "projects",
    "tickets",
)


def _strip_sql_comments(sql: str) -> str:
    """Remove single-line SQL comments so regex checks inspect SQL statements only."""
    return "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))


def _extract_table_block(sql: str, table_name: str) -> str:
    """Return the CREATE TABLE (...) definition body for a public table."""
    pattern = re.compile(
        rf"create table if not exists public\.{re.escape(table_name)}\s*\((.*?)\n\);",
        re.IGNORECASE | re.DOTALL,
    )
    match = pattern.search(sql)
    if not match:
        raise AssertionError(f"Missing CREATE TABLE statement for public.{table_name}")
    return match.group(1)


def _extract_policies(sql: str) -> list[str]:
    """Extract all CREATE POLICY ... ; blocks from the migration SQL."""
    return re.findall(r"create policy\b.*?;", sql, flags=re.IGNORECASE | re.DOTALL)


def _extract_functions(sql: str) -> list[str]:
    """Extract all CREATE OR REPLACE FUNCTION ... $$; blocks from the migration SQL."""
    return re.findall(
        r"create or replace function\b.*?\$\$;",
        sql,
        flags=re.IGNORECASE | re.DOTALL,
    )


class TestInitialSupabaseMigration(unittest.TestCase):
    """Verify schema structure, ticket field parity, indexes, and RLS invariants."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_sql = INITIAL_MIGRATION.read_text(encoding="utf-8")
        cls.sql = _strip_sql_comments(cls.raw_sql)
        cls.lower_sql = cls.sql.lower()

    def test_migration_file_exists_and_is_non_empty(self) -> None:
        self.assertTrue(MIGRATIONS_DIR.is_dir())
        self.assertTrue(INITIAL_MIGRATION.is_file())
        self.assertGreater(len(self.sql.strip()), 0)

    def test_all_expected_tables_and_core_columns_exist(self) -> None:
        profiles_ddl = _extract_table_block(self.lower_sql, "profiles")
        self.assertIn("id uuid primary key references auth.users(id)", profiles_ddl)
        self.assertIn("email text not null", profiles_ddl)
        self.assertIn("created_at timestamptz not null", profiles_ddl)

        workspaces_ddl = _extract_table_block(self.lower_sql, "workspaces")
        self.assertIn("id uuid primary key", workspaces_ddl)
        self.assertIn("name text not null", workspaces_ddl)
        self.assertIn("owner_user_id uuid not null default auth.uid() references auth.users(id)", workspaces_ddl)
        self.assertIn("created_at timestamptz not null", workspaces_ddl)

        members_ddl = _extract_table_block(self.lower_sql, "workspace_members")
        self.assertIn("workspace_id uuid not null references public.workspaces(id)", members_ddl)
        self.assertIn("user_id uuid not null references auth.users(id)", members_ddl)
        self.assertIn("role text not null", members_ddl)
        self.assertIn("primary key (workspace_id, user_id)", members_ddl)

        projects_ddl = _extract_table_block(self.lower_sql, "projects")
        self.assertIn("id uuid primary key", projects_ddl)
        self.assertIn("workspace_id uuid not null references public.workspaces(id)", projects_ddl)
        self.assertIn("name text not null", projects_ddl)
        self.assertIn("created_at timestamptz not null", projects_ddl)
        self.assertIn("unique (id, workspace_id)", projects_ddl)

        tickets_ddl = _extract_table_block(self.lower_sql, "tickets")
        self.assertIn("id uuid primary key", tickets_ddl)
        self.assertIn("workspace_id uuid not null references public.workspaces(id)", tickets_ddl)
        self.assertIn("project_id uuid,", tickets_ddl)
        self.assertIn("foreign key (project_id, workspace_id)", tickets_ddl)
        self.assertIn("references public.projects (id, workspace_id)", tickets_ddl)
        self.assertIn("on delete set null (project_id)", tickets_ddl)
        self.assertIn("on update no action", tickets_ddl)
        self.assertIn("created_by uuid not null default auth.uid() references auth.users(id)", tickets_ddl)
        self.assertIn("updated_at timestamptz not null", tickets_ddl)

    def test_tickets_schema_matches_existing_mcp_ticket_fields(self) -> None:
        tickets_ddl = _extract_table_block(self.lower_sql, "tickets")

        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_tickets_file = Path(tmp_dir) / "tickets.json"
            with patch.dict(
                os.environ,
                {"OPSPILOT_TICKETS_FILE": str(temp_tickets_file)},
                clear=False,
            ):
                mcp_server.create_support_ticket(
                    title="VPN connection fails",
                    description="Cannot connect to corporate VPN after password reset.",
                )
                stored_tickets = mcp_server.load_tickets()

        self.assertEqual(len(stored_tickets), 1)
        sample_ticket = stored_tickets[0]
        for field_name in sample_ticket:
            self.assertRegex(
                tickets_ddl,
                rf"\b{re.escape(field_name)}\b",
                f"Existing MCP ticket field '{field_name}' missing from public.tickets DDL",
            )

    def test_rls_is_enabled_on_every_application_table(self) -> None:
        for table_name in EXPECTED_TABLES:
            self.assertIn(
                f"alter table public.{table_name} enable row level security;",
                self.lower_sql,
                f"RLS is not enabled on public.{table_name}",
            )

    def test_policies_are_scoped_to_authenticated_without_unrestricted_access(self) -> None:
        policies = _extract_policies(self.lower_sql)
        self.assertGreaterEqual(len(policies), 15)

        forbidden_patterns = (
            r"\bauth\.role\s*\(",
            r"\busing\s*\(\s*true\s*\)",
            r"\bwith\s+check\s*\(\s*true\s*\)",
            r"\bto\s+public\b",
            r"\bto\s+anon\b",
        )

        for policy in policies:
            self.assertIn("to authenticated", policy, f"Policy must target authenticated: {policy}")
            for pattern in forbidden_patterns:
                self.assertNotRegex(
                    policy,
                    pattern,
                    f"Policy matches forbidden pattern '{pattern}': {policy}",
                )

            if re.search(r"\bfor\s+insert\b", policy):
                self.assertRegex(policy, r"\bwith\s+check\b", f"INSERT policy missing WITH CHECK: {policy}")
            if re.search(r"\bfor\s+update\b", policy):
                self.assertRegex(policy, r"\busing\b", f"UPDATE policy missing USING: {policy}")
                self.assertRegex(policy, r"\bwith\s+check\b", f"UPDATE policy missing WITH CHECK: {policy}")

    def test_rls_and_trigger_functions_live_in_private_schema_with_empty_search_path(self) -> None:
        functions = _extract_functions(self.lower_sql)
        self.assertEqual(len(functions), 5)

        for fn_sql in functions:
            self.assertRegex(fn_sql, r"function\s+private\.", f"Function must live in private schema: {fn_sql}")
            self.assertIn("set search_path = ''", fn_sql, f"Function missing empty search_path: {fn_sql}")

        self.assertIn("(select auth.uid())", self.lower_sql)
        self.assertNotRegex(
            self.lower_sql,
            r"default\s*\(\s*select\s+auth\.uid\(\)\s*\)",
            "Column DEFAULT must not wrap auth.uid() in a subquery.",
        )

    def test_tickets_project_check_qualifies_target_table_columns(self) -> None:
        self.assertIn("p.id = tickets.project_id", self.lower_sql)
        self.assertIn("p.workspace_id = tickets.workspace_id", self.lower_sql)

    def test_indexes_and_least_privilege_table_grants_exist(self) -> None:
        expected_indexes = (
            "idx_workspaces_owner_user_id",
            "idx_workspace_members_user_id",
            "idx_projects_workspace_id",
            "idx_tickets_workspace_created_at",
            "idx_tickets_workspace_status",
            "idx_tickets_project_id",
            "idx_tickets_created_by",
        )
        for index_name in expected_indexes:
            self.assertIn(index_name, self.lower_sql)

        self.assertIn("from public, anon;", self.lower_sql)
        self.assertIn("grant select on table public.profiles to authenticated;", self.lower_sql)
        self.assertNotRegex(
            self.lower_sql,
            r"grant\s+[^;]*\b(insert|update|delete)\b[^;]*on\s+table\s+public\.profiles\s+to\s+authenticated",
        )
        self.assertIn("grant select, insert, update, delete on table public.tickets to authenticated;", self.lower_sql)

    def test_profiles_are_read_only_for_authenticated_and_managed_by_signup_trigger(self) -> None:
        profile_policies = [
            p for p in _extract_policies(self.lower_sql) if re.search(r"\bon\s+public\.profiles\b", p)
        ]
        self.assertEqual(len(profile_policies), 1)
        self.assertIn('"profiles_select_own"', profile_policies[0])
        self.assertIn("for select", profile_policies[0])
        self.assertNotIn("profiles_insert_own", self.lower_sql)
        self.assertNotIn("profiles_update_own", self.lower_sql)

        self.assertIn("create or replace function private.handle_new_user()", self.lower_sql)
        self.assertIn("insert into public.profiles (id, email, created_at)", self.lower_sql)
        self.assertRegex(
            self.lower_sql,
            r"create trigger on_auth_user_created\s+after insert on auth\.users\s+for each row\s+execute function private\.handle_new_user\(\);",
        )

    def test_private_helpers_grant_execute_to_authenticated_only(self) -> None:
        self.assertIn("grant usage on schema private to authenticated;", self.lower_sql)
        self.assertIn("revoke all on function private.is_workspace_member(uuid) from public, anon;", self.lower_sql)
        self.assertIn("grant execute on function private.is_workspace_member(uuid) to authenticated;", self.lower_sql)
        self.assertIn("revoke all on function private.is_workspace_owner(uuid) from public, anon;", self.lower_sql)
        self.assertIn("grant execute on function private.is_workspace_owner(uuid) to authenticated;", self.lower_sql)


class TestWorkspaceDocumentsMigration(unittest.TestCase):
    """Verify Task 8 Phase 1 additive SQL migration for workspace_documents & Storage."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_sql = DOCUMENTS_MIGRATION.read_text(encoding="utf-8")
        cls.sql = _strip_sql_comments(cls.raw_sql)
        cls.lower_sql = cls.sql.lower()

    def test_documents_migration_exists_and_keeps_initial_migration_intact(self) -> None:
        self.assertTrue(DOCUMENTS_MIGRATION.is_file())
        self.assertGreater(len(self.sql.strip()), 0)
        self.assertTrue(INITIAL_MIGRATION.is_file())
        self.assertNotIn("workspace_documents", INITIAL_MIGRATION.read_text(encoding="utf-8").lower())

    def test_workspace_documents_columns_constraints_and_foreign_keys(self) -> None:
        ddl = _extract_table_block(self.lower_sql, "workspace_documents")
        expected_columns = (
            "id uuid primary key",
            "workspace_id uuid not null references public.workspaces(id) on delete cascade",
            "uploaded_by uuid not null default auth.uid() references auth.users(id) on delete cascade",
            "filename text not null",
            "file_type text not null",
            "file_size_bytes bigint not null",
            "sha256_hash text not null",
            "storage_bucket text not null default 'workspace-documents'",
            "storage_path text not null unique",
            "chunk_count integer not null default 0",
            "created_at timestamptz not null",
        )
        for col_clause in expected_columns:
            self.assertIn(col_clause, ddl)

        self.assertIn("file_type in ('pdf', 'txt')", ddl)
        self.assertIn("unique (workspace_id, sha256_hash)", ddl)

    def test_workspace_documents_indexes_grants_and_rls_policies(self) -> None:
        self.assertIn("idx_workspace_documents_workspace_created_at", self.lower_sql)
        self.assertIn("idx_workspace_documents_uploaded_by", self.lower_sql)
        self.assertIn(
            "alter table public.workspace_documents enable row level security;",
            self.lower_sql,
        )
        self.assertIn(
            "revoke all on table public.workspace_documents from public, anon;",
            self.lower_sql,
        )
        self.assertIn(
            "grant select, insert, delete on table public.workspace_documents to authenticated;",
            self.lower_sql,
        )
        self.assertNotRegex(
            self.lower_sql,
            r"grant\s+[^;]*\bupdate\b[^;]*on\s+table\s+public\.workspace_documents\b",
        )
        self.assertNotIn("service_role", self.lower_sql)

        doc_policies = [
            p
            for p in _extract_policies(self.lower_sql)
            if re.search(r"\bon\s+public\.workspace_documents\b", p)
        ]
        self.assertEqual(len(doc_policies), 3)
        for policy in doc_policies:
            self.assertIn("to authenticated", policy)
            self.assertIn("private.is_workspace_member(workspace_id)", policy)
            self.assertNotIn("to public", policy)
            self.assertNotIn("to anon", policy)
            self.assertNotIn("for update", policy)

        insert_policy = next(p for p in doc_policies if "for insert" in p)
        self.assertIn("uploaded_by = (select auth.uid())", insert_policy)
        self.assertIn("storage_path like (workspace_id::text || '/%')", insert_policy)

    def test_private_storage_bucket_and_mime_restrictions(self) -> None:
        self.assertRegex(
            self.lower_sql,
            r"insert\s+into\s+storage\.buckets\s*\([^)]*id,\s*name,\s*public,\s*file_size_limit,\s*allowed_mime_types[^)]*\)\s*values\s*\(\s*'workspace-documents',\s*'workspace-documents',\s*false,",
        )
        self.assertIn("array['application/pdf', 'text/plain']", self.lower_sql)
        self.assertNotIn("alter table storage.objects", self.lower_sql)

    def test_storage_rls_policies_and_uuid_folder_validation_helper(self) -> None:
        functions = _extract_functions(self.lower_sql)
        self.assertEqual(len(functions), 1)
        fn_sql = functions[0]
        self.assertIn("function private.is_workspace_object_member(object_name text)", fn_sql)
        self.assertIn("security invoker", fn_sql)
        self.assertIn("set search_path = ''", fn_sql)
        self.assertIn("(storage.foldername(object_name))[1]", fn_sql)
        self.assertIn(
            "^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
            fn_sql,
        )
        self.assertLess(
            fn_sql.index("if workspace_segment is null"),
            fn_sql.index("private.is_workspace_member(workspace_segment::uuid)"),
        )
        self.assertIn(
            "revoke all on function private.is_workspace_object_member(text) from public, anon;",
            self.lower_sql,
        )
        self.assertIn(
            "grant execute on function private.is_workspace_object_member(text) to authenticated;",
            self.lower_sql,
        )

        storage_policies = [
            p
            for p in _extract_policies(self.lower_sql)
            if re.search(r"\bon\s+storage\.objects\b", p)
        ]
        self.assertEqual(len(storage_policies), 3)
        verbs = set()
        for policy in storage_policies:
            self.assertIn("to authenticated", policy)
            self.assertIn("bucket_id = 'workspace-documents'", policy)
            self.assertIn("private.is_workspace_object_member(name)", policy)
            self.assertNotIn("auth.role(", policy)
            self.assertNotIn("using (true)", policy)
            self.assertNotIn("with check (true)", policy)
            self.assertNotIn("for update", policy)
            for verb in ("for select", "for insert", "for delete"):
                if verb in policy:
                    verbs.add(verb)
            if "for insert" in policy:
                self.assertIn("owner_id = (select auth.uid())::text", policy)

        self.assertEqual(verbs, {"for select", "for insert", "for delete"})


if __name__ == "__main__":
    unittest.main()
