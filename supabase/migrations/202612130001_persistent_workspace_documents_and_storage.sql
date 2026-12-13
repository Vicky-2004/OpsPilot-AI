-- OpsPilot AI: Task 8 Phase 1 additive migration for persistent workspace documents & storage
-- Scope: public.workspace_documents metadata table, private Supabase Storage bucket,
-- and strict workspace-member RLS policies without altering existing migrations or policies.

-- 1. Persistent document metadata table scoped per workspace
create table if not exists public.workspace_documents (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references public.workspaces(id) on delete cascade,
  uploaded_by uuid not null default auth.uid() references auth.users(id) on delete cascade,
  filename text not null check (char_length(trim(filename)) > 0),
  file_type text not null check (file_type in ('pdf', 'txt')),
  file_size_bytes bigint not null check (file_size_bytes > 0 and file_size_bytes <= 52428800),
  sha256_hash text not null check (sha256_hash ~ '^[0-9a-f]{64}$'),
  storage_bucket text not null default 'workspace-documents' check (storage_bucket = 'workspace-documents'),
  storage_path text not null unique check (char_length(trim(storage_path)) > 0),
  chunk_count integer not null default 0 check (chunk_count >= 0),
  created_at timestamptz not null default now(),
  constraint workspace_documents_workspace_sha256_key unique (workspace_id, sha256_hash)
);

-- Indexes for ordered workspace listing and FK lookups
create index if not exists idx_workspace_documents_workspace_created_at
  on public.workspace_documents (workspace_id, created_at desc);

create index if not exists idx_workspace_documents_uploaded_by
  on public.workspace_documents (uploaded_by);

-- Least-privilege table grants (no anon, public, or unnecessary UPDATE access)
revoke all on table public.workspace_documents from public, anon;
grant select, insert, delete on table public.workspace_documents to authenticated;

-- Enable Row Level Security on workspace_documents
alter table public.workspace_documents enable row level security;

-- RLS policies: public.workspace_documents
drop policy if exists "workspace_documents_select_member" on public.workspace_documents;
create policy "workspace_documents_select_member"
  on public.workspace_documents
  for select
  to authenticated
  using ((select private.is_workspace_member(workspace_id)));

drop policy if exists "workspace_documents_insert_member" on public.workspace_documents;
create policy "workspace_documents_insert_member"
  on public.workspace_documents
  for insert
  to authenticated
  with check (
    uploaded_by = (select auth.uid())
    and (select private.is_workspace_member(workspace_id))
    and storage_path like (workspace_id::text || '/%')
  );

drop policy if exists "workspace_documents_delete_member" on public.workspace_documents;
create policy "workspace_documents_delete_member"
  on public.workspace_documents
  for delete
  to authenticated
  using ((select private.is_workspace_member(workspace_id)));

-- 2. Private Supabase Storage bucket for persisted workspace PDF/TXT documents (50 MB ceiling)
insert into storage.buckets (
  id,
  name,
  public,
  file_size_limit,
  allowed_mime_types
)
values (
  'workspace-documents',
  'workspace-documents',
  false,
  52428800,
  array['application/pdf', 'text/plain']
)
on conflict (id) do update set
  public = excluded.public,
  file_size_limit = excluded.file_size_limit,
  allowed_mime_types = excluded.allowed_mime_types;

-- 3. Strict UUID folder validation helper for Storage RLS (avoids 22P02 cast failures)
create or replace function private.is_workspace_object_member(object_name text)
returns boolean
language plpgsql
stable
security invoker
set search_path = ''
as $$
declare
  workspace_segment text;
begin
  workspace_segment := (storage.foldername(object_name))[1];
  if workspace_segment is null
     or workspace_segment !~* '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
  then
    return false;
  end if;

  return private.is_workspace_member(workspace_segment::uuid);
end;
$$;

revoke all on function private.is_workspace_object_member(text) from public, anon;
grant execute on function private.is_workspace_object_member(text) to authenticated;

-- 4. Storage RLS policies scoped strictly to bucket 'workspace-documents'
drop policy if exists "workspace_documents_storage_select" on storage.objects;
create policy "workspace_documents_storage_select"
  on storage.objects
  for select
  to authenticated
  using (
    bucket_id = 'workspace-documents'
    and (select private.is_workspace_object_member(name))
  );

drop policy if exists "workspace_documents_storage_insert" on storage.objects;
create policy "workspace_documents_storage_insert"
  on storage.objects
  for insert
  to authenticated
  with check (
    bucket_id = 'workspace-documents'
    and owner_id = (select auth.uid())::text
    and (select private.is_workspace_object_member(name))
  );

drop policy if exists "workspace_documents_storage_delete" on storage.objects;
create policy "workspace_documents_storage_delete"
  on storage.objects
  for delete
  to authenticated
  using (
    bucket_id = 'workspace-documents'
    and (select private.is_workspace_object_member(name))
  );
