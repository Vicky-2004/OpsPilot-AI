-- OpsPilot AI: Initial Supabase PostgreSQL schema and Row Level Security (RLS)
-- Scope: Task 4 database foundation only (profiles, workspaces, workspace_members, projects, tickets).
-- Ticket fields align with the existing OpsPilot AI ticket shape:
-- ticket_id (e.g. TKT-A1B2C3D4), title, description, status, created_at, plus multi-tenant columns.

create schema if not exists private;
revoke all on schema private from public, anon;
grant usage on schema private to authenticated;

-- 1. User profiles linked 1:1 with Supabase Auth users
create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  email text not null,
  created_at timestamptz not null default now()
);

-- 2. Workspaces owned by a user and shared only via workspace_members
create table if not exists public.workspaces (
  id uuid primary key default gen_random_uuid(),
  name text not null check (char_length(trim(name)) > 0),
  owner_user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
  created_at timestamptz not null default now()
);

-- 3. Workspace membership mapping users to authorized workspaces
create table if not exists public.workspace_members (
  workspace_id uuid not null references public.workspaces(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  role text not null default 'member' check (role in ('owner', 'admin', 'member')),
  created_at timestamptz not null default now(),
  primary key (workspace_id, user_id)
);

-- 4. Projects scoped strictly to a workspace
create table if not exists public.projects (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references public.workspaces(id) on delete cascade,
  name text not null check (char_length(trim(name)) > 0),
  created_at timestamptz not null default now(),
  constraint projects_id_workspace_id_key unique (id, workspace_id)
);

-- 5. Support tickets scoped to a workspace (and optionally a project)
create table if not exists public.tickets (
  id uuid primary key default gen_random_uuid(),
  ticket_id text not null unique check (char_length(trim(ticket_id)) > 0),
  workspace_id uuid not null references public.workspaces(id) on delete cascade,
  project_id uuid,
  created_by uuid not null default auth.uid() references auth.users(id) on delete cascade,
  title text not null check (char_length(trim(title)) > 0),
  description text not null check (char_length(trim(description)) > 0),
  status text not null default 'open' check (status in ('open', 'closed', 'in_progress')),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  constraint tickets_project_workspace_fkey
    foreign key (project_id, workspace_id)
    references public.projects (id, workspace_id)
    on delete set null (project_id)
    on update no action
);

-- Indexes on foreign keys and RLS lookup columns
create index if not exists idx_workspaces_owner_user_id
  on public.workspaces (owner_user_id);

create index if not exists idx_workspace_members_user_id
  on public.workspace_members (user_id);

create index if not exists idx_projects_workspace_id
  on public.projects (workspace_id);

create index if not exists idx_tickets_workspace_created_at
  on public.tickets (workspace_id, created_at desc);

create index if not exists idx_tickets_workspace_status
  on public.tickets (workspace_id, status);

create index if not exists idx_tickets_project_id
  on public.tickets (project_id)
  where project_id is not null;

create index if not exists idx_tickets_created_by
  on public.tickets (created_by);

-- Non-recursive RLS membership helpers stored in unexposed private schema
create or replace function private.is_workspace_member(target_workspace_id uuid)
returns boolean
language sql
stable
security definer
set search_path = ''
as $$
  select exists (
    select 1
    from public.workspace_members wm
    where wm.workspace_id = target_workspace_id
      and wm.user_id = (select auth.uid())
  );
$$;

revoke all on function private.is_workspace_member(uuid) from public, anon;
grant execute on function private.is_workspace_member(uuid) to authenticated;

create or replace function private.is_workspace_owner(target_workspace_id uuid)
returns boolean
language sql
stable
security definer
set search_path = ''
as $$
  select exists (
    select 1
    from public.workspaces w
    where w.id = target_workspace_id
      and w.owner_user_id = (select auth.uid())
  );
$$;

revoke all on function private.is_workspace_owner(uuid) from public, anon;
grant execute on function private.is_workspace_owner(uuid) to authenticated;

-- Trigger helper: automatically create a profile row for newly registered users
create or replace function private.handle_new_user()
returns trigger
language plpgsql
security definer
set search_path = ''
as $$
begin
  insert into public.profiles (id, email, created_at)
  values (
    new.id,
    coalesce(new.email, ''),
    coalesce(new.created_at, now())
  )
  on conflict (id) do nothing;

  return new;
end;
$$;

revoke all on function private.handle_new_user() from public, anon, authenticated;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
  after insert on auth.users
  for each row
  execute function private.handle_new_user();

-- Backfill profiles safely if users already signed up before this migration ran
insert into public.profiles (id, email, created_at)
select
  u.id,
  coalesce(u.email, ''),
  coalesce(u.created_at, now())
from auth.users u
on conflict (id) do nothing;

-- Trigger helper: ensure workspace creators become 'owner' in workspace_members
create or replace function private.handle_new_workspace()
returns trigger
language plpgsql
security definer
set search_path = ''
as $$
begin
  insert into public.workspace_members (workspace_id, user_id, role)
  values (new.id, new.owner_user_id, 'owner')
  on conflict (workspace_id, user_id) do update
    set role = 'owner';

  return new;
end;
$$;

revoke all on function private.handle_new_workspace() from public, anon, authenticated;

drop trigger if exists on_workspace_created on public.workspaces;
create trigger on_workspace_created
  after insert on public.workspaces
  for each row
  execute function private.handle_new_workspace();

-- Trigger helper: keep tickets.updated_at current on every update
create or replace function private.set_updated_at()
returns trigger
language plpgsql
set search_path = ''
as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

revoke all on function private.set_updated_at() from public, anon, authenticated;

drop trigger if exists set_tickets_updated_at on public.tickets;
create trigger set_tickets_updated_at
  before update on public.tickets
  for each row
  execute function private.set_updated_at();

-- Explicit least-privilege table permissions (no anon or public access)
grant usage on schema public to authenticated;

revoke all on table
  public.profiles,
  public.workspaces,
  public.workspace_members,
  public.projects,
  public.tickets
from public, anon;

grant select on table public.profiles to authenticated;
grant select, insert, update, delete on table public.workspaces to authenticated;
grant select, insert, update, delete on table public.workspace_members to authenticated;
grant select, insert, update, delete on table public.projects to authenticated;
grant select, insert, update, delete on table public.tickets to authenticated;

-- Enable Row Level Security on every application table
alter table public.profiles enable row level security;
alter table public.workspaces enable row level security;
alter table public.workspace_members enable row level security;
alter table public.projects enable row level security;
alter table public.tickets enable row level security;

-- RLS policies: profiles
drop policy if exists "profiles_select_own" on public.profiles;
create policy "profiles_select_own"
  on public.profiles
  for select
  to authenticated
  using ((select auth.uid()) = id);

-- RLS policies: workspaces
drop policy if exists "workspaces_select_member" on public.workspaces;
create policy "workspaces_select_member"
  on public.workspaces
  for select
  to authenticated
  using (
    owner_user_id = (select auth.uid())
    or (select private.is_workspace_member(id))
  );

drop policy if exists "workspaces_insert_owner" on public.workspaces;
create policy "workspaces_insert_owner"
  on public.workspaces
  for insert
  to authenticated
  with check (owner_user_id = (select auth.uid()));

drop policy if exists "workspaces_update_owner" on public.workspaces;
create policy "workspaces_update_owner"
  on public.workspaces
  for update
  to authenticated
  using (owner_user_id = (select auth.uid()))
  with check (owner_user_id = (select auth.uid()));

drop policy if exists "workspaces_delete_owner" on public.workspaces;
create policy "workspaces_delete_owner"
  on public.workspaces
  for delete
  to authenticated
  using (owner_user_id = (select auth.uid()));

-- RLS policies: workspace_members
drop policy if exists "workspace_members_select_member" on public.workspace_members;
create policy "workspace_members_select_member"
  on public.workspace_members
  for select
  to authenticated
  using (
    user_id = (select auth.uid())
    or (select private.is_workspace_member(workspace_id))
  );

drop policy if exists "workspace_members_insert_owner" on public.workspace_members;
create policy "workspace_members_insert_owner"
  on public.workspace_members
  for insert
  to authenticated
  with check (
    (select private.is_workspace_owner(workspace_id))
    and role in ('admin', 'member')
  );

drop policy if exists "workspace_members_update_owner" on public.workspace_members;
create policy "workspace_members_update_owner"
  on public.workspace_members
  for update
  to authenticated
  using (
    (select private.is_workspace_owner(workspace_id))
    and role <> 'owner'
  )
  with check (
    (select private.is_workspace_owner(workspace_id))
    and role in ('admin', 'member')
  );

drop policy if exists "workspace_members_delete_owner_or_self" on public.workspace_members;
create policy "workspace_members_delete_owner_or_self"
  on public.workspace_members
  for delete
  to authenticated
  using (
    (
      (select private.is_workspace_owner(workspace_id))
      and role <> 'owner'
    )
    or (
      user_id = (select auth.uid())
      and role <> 'owner'
    )
  );

-- RLS policies: projects
drop policy if exists "projects_select_member" on public.projects;
create policy "projects_select_member"
  on public.projects
  for select
  to authenticated
  using ((select private.is_workspace_member(workspace_id)));

drop policy if exists "projects_insert_member" on public.projects;
create policy "projects_insert_member"
  on public.projects
  for insert
  to authenticated
  with check ((select private.is_workspace_member(workspace_id)));

drop policy if exists "projects_update_member" on public.projects;
create policy "projects_update_member"
  on public.projects
  for update
  to authenticated
  using ((select private.is_workspace_member(workspace_id)))
  with check ((select private.is_workspace_member(workspace_id)));

drop policy if exists "projects_delete_member" on public.projects;
create policy "projects_delete_member"
  on public.projects
  for delete
  to authenticated
  using ((select private.is_workspace_member(workspace_id)));

-- RLS policies: tickets
drop policy if exists "tickets_select_member" on public.tickets;
create policy "tickets_select_member"
  on public.tickets
  for select
  to authenticated
  using ((select private.is_workspace_member(workspace_id)));

drop policy if exists "tickets_insert_member" on public.tickets;
create policy "tickets_insert_member"
  on public.tickets
  for insert
  to authenticated
  with check (
    created_by = (select auth.uid())
    and (select private.is_workspace_member(workspace_id))
    and (
      tickets.project_id is null
      or exists (
        select 1
        from public.projects p
        where p.id = tickets.project_id
          and p.workspace_id = tickets.workspace_id
      )
    )
  );

drop policy if exists "tickets_update_member" on public.tickets;
create policy "tickets_update_member"
  on public.tickets
  for update
  to authenticated
  using ((select private.is_workspace_member(workspace_id)))
  with check (
    (select private.is_workspace_member(workspace_id))
    and (
      tickets.project_id is null
      or exists (
        select 1
        from public.projects p
        where p.id = tickets.project_id
          and p.workspace_id = tickets.workspace_id
      )
    )
  );

drop policy if exists "tickets_delete_member" on public.tickets;
create policy "tickets_delete_member"
  on public.tickets
  for delete
  to authenticated
  using ((select private.is_workspace_member(workspace_id)));
