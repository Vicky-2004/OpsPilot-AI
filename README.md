# OpsPilot AI – Multi-Tenant IT Support Assistant

An AI-powered, multi-tenant IT support assistant built with **Python**, **Streamlit**, **LangChain**, **LangGraph**, **ChromaDB**, **HuggingFace Embeddings**, **Groq API**, and **Supabase (Auth + PostgreSQL + Storage + Row Level Security)**, with a standalone **MCP** ticket server module and optional **LangSmith** tracing.

OpsPilot AI authenticates users via Supabase Auth, persists uploaded `.pdf` and `.txt` documents per workspace in private **Supabase Storage** with PostgreSQL metadata & RLS, lazily hydrates local ChromaDB embeddings on cold starts, answers IT support questions from workspace documents with source citations, and lets users create, track, update, and delete support tickets.

---

## Key Features

### 1. Supabase Authentication & Session Security
- **Email/Password Auth (`src/auth.py`):** Sign up, sign in, and sign out powered by Supabase Auth (`create_supabase_client` with the publishable key only; `sb_secret_` keys are explicitly blocked).
- **Fail-Closed Verification:** Every active session is verified server-side via Supabase Auth (`restore_or_verify_session`), automatically refreshes near-expiry tokens, and clears stale session/widget state cleanly on logout or confirmed mid-session JWT expiry (`SessionExpiredError`).

### 2. Persistent Multi-Tenant Grounded RAG Pipeline
- **Upload Hardening & Persistent Storage (`app.py`, `src/ingestion.py`, `src/documents.py`):** Validates filename safety (blocking path traversal, forbidden characters, hidden dotfiles, and unsupported formats) and enforces size and batch bounds *before* in-memory parsing (`ingest_bytes()`) and uploading bytes to private Supabase Storage (`workspace-documents` bucket) alongside `public.workspace_documents` metadata with `(workspace_id, sha256_hash)` deduplication. Failed indexing automatically rolls back uploaded blobs and metadata.
- **Lazy Cold-Start Hydration & Workspace-Isolated Vector Storage (`src/documents.py`, `src/vector_store.py`):** Embeds document chunks locally on CPU using `sentence-transformers/all-MiniLM-L6-v2`, tags every chunk with `workspace_id`, `document_id`, and `sha256_hash`, lazily hydrates missing/changed active-workspace documents from Supabase Storage before RAG chat retrieval (verifying SHA-256 integrity), enforces `filter={"workspace_id": ...}` + post-filter matching during search, and excludes legacy untagged chunks.
- **Resilient Cited Q&A (`src/rag_chain.py`):** Configures `ChatGroq` (default `openai/gpt-oss-20b`, `temperature=0.0`, `GROQ_TIMEOUT_SECONDS`, `max_retries=2`), maps `429` rate limits, `401`/`403` auth failures, timeouts, and `5xx` outages to safe user-facing messages, returns unique source citation cards, and declines clearly when documents lack enough context.

### 3. LangGraph Intent Routing & MCP Module
- **Stateful Graph (`src/graph.py`):** Uses LangGraph (`StateGraph`, `AgentState`) to classify prompts via Groq (`rag_qa` vs. `create_ticket`) and route to either `rag_node` or `ticket_node` with sanitized error handling.
- **Authenticated Tickets + Standalone MCP Server (`src/tickets.py`, `src/mcp_server.py`):** In the authenticated Streamlit app, `ticket_node` delegates ticket creation to `tickets.create_ticket()` under the caller's Supabase JWT so PostgreSQL RLS policies apply (retrying once on an unlikely `23505` `ticket_id` collision). `src/mcp_server.py` also provides the standalone MCP `stdio` server (`create_support_ticket`) for local MCP demos and offline testing.

### 4. Support Tickets & Knowledge Base SaaS UI
- **AI Assistant & Knowledge Base Sidebar (`app.py`, `src/ui_helpers.py`):** Branded hero banner, clickable suggested IT questions, grounded Q&A bubbles with citation cards, ticket confirmation cards, persistent workspace document list (showing filename, type, upload date, and delete across ChromaDB + Supabase Storage + metadata), SHA-256 upload deduplication, and **Export Chat** (`.txt` download with citations).
- **Support Tickets Dashboard:** Live statistics (**Total Tickets**, **Open Tickets**, **Latest Ticket ID**), manual ticket creation form, keyword search, status filter (`All`, `Open`, `In Progress`, `Closed`), inline status updates, two-step confirmation ticket deletion, and refresh action.
- **Light / Dark Theme Toggle:** Defaults to Dark SaaS theme (`.streamlit/config.toml`) with a sidebar icon toggle that switches palettes while preserving session state.

### 5. Logging, LangSmith Tracing & Offline RAG Evaluation
- **Redacted Application Logging (`src/logging_utils.py`):** Standard-library Python logging with automatic regex redaction of Groq keys (`gsk_...`), LangSmith keys (`lsv2_...`), Supabase keys (`sb_...`), `Bearer`/`Basic` tokens, JWTs, passwords, and email addresses.
- **Optional LangSmith Tracing (`src/config.py`):** Disabled by default (`LANGSMITH_TRACING=false`) and activated only when explicitly enabled with a valid API key.
- **CLI RAG Evaluation (`src/evaluation.py`):** Evaluates 4 sample IT support cases (3 answerable + 1 out-of-scope refusal) inside an isolated temporary Chroma store.

---

## Technology Stack

| Layer | Technology |
| --- | --- |
| **Language** | Python `3.13+` |
| **Web UI** | Streamlit `>=1.57.0,<2.0.0` |
| **Orchestration & LLM** | LangChain `>=1.0.0`, LangGraph `>=1.0.0`, `langchain-groq` (default `openai/gpt-oss-20b`) |
| **Embeddings & Vector Store** | HuggingFace `sentence-transformers/all-MiniLM-L6-v2`, ChromaDB `>=1.0.0`, `langchain-chroma` |
| **Document Parsing** | `pypdf >=6.0.0`, Python UTF-8/CP1252 text decoding |
| **Auth & Persistent DB / Storage** | Supabase Python SDK `>=2.15.0,<3.0.0` (Supabase Auth + PostgreSQL + private Storage + RLS) |
| **Tool Protocol & Tracing** | Official `mcp >=2.0.0` SDK (`stdio`), optional `langsmith >=0.16.0` |
| **Testing** | Python `unittest`, `unittest.mock`, Streamlit `AppTest` |

---

## Architecture Overview

```text
User Browser
    │
    ▼
Streamlit UI (app.py + src/ui_helpers.py)
    ├── Auth Gate ──────────▶ src/auth.py + src/supabase_client.py ──▶ Supabase Auth
    │
    ├── Sidebar Knowledge Base
    │     ├── Upload ───────▶ src/ingestion.py (ingest_bytes)
    │     │                     ├──▶ src/documents.py ──▶ Supabase Storage (workspace-documents)
    │     │                     │                         + PostgreSQL (workspace_documents)
    │     │                     └──▶ src/vector_store.py ──▶ Local ChromaDB (chroma_db/)
    │     └── List / Delete ▶ src/documents.py ──▶ ChromaDB + Supabase Storage + PostgreSQL
    │
    ├── AI Assistant Chat ──▶ hydrate_workspace_documents() [lazy active-workspace sync]
    │                     ──▶ LangGraph (src/graph.py)
    │                            ├── classify_question (Groq LLM)
    │                            ├── rag_node ──▶ src/rag_chain.py ──▶ ChromaDB (workspace filter) + Groq
    │                            └── ticket_node ──▶ src/tickets.py (caller JWT) ──▶ Supabase PostgreSQL
    │                                                (standalone MCP option: src/mcp_server.py)
    │
    └── Support Tickets Dashboard ◀──▶ src/tickets.py (caller JWT) ──▶ Supabase PostgreSQL (public.tickets)
```

---

## Supabase Setup, Database Schema & RLS Isolation

1. Create a project at [Supabase](https://supabase.com/).
2. Copy your **Project URL** (`https://<project-ref>.supabase.co`) and **Publishable key** (`sb_publishable_...`). Never expose or configure a `service_role` / `sb_secret_` key in this app.
3. Under **Authentication -> Providers -> Email**, keep Email signup enabled. (Both immediate-session signup and email-confirmation signup flows are supported by `src/auth.py`.)
4. Open the **Supabase SQL Editor** and run both migrations in order:
   1. [supabase/migrations/202612120001_initial_schema_and_rls.sql](supabase/migrations/202612120001_initial_schema_and_rls.sql)
   2. [supabase/migrations/202612130001_persistent_workspace_documents_and_storage.sql](supabase/migrations/202612130001_persistent_workspace_documents_and_storage.sql)

### Schema, Private Storage & Isolation Model
- **Tables created:** `public.profiles`, `public.workspaces`, `public.workspace_members`, `public.projects`, `public.tickets` (with composite foreign key `(project_id, workspace_id)` referencing `public.projects(id, workspace_id)`), and `public.workspace_documents` (`unique (workspace_id, sha256_hash)`).
- **Private Storage bucket:** Creates private bucket `workspace-documents` (not public, `50 MB` bucket size limit, restricted to `application/pdf` and `text/plain`), storing objects at `<workspace_id>/<document_id>/<filename>` with `upsert=False`.
- **Automatic triggers:** Signup trigger (`private.handle_new_user`) populates `public.profiles` cleanly (`authenticated` has `SELECT`-only access); workspace trigger (`private.handle_new_workspace`) adds creators as `'owner'` in `public.workspace_members`.
- **Row Level Security (RLS):** Enabled on all PostgreSQL tables and `storage.objects` policies using `private.is_workspace_member(uuid)` and `private.is_workspace_owner(uuid)` security-definer helpers plus strict UUID regex validation before casting Storage folder paths. Every authenticated request binds the caller's access token (`auth.create_authenticated_client()` sets `client.postgrest.auth(access_token)` and the `Authorization: Bearer` Storage header), so users can only view, upload, download, and delete documents and tickets in workspaces where they are verified members.
- **RAG Document Isolation & Lazy Hydration:** Before RAG retrieval runs, `documents.hydrate_workspace_documents()` synchronizes only the active authorized workspace (`require_workspace=True`, metadata `workspace_id`, `document_id`, `sha256_hash`), verifies SHA-256 hashes of downloaded blobs, skips already-indexed documents cleanly, and excludes legacy untagged chunks.

---

## Environment Variables & Secrets Configuration

Configuration is loaded via `config.get_config_value()` in `src/config.py`:
1. Environment variables / `.env` file (`python-dotenv`) are checked first.
2. Streamlit secrets (`.streamlit/secrets.toml` locally or **App Secrets** on Streamlit Community Cloud) are used as a fallback.

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | Yes | `""` | API key from [Groq Console](https://console.groq.com/keys) |
| `SUPABASE_URL` | Yes | `""` | Supabase project URL (`https://...supabase.co`) |
| `SUPABASE_KEY` | Yes | `""` | Supabase **publishable** key (secret keys are rejected) |
| `GROQ_MODEL` | No | `openai/gpt-oss-20b` | Groq chat model ID |
| `EMBEDDING_MODEL` | No | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model ID |
| `CHUNK_SIZE` | No | `1000` | Text splitter chunk size (bounds: `100..10000`) |
| `CHUNK_OVERLAP` | No | `200` | Text splitter overlap (`>= 0`, clamped `< CHUNK_SIZE`) |
| `MAX_UPLOAD_FILE_MB` | No | `10` | Max upload size per file in MB (bounds: `1..50`) |
| `MAX_UPLOAD_FILES` | No | `5` | Max files processed per batch (bounds: `1..20`) |
| `GROQ_TIMEOUT_SECONDS` | No | `30` | Groq API request timeout in seconds (bounds: `5..120`) |
| `LOG_LEVEL` | No | `INFO` | App log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `LANGSMITH_TRACING` | No | `false` | Set `"true"` only with valid `LANGSMITH_API_KEY` |
| `LANGSMITH_API_KEY` | No | `""` | Optional LangSmith API key |
| `LANGSMITH_PROJECT` | No | `opspilot-ai` | Optional LangSmith project name |

Example `.streamlit/secrets.toml` (never commit this file — it is excluded in `.gitignore`):

```toml
GROQ_API_KEY = "your_groq_api_key_here"
SUPABASE_URL = "https://your-project-ref.supabase.co"
SUPABASE_KEY = "your_supabase_publishable_key_here"
```

---

## Upload Limits & Supported Document Formats

- **Supported file types:** `.pdf` and `.txt` only.
- **Per-file limit:** `10 MB` (`MAX_UPLOAD_FILE_MB=10`, also enforced by `.streamlit/config.toml` `[server] maxUploadSize = 10` and `stat().st_size` checks prior to reading bytes).
- **Batch limit:** Maximum `5` files per upload click (`MAX_UPLOAD_FILES=5`).
- **PDF page cap:** Maximum `200` pages per PDF (`_MAX_PDF_PAGES=200`).
- **Safety checks:** Path traversal segments (`..`, `/`, `\`, `:`), control characters, hidden dotfiles, empty files, password-protected PDFs, and NUL-byte binaries are rejected before in-memory parsing (`ingest_bytes()`) or Storage upload; if Chroma indexing fails after Storage upload, the Storage object and metadata row are rolled back automatically.

---

## Local Setup & Startup

### 1. Create a Virtual Environment (Python 3.13+)

Using `uv`:
```powershell
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Or using standard `venv`:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Secrets

Copy `.env.example` to `.env` (or create `.streamlit/secrets.toml`) and fill in your `GROQ_API_KEY`, `SUPABASE_URL`, and publishable `SUPABASE_KEY`:
```powershell
Copy-Item .env.example .env
```

### 3. Run the Application
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## Deploying to Streamlit Community Cloud

1. Push your repository to GitHub (verify `.gitignore` excludes `.env`, `.streamlit/secrets.toml`, `.venv/`, `chroma_db/`, `data/uploads/`, and `data/tickets.json`).
2. Ensure your Supabase project has both SQL migrations applied: [202612120001_initial_schema_and_rls.sql](supabase/migrations/202612120001_initial_schema_and_rls.sql) and [202612130001_persistent_workspace_documents_and_storage.sql](supabase/migrations/202612130001_persistent_workspace_documents_and_storage.sql).
3. In [Streamlit Community Cloud](https://share.streamlit.io/), click **Create app -> Deploy a public/private app from GitHub** and set:
   - **Main file path:** `app.py`
4. Open **Advanced settings** before deploying:
   - **Python version:** Select **Python 3.13** *(Streamlit Community Cloud ignores `runtime.txt` and `.python-version`, so select the version in Advanced settings)*.
   - **Secrets:** Paste your TOML secrets (`GROQ_API_KEY`, `SUPABASE_URL`, publishable `SUPABASE_KEY`, plus any optional settings).
5. Deploy and run a quick live smoke test (create/sign in user, upload a small `.pdf`/`.txt` doc, ask a cited RAG question, create/update/delete a ticket, and log out). Note that initial boot downloads `sentence-transformers/all-MiniLM-L6-v2` into container cache.

---

## Running Automated Tests & Evaluation

### Complete Unit & UI Test Suite (Offline)
Runs `unittest`, `unittest.mock`, and Streamlit `AppTest` across all modules without modifying live Supabase/Chroma data:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### CLI RAG Evaluation (Requires Live `GROQ_API_KEY`)
Evaluates sample IT support queries inside an isolated temporary Chroma directory:
```powershell
.\.venv\Scripts\python.exe -m src.evaluation
```

---

## Storage Architecture, Hydration & Free-Tier Limitations

- **Persistent Supabase Storage & PostgreSQL:**
  - User identities (`auth.users`), workspace/project/support ticket tables (`public.tickets`, `workspaces`, `workspace_members`, `profiles`), document metadata (`public.workspace_documents`), and original uploaded `.pdf`/`.txt` files (private `workspace-documents` Supabase Storage bucket) persist cleanly across Streamlit Community Cloud restarts and redeployments without requiring any `service_role` key.
- **Ephemeral ChromaDB Cache with Automatic Cold-Start Hydration:**
  - ChromaDB vector embeddings (`chroma_db/`) still use local container disk storage and are cleared when a Streamlit Community Cloud container restarts or sleeps.
  - Before the first RAG chat query in a session, `documents.hydrate_workspace_documents()` automatically inspects `public.workspace_documents` for the active authorized workspace, compares `document_id` + `sha256_hash` against local ChromaDB (`vector_store.get_indexed_document_hashes()`), downloads only missing or changed objects from private Supabase Storage, verifies each downloaded file's SHA-256 hash, re-parses and re-embeds chunks locally under a per-workspace lock, and skips already-indexed files and other workspaces cleanly.
- **Document Lifecycle & Rollback:**
  - Duplicate uploads matching an existing `(workspace_id, sha256_hash)` raise `DuplicateDocumentError` cleanly instead of creating duplicate Storage files or chunks.
  - Deleting a document in the sidebar removes its Chroma chunks, private Storage blob, and `workspace_documents` row (`delete_workspace_document_and_chunks()`); if metadata deletion fails after blob removal, retrying delete succeeds safely cleanly even though the Storage object is already gone.
  - Orphans from rare interrupted requests (`upload_workspace_document()` failure after Storage upload) are **not** pruned automatically on page reload; manual maintenance helper `documents.reconcile_orphaned_storage_object()` / `reconcile_workspace_orphaned_objects()` verifies both `storage_path` and metadata absence before deleting an orphaned blob.
- **Free-Tier Supabase & Streamlit Cloud Constraints:**
  - **Supabase Free Tier:** Subject to free-tier Storage capacity (1 GB project storage, 50 MB max bucket object limit vs. `MAX_UPLOAD_FILE_MB=10` app default) and egress quotas; Supabase pauses free projects after extended inactivity (~7 days), which temporarily blocks auth, Storage, and PostgreSQL until resumed.
  - **Streamlit Community Cloud Free Tier:** Shared CPU and ~1 GB RAM mean initial container boot (`sentence-transformers/all-MiniLM-L6-v2` download) and large cold-start hydrations add first-query latency; workspace limits (`MAX_UPLOAD_FILES=5`, `_MAX_PDF_PAGES=200`, lazy per-workspace hydration) keep memory usage bounded.
- **Standalone MCP Server:** `src/mcp_server.py` (`data/tickets.json`) exists for local MCP `stdio` demonstration/testing, while the deployed multi-user Streamlit app saves tickets in Supabase PostgreSQL (`src/tickets.py`).

---

## Project Structure

```text
OpsPilot-AI/
├── .streamlit/
│   └── config.toml                    # Server upload/XSRF limits, browser settings, Dark SaaS theme
├── src/
│   ├── __init__.py
│   ├── auth.py                        # Supabase email/password auth, verification, refresh & logout
│   ├── config.py                      # Env/st.secrets config loader, bounded parsing, LangSmith setup
│   ├── documents.py                   # Persistent Supabase Storage, workspace_documents CRUD & hydration
│   ├── evaluation.py                  # Standalone CLI RAG evaluation (isolated temp Chroma store)
│   ├── graph.py                       # LangGraph workflow, intent classifier & sanitized routing
│   ├── ingestion.py                   # PDF/TXT extraction, filename/size bounds & splitting
│   ├── logging_utils.py               # Standard-library logging with credential/token/email redaction
│   ├── mcp_server.py                  # Standalone MCP stdio server tool (create_support_ticket)
│   ├── rag_chain.py                   # Resilient Groq LLM initialization, error mapping & RAG Q&A
│   ├── supabase_client.py             # Non-cached per-request Supabase client factory
│   ├── tickets.py                     # Authenticated workspace resolution & ticket CRUD with RLS
│   ├── ui_helpers.py                  # Light/Dark CSS palettes, TXT export, ticket filter & stats
│   └── vector_store.py                # HuggingFace embeddings, workspace-isolated ChromaDB storage/search
├── supabase/
│   └── migrations/
│       ├── 202612120001_initial_schema_and_rls.sql
│       └── 202612130001_persistent_workspace_documents_and_storage.sql
├── tests/
│   ├── test_app.py
│   ├── test_auth.py
│   ├── test_config.py
│   ├── test_documents.py
│   ├── test_evaluation.py
│   ├── test_graph.py
│   ├── test_ingestion.py
│   ├── test_logging_utils.py
│   ├── test_mcp_server.py
│   ├── test_migrations.py
│   ├── test_rag_chain.py
│   ├── test_tickets.py
│   ├── test_ui_helpers.py
│   └── test_vector_store.py
├── data/
│   └── .gitkeep                       # uploads/ and local demo tickets.json are gitignored
├── app.py                             # Main Streamlit application & auth/dashboard UI
├── requirements.txt                   # Compatible Python 3.13+ dependencies
├── .env.example                       # Safe template for local env configuration
├── .gitignore                         # Excludes secrets, .venv, caches, chroma_db, uploads, tickets.json
└── README.md
```
