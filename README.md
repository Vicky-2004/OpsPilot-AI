# OpsPilot AI – Multi-Tenant IT Support Assistant

An AI-powered, multi-tenant IT support assistant built with **Python**, **Streamlit**, **LangChain**, **LangGraph**, **ChromaDB**, **HuggingFace Embeddings**, **Groq API**, and **Supabase (Auth + PostgreSQL + Row Level Security)**, with a standalone **MCP** ticket server module and optional **LangSmith** tracing.

OpsPilot AI authenticates users via Supabase Auth, isolates uploaded documents and support tickets per workspace, answers IT support questions strictly from uploaded `.pdf` and `.txt` documentation with source citations, and lets users create, track, update, and delete support tickets.

---

## Key Features

### 1. Supabase Authentication & Session Security
- **Email/Password Auth (`src/auth.py`):** Sign up, sign in, and sign out powered by Supabase Auth (`create_supabase_client` with the publishable key only; `sb_secret_` keys are explicitly blocked).
- **Fail-Closed Verification:** Every active session is verified server-side via Supabase Auth (`restore_or_verify_session`), automatically refreshes near-expiry tokens, and clears stale session/widget state cleanly on logout or confirmed mid-session JWT expiry (`SessionExpiredError`).

### 2. Multi-Tenant Grounded RAG Pipeline
- **Upload Hardening & Ingestion (`app.py`, `src/ingestion.py`):** Validates filename safety (blocking path traversal, forbidden characters, hidden dotfiles, and unsupported formats) and enforces size and batch bounds *before* writing uploaded bytes to disk (`data/uploads/<workspace_id>/`). Cleans up failed or partial files automatically.
- **Workspace-Isolated Vector Storage (`src/vector_store.py`):** Embeds document chunks locally on CPU using `sentence-transformers/all-MiniLM-L6-v2`, tags every chunk with the verified `workspace_id`, enforces `filter={"workspace_id": ...}` + post-filter matching during search, and excludes legacy untagged chunks.
- **Resilient Cited Q&A (`src/rag_chain.py`):** Configures `ChatGroq` (default `openai/gpt-oss-20b`, `temperature=0.0`, `GROQ_TIMEOUT_SECONDS`, `max_retries=2`), maps `429` rate limits, `401`/`403` auth failures, timeouts, and `5xx` outages to safe user-facing messages, returns unique source citation cards, and declines clearly when documents lack enough context.

### 3. LangGraph Intent Routing & MCP Module
- **Stateful Graph (`src/graph.py`):** Uses LangGraph (`StateGraph`, `AgentState`) to classify prompts via Groq (`rag_qa` vs. `create_ticket`) and route to either `rag_node` or `ticket_node` with sanitized error handling.
- **Authenticated Tickets + Standalone MCP Server (`src/tickets.py`, `src/mcp_server.py`):** In the authenticated Streamlit app, `ticket_node` delegates ticket creation to `tickets.create_ticket()` under the caller's Supabase JWT so PostgreSQL RLS policies apply (retrying once on an unlikely `23505` `ticket_id` collision). `src/mcp_server.py` also provides the standalone MCP `stdio` server (`create_support_ticket`) for local MCP demos and offline testing.

### 4. Support Tickets Dashboard & SaaS UI
- **AI Assistant Workspace (`app.py`, `src/ui_helpers.py`):** Branded hero banner, clickable suggested IT questions, grounded Q&A bubbles with citation cards, ticket confirmation cards, SHA-256 session upload deduplication, and **Export Chat** (`.txt` download with citations).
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
| **Auth & Persistent DB** | Supabase Python SDK `>=2.15.0,<3.0.0` (Supabase Auth + PostgreSQL + RLS) |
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
    ├── Sidebar Upload ─────▶ src/ingestion.py (bounds + filename validation)
    │                            └──▶ src/vector_store.py ──▶ Local ChromaDB (chroma_db/)
    │                                                        [scoped by verified workspace_id]
    │
    ├── AI Assistant Chat ──▶ LangGraph (src/graph.py)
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
4. Open the **Supabase SQL Editor** and run the migration script:
   - [supabase/migrations/202612120001_initial_schema_and_rls.sql](supabase/migrations/202612120001_initial_schema_and_rls.sql)

### Schema & Isolation Model
- **Tables created:** `public.profiles`, `public.workspaces`, `public.workspace_members`, `public.projects`, and `public.tickets` (with composite foreign key `(project_id, workspace_id)` referencing `public.projects(id, workspace_id)`).
- **Automatic triggers:** Signup trigger (`private.handle_new_user`) populates `public.profiles` cleanly (`authenticated` has `SELECT`-only access); workspace trigger (`private.handle_new_workspace`) adds creators as `'owner'` in `public.workspace_members`.
- **Row Level Security (RLS):** Enabled on all five tables using `private.is_workspace_member(uuid)` and `private.is_workspace_owner(uuid)` security-definer helpers. Every authenticated request binds the caller's access token (`client.postgrest.auth(access_token)`), so users can only view, create, update, and delete tickets in workspaces where they are verified members.
- **RAG Document Isolation:** Both upload storage (`data/uploads/<workspace_id>/`) and ChromaDB queries (`require_workspace=True`, metadata `workspace_id`) require a workspace verified via `tickets.resolve_authorized_workspace()` and exclude legacy untagged chunks.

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
- **Safety checks:** Path traversal segments (`..`, `/`, `\`, `:`), control characters, hidden dotfiles, empty files, password-protected PDFs, and NUL-byte binaries are rejected before disk storage or indexing; failed files are cleaned up automatically.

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
2. Ensure your Supabase project has [the initial SQL migration](supabase/migrations/202612120001_initial_schema_and_rls.sql) applied.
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

## Storage Architecture & Known Limitations

- **Persistent Supabase Storage vs. Ephemeral Local Document Storage:**
  - **Persistent:** User identities (`auth.users`) and workspace/project/support ticket records (`public.tickets`, `public.workspaces`, `public.workspace_members`, `public.profiles`) are stored persistently in **Supabase PostgreSQL**.
  - **Ephemeral on Cloud:** Uploaded documents (`data/uploads/`) and **ChromaDB** vector embeddings (`chroma_db/`) use local container disk storage. On **Streamlit Community Cloud**, container restarts, app sleep, or redeployments wipe local disk storage — **uploaded documents and ChromaDB embeddings are not permanently stored** across Cloud restarts and must be re-uploaded after a restart.
- **Session-Scoped Upload Deduplication:** `st.session_state["indexed_files"]` tracks already-processed files within the active user session; logging out or restarting the app resets that session list.
- **Same-Name Replacement Cleanup:** If a user uploads a new corrupt/unreadable file with the same filename as a previously uploaded file in that workspace and ingestion fails, cleanup removes the failed destination file rather than keeping an unindexed copy.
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
│       └── 202612120001_initial_schema_and_rls.sql
├── tests/
│   ├── test_app.py
│   ├── test_auth.py
│   ├── test_config.py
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
