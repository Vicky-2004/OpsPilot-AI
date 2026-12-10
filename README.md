# OpsPilot AI – Agentic IT Support Assistant

An incremental, beginner-friendly GenAI IT support assistant built with **Python**, **Streamlit**, **LangChain**, **LangGraph**, **ChromaDB**, **HuggingFace Embeddings**, **Groq API**, **MCP (Model Context Protocol)**, and optional **LangSmith** tracing.

OpsPilot AI answers employee IT support questions strictly from uploaded PDF and TXT documentation with source citations, and automatically logs local IT support tickets when requested.

---

## Key Features

### 1. Grounded RAG Pipeline
- **Document Ingestion (`src/ingestion.py`):** Extracts text page-by-page from `.pdf` files (`pypdf`) and decodes `.txt` files (`UTF-8` / `CP1252`), preserving source filenames and page numbers in LangChain `Document` metadata.
- **Chunking & Embeddings (`src/vector_store.py`):** Splits text with `RecursiveCharacterTextSplitter` (`CHUNK_SIZE=1000`, `CHUNK_OVERLAP=200`) and embeds chunks locally on CPU using `sentence-transformers/all-MiniLM-L6-v2`.
- **Persistent Vector Storage:** Stores embeddings and document metadata locally in **ChromaDB** (`chroma_db/`).
- **Cited Q&A (`src/rag_chain.py`):** Retrieves the top-`k` relevant chunks (`k=4` by default) and calls **Groq** (`ChatGroq`, default `openai/gpt-oss-20b`, `temperature=0.0`) to answer strictly from context—clearly declining when uploaded docs lack enough information and displaying unique source citation cards.

### 2. LangGraph Intent Routing
- **Stateful Graph (`src/graph.py`):** Uses LangGraph (`StateGraph`, `AgentState`, `START`, `END`) to classify each user message with Groq and route via conditional edges:
  - **`rag_qa` -> `rag_node`:** Reuses `answer_question()` to answer IT support questions with source citations.
  - **`create_ticket` -> `ticket_node`:** Routes explicit ticket creation requests to the MCP ticket tool.

### 3. MCP Support Ticket Integration
- **Custom MCP Server (`src/mcp_server.py`):** Uses the official Python `mcp` SDK (`MCPServer("OpsPilotTickets")`) over `stdio` transport and exposes the `create_support_ticket(title, description)` tool.
- **Client & Local Persistence:** `ticket_node` connects via `StdioServerParameters`, `stdio_client`, and `ClientSession`, checks tool errors before reporting success, generates unique IDs (`TKT-XXXXXXXX`), and stores tickets locally in `data/tickets.json`.

### 4. Streamlit SaaS UI, Ticket Dashboard & Theme Toggle
- **AI Assistant Workspace (`app.py`, `src/ui_helpers.py`):**
  - Sidebar Knowledge Base uploader (`.pdf`, `.txt`) with SHA-256 session deduplication and Groq API key status indicator.
  - Welcome screen with 3 clickable suggested IT questions routed through `graph.run_assistant()`.
  - Grounded assistant messages with source citation cards and distinct confirmation cards for created MCP tickets.
  - **Chat Export:** Download conversation history and source citations as `opspilot_chat_export.txt`.
- **Support Tickets Dashboard:** Displays **Total Tickets**, **Open Tickets**, and **Latest Ticket ID** metrics, keyword search, status filter (`All`, `Open`, `Closed`), refresh action, and clean empty states.
- **Dark / Light Mode Toggle:** Defaults to Dark SaaS theme (`.streamlit/config.toml`) with a sidebar Moon/Sun icon toggle (`build_theme_css()`) that preserves chat history, navigation state, and indexed files.

### 5. LangSmith Tracing & Basic RAG Evaluation
- **LangSmith (`src/config.py`):** Optional config-driven tracing (`LANGSMITH_TRACING=false` by default) that activates automatically for LangChain/LangGraph calls only when enabled with a valid `LANGSMITH_API_KEY`.
- **RAG Evaluation (`src/evaluation.py`):** Standalone CLI module evaluating 4 sample IT support cases (3 answerable + 1 out-of-scope refusal) inside an isolated temporary Chroma store for keyword relevance, approximate lexical context support, and source citations.

---

## Architecture Overview

```text
User Browser
    │
    ▼
Streamlit UI (app.py + src/ui_helpers.py)
    ├── Sidebar Upload ──▶ src/ingestion.py ──▶ src/vector_store.py ──▶ ChromaDB (chroma_db/)
    │                                                ▲
    ├── AI Assistant Chat ──▶ LangGraph (src/graph.py)
    │                             ├── classify_question (Groq LLM)
    │                             ├── rag_node ──▶ src/rag_chain.py ──▶ ChromaDB + Groq LLM
    │                             └── ticket_node ──▶ MCP stdio client ──▶ src/mcp_server.py ──▶ data/tickets.json
    │
    └── Support Tickets Dashboard ◀── reads tickets ── src/mcp_server.py (data/tickets.json)

Optional Observability: LangSmith tracing via environment variables (.env)
Standalone Evaluation: python -m src.evaluation (isolated temporary ChromaDB)
```

---

## Project Structure

```text
OpsPilot-AI/
├── .streamlit/
│   └── config.toml          # Default Dark theme colors, fonts, and layout settings
├── src/
│   ├── __init__.py
│   ├── config.py            # Environment loading, paths, chunk/model defaults, LangSmith setup
│   ├── ingestion.py         # PDF/TXT extraction and RecursiveCharacterTextSplitter
│   ├── vector_store.py      # HuggingFace embeddings and ChromaDB persistence/search
│   ├── rag_chain.py         # Groq LLM setup, grounded prompting, source extraction
│   ├── graph.py             # LangGraph workflow, intent classifier, MCP stdio client
│   ├── mcp_server.py        # Custom MCPServer stdio server exposing create_support_ticket
│   ├── evaluation.py        # CLI RAG evaluation with isolated temporary Chroma store
│   └── ui_helpers.py        # Light/Dark CSS rules, TXT export formatter, ticket filtering/stats
├── tests/
│   ├── test_app.py          # Streamlit AppTest UI & state tests
│   ├── test_config.py       # LangSmith configuration tests
│   ├── test_evaluation.py   # Offline evaluation tests
│   ├── test_graph.py        # LangGraph routing and MCP integration tests
│   ├── test_ingestion.py    # PDF/TXT loading and chunking tests
│   ├── test_mcp_server.py   # MCP tool, JSON persistence, and stdio protocol tests
│   ├── test_rag_chain.py    # RAG retrieval, prompting, citation, and error tests
│   ├── test_ui_helpers.py   # Theme CSS, export formatting, and ticket helper tests
│   └── test_vector_store.py # Embedding and ChromaDB persistence/search tests
├── data/
│   └── .gitkeep             # Placeholder; uploads/ and tickets.json are gitignored
├── app.py                   # Main Streamlit web application
├── requirements.txt         # Project dependencies
├── .env.example             # Environment variable template (safe to commit)
├── .gitignore               # Excludes secrets, .venv, caches, chroma_db, uploads, tickets.json
└── README.md
```

---

## Setup & Usage

### 1. Create a Virtual Environment (Python 3.13+)

Using `venv`:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Or using `uv`:
```powershell
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and add your **Groq API key**:

```powershell
Copy-Item .env.example .env
```

Key settings in `.env`:
- `GROQ_API_KEY` *(required)* — API key from [Groq Console](https://console.groq.com/keys)
- `GROQ_MODEL` *(optional)* — defaults to `openai/gpt-oss-20b`
- `EMBEDDING_MODEL` *(optional)* — defaults to `sentence-transformers/all-MiniLM-L6-v2`
- `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` *(optional)* — disabled by default (`false`)

### 3. Run the Streamlit Application

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### 4. Run Automated Tests

The test suite uses Python's built-in `unittest`, `unittest.mock`, and Streamlit `AppTest`:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 5. Run Basic RAG Evaluation (Requires Online Groq Access)

```powershell
.\.venv\Scripts\python.exe -m src.evaluation
```

---

## Current Scope & Notes
- Uploaded documents (`data/uploads/`), ChromaDB vector indexes (`chroma_db/`), and local demo tickets (`data/tickets.json`) are created at runtime and excluded via `.gitignore`.
- Deduplication skips already-indexed files within the active Streamlit session; restarting the server clears `st.session_state["indexed_files"]`.
- New MCP tickets are created with status `open`; closing or editing existing tickets from the UI is not implemented in this version.
