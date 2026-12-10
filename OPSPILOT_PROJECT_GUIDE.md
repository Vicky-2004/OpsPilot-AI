# OpsPilot AI – Complete Project Guide & Interview Handbook

**Project Name:** OpsPilot AI – Agentic IT Support Assistant  
**Purpose of This Guide:** Help you understand every folder, file, workflow, test, and design choice in your actual codebase so you can explain it confidently in fresher-level technical interviews without memorising generic definitions.

---

## PART 1 – Project Overview

### 1.1 What is OpsPilot AI?
**OpsPilot AI** is a local web application built with Python and Streamlit that acts as an **AI-powered IT Support Copilot**. It has two core jobs:
1. **Answer IT support questions from company documents** (PDF and TXT files such as VPN guides, onboarding notes, or password policies) with **clickable/visible source citations** (filename and page number).
2. **Create IT support tickets automatically** when a user explicitly asks to log/open a ticket, storing tickets locally and displaying them in a searchable **Support Tickets Dashboard**.

### 1.2 What Problem Does It Solve?
In real companies, employees ask repetitive IT questions ("How do I connect to the corporate VPN?", "How do I reset MFA?", "How do I add a printer?") even though those instructions already exist inside internal PDFs and TXT runbooks. At the same time, generic LLMs like ChatGPT:
- Do not know private company procedures.
- Can **hallucinate** (make up plausible-sounding but wrong IT steps) if not grounded in real documents.
- Cannot log support tickets inside a workflow on their own.

OpsPilot AI solves all three problems: it retrieves facts directly from uploaded IT documents, refuses to guess when information is missing, cites exact source files/pages, and routes explicit ticket requests to an MCP ticket tool.

### 1.3 Why Did We Build It?
This project was designed incrementally over 3 structured phases as a clean, fresher-friendly GenAI portfolio project demonstrating:
- **Day 1:** Document ingestion, local embeddings, ChromaDB vector search, Groq RAG Q&A, source citations, and Streamlit UI.
- **Day 2:** LangGraph agentic routing (`rag_qa` vs `create_ticket`), custom MCP tool server (`create_support_ticket`), and real Streamlit integration.
- **Day 3:** Optional LangSmith observability, automated RAG evaluation (`src/evaluation.py`), polished SaaS Light/Dark UI, Support Tickets Dashboard, and TXT chat export.

### 1.4 Who Can Use It?
- **Employees / End Users:** Upload or query IT guides, get grounded step-by-step instructions, click starter suggestion cards, export chat transcripts, or ask the assistant to open an IT ticket.
- **IT Support / Helpdesk Staff:** Upload internal runbooks into the knowledge base and inspect, search, and filter logged tickets (`All`, `Open`, `Closed`) on the Support Tickets dashboard.

### 1.5 Main Implemented Features
| Feature | Implemented? | Where It Lives |
|---|---|---|
| PDF & TXT upload + chunking with metadata | Yes | `app.py`, `src/ingestion.py` |
| Duplicate upload skipping within current session | Yes | `app.py` (`process_uploaded_files`) |
| Local HuggingFace embeddings + persistent ChromaDB | Yes | `src/vector_store.py`, `chroma_db/` |
| Grounded Groq Q&A + "not enough info" fallback + citations | Yes | `src/rag_chain.py` |
| LangGraph intent classifier & conditional routing | Yes | `src/graph.py` |
| Custom MCP server (`create_support_ticket`) over `stdio` | Yes | `src/mcp_server.py`, `data/tickets.json` |
| Support Tickets Dashboard (KPIs, search, status filter, refresh) | Yes | `app.py`, `src/ui_helpers.py` |
| Chat Export to `.txt` with sources | Yes | `app.py`, `src/ui_helpers.py` |
| Dark / Light Theme Toggle (`Moon`/`Sun` button, state-safe) | Yes | `app.py`, `src/ui_helpers.py`, `.streamlit/config.toml` |
| Optional LangSmith tracing via environment config | Yes | `src/config.py`, `.env.example` |
| Standalone CLI RAG evaluation (4 cases) | Yes | `src/evaluation.py` |
| Automated test suite (`63/63` `unittest` tests) | Yes | `tests/` |

> **Honest Note on Partial/Incomplete Items:** Support tickets are always created with status `"open"`, and while the dashboard can filter `"Closed"` tickets if present in `data/tickets.json`, there is **no UI button or MCP tool yet to close or edit a ticket**. Also, `README.md` still describes "Day 1 Scope (MVP RAG)" and should be updated before pushing to GitHub.

### 1.6 Complete End-to-End Example
Imagine an employee opens OpsPilot AI:
1. **Uploading knowledge:** In the sidebar, the user selects `opspilot_it_support_demo_knowledge_base.pdf` and clicks **Process Documents**. `app.py` saves the file to `data/uploads/`, `src/ingestion.py` reads each page and splits it into `1000`-character chunks (with `200`-character overlap), and `src/vector_store.py` converts those chunks into numeric vectors using `sentence-transformers/all-MiniLM-L6-v2` and saves them to `chroma_db/`.
2. **Asking a question (RAG path):** The user types `"How do I connect to the VPN?"`. `app.py` calls `graph.run_assistant()`. LangGraph's `classify_question` node asks Groq to classify the intent, gets `"rag_qa"`, and routes to `rag_node`. `rag_node` searches `chroma_db/`, finds the top `k=4` matching chunks, sends them to Groq with strict instructions to answer only from context, and displays the answer plus source citation cards (e.g., `vpn_guide.pdf` · `Page 2`).
3. **Requesting a ticket (MCP path):** Next, the user types `"Please open a ticket for my broken monitor"`. `classify_question` returns `"create_ticket"`, so LangGraph routes to `ticket_node`. `ticket_node` builds title `"My broken monitor"`, launches `src/mcp_server.py` over `stdio`, calls `create_support_ticket`, saves `TKT-XXXXXXXX` into `data/tickets.json`, and displays a green `OPEN` confirmation card. Switching to **Support Tickets** shows the new ticket in KPI totals and ticket cards.

---

## PART 2 – Complete Technology Stack

Every technology listed below is actually installed in `requirements.txt` and used in this repository.

### 2.1 Python (Stdlib + Virtual Environment)
1. **What is it?** Our core programming language (running Python 3.13 in a local `.venv` virtual environment) plus standard library modules (`pathlib`, `os`, `json`, `uuid`, `asyncio`, `hashlib`, `tempfile`, `unittest`, `re`, `gc`).
2. **Why did we use it?** Python has first-class GenAI/LangChain SDK support and lets us keep the whole stack in one readable codebase.
3. **Where is it used?** Every file in `app.py`, `src/`, and `tests/`.
4. **How does it work here?** `pathlib.Path` builds OS-safe Windows paths (`BASE_DIR / "data" / "tickets.json"`), `hashlib.sha256` fingerprints uploaded files, `uuid.uuid4()` generates unique ticket IDs (`TKT-XXXXXXXX`), and `asyncio.run()` bridges synchronous LangGraph execution with the async MCP SDK client.

### 2.2 Streamlit (`streamlit>=1.57.0,<2.0.0`)
1. **What is it?** A Python framework that turns Python scripts into interactive web applications without needing React, HTML templates, or separate REST APIs.
2. **Why did we use it?** Ideal for rapid, clean AI dashboards and chat interfaces while keeping the code beginner-friendly.
3. **Where is it used?** `app.py`, `.streamlit/config.toml`, and `tests/test_app.py` (`streamlit.testing.v1.AppTest`).
4. **How does it work here?** Each user action reruns `app.py` top-to-bottom. Persistent values (`messages`, `indexed_files`, `dark_mode`, `active_page`) live in `st.session_state`, while expensive resources (the Chroma vector store and embedding model) are cached once across reruns using `@st.cache_resource` in `load_vector_store()`. Dynamic Light/Dark styling is injected via `st.html("<style>...</style>")`.

### 2.3 LangChain (`langchain`, `langchain-core`, `langchain-text-splitters`, `langchain-groq`, `langchain-huggingface`, `langchain-chroma`)
1. **What is it?** A modular framework providing common interfaces (`Document`, `ChatPromptTemplate`, `Embeddings`, `BaseChatModel`, splitters) across LLMs and vector databases.
2. **Why did we use it?** Instead of writing raw HTTP/JSON requests to Groq or custom vector wrapper code, LangChain gives clean, swappable building blocks. That same abstraction lets our tests pass fake `Embeddings` or mocked `MagicMock` LLMs cleanly.
3. **Where is it used?** `src/ingestion.py`, `src/vector_store.py`, `src/rag_chain.py`, `src/graph.py`, `src/evaluation.py`, and `tests/`.
4. **How does it work here?** Text pages become LangChain `Document` objects (`page_content` + `metadata`), `RecursiveCharacterTextSplitter` breaks them into chunks, `ChatPromptTemplate` formats prompts cleanly for `ChatGroq`, and `Chroma` stores/queries vectors.

### 2.4 LangGraph (`langgraph>=1.0.0,<2.0.0`)
1. **What is it?** A library built on top of LangChain for modeling AI workflows as stateful **graphs** (nodes + conditional edges).
2. **Why did we use it?** OpsPilot AI has two different execution paths: **Q&A from documents** vs. **calling an external ticket tool**. LangGraph makes that branching logic explicit, clean, and traceable instead of burying `if/else` routing inside `app.py`.
3. **Where is it used?** `src/graph.py` (`StateGraph`, `START`, `END`).
4. **How does it work here?** `build_graph()` creates a `StateGraph(AgentState)` with 3 nodes (`classify_question`, `rag_node`, `ticket_node`) and uses `add_conditional_edges()` with `route_question()` to send each user request down the right branch.

### 2.5 RAG (Retrieval-Augmented Generation)
1. **What is it?** An architecture pattern that retrieves relevant passages from your own knowledge base first and feeds them into an LLM prompt so the LLM answers strictly from facts you gave it.
2. **Why did we use it?** Prevents the LLM from inventing internal IT policies and enables exact document/page citations.
3. **Where is it used?** Across `src/ingestion.py` -> `src/vector_store.py` -> `src/rag_chain.py`.
4. **How does it work here?** Documents are chunked and stored as vectors offline/on upload; at query time, `similarity_search()` fetches the top `k=4` chunks and injects them with `[Source: file, Page N]` headers into `RAG_PROMPT`.

### 2.6 ChromaDB (`chromadb>=1.0.0,<2.0.0`, `langchain-chroma`)
1. **What is it?** An open-source local **vector database** that stores embeddings, text chunks, and metadata (`source`, `page`, `file_type`) and runs fast vector similarity search.
2. **Why did we use it?** Runs directly inside Python with zero external database server setup and saves data persistently to disk (`chroma_db/`).
3. **Where is it used?** `src/vector_store.py` (`get_vector_store`, `add_documents`, `similarity_search`) and `src/evaluation.py` (temporary isolated Chroma stores).
4. **How does it work here?** Stores vector indexes in `chroma_db/` (`chroma.sqlite3` + binary HNSW index files) under collection name `opspilot_knowledge_base`.

### 2.7 HuggingFace Embeddings (`sentence-transformers>=5.0.0,<7.0.0`, `langchain-huggingface`)
1. **What is it?** Pretrained neural embedding model `sentence-transformers/all-MiniLM-L6-v2` loaded locally via `HuggingFaceEmbeddings`.
2. **Why did we use it?** Free, runs locally on CPU with no API key or per-token embedding cost, and gives strong semantic matching for English IT text.
3. **Where is it used?** `src/vector_store.py` (`get_embeddings()`).
4. **How does it work here?** Converts each text chunk and each user question into a fixed-length numeric vector so ChromaDB can find chunks whose *meaning* matches the question even if exact words differ (e.g., `"office VPN"` matching `"corporate AnyConnect"`).

### 2.8 Groq API and LLM (`langchain-groq>=1.0.0,<2.0.0`)
1. **What is it?** Cloud inference API serving fast LLMs; accessed in LangChain via `ChatGroq` using model `openai/gpt-oss-20b` (configured in `src/config.py` / `.env.example`, originally updated from `llama-3.1-8b-instant`).
2. **Why did we use it?** Extremely fast responses for interactive chat and intent classification at `temperature=0.0` (deterministic answers).
3. **Where is it used?** `src/rag_chain.py` (`get_llm()`, `answer_question()`) and `src/graph.py` (`classify_question()`).
4. **How does it work here?** Called twice on normal Q&A turns (once to classify intent as `rag_qa`, once to generate the grounded answer) and once on ticket turns (to classify as `create_ticket`).

### 2.9 MCP – Model Context Protocol (`mcp>=2.0.0,<3.0.0`)
1. **What is it?** An open standard created so AI apps can discover and invoke external tools through a structured client-server protocol instead of hardcoding function calls everywhere.
2. **Why did we use it?** Demonstrates clean tool decoupling: the ticket system runs as an independent MCP server process (`src/mcp_server.py`) that exposes `create_support_ticket`, while `src/graph.py` acts as an MCP client over `stdio`.
3. **Where is it used?** `src/mcp_server.py` (`MCPServer`, `@mcp.tool()`) and `src/graph.py` (`StdioServerParameters`, `stdio_client`, `ClientSession`).
4. **How does it work here?** When `ticket_node` executes, it spawns `python src/mcp_server.py` as a subprocess, performs an MCP handshake (`session.initialize()`), invokes `"create_support_ticket"`, checks `result.is_error`, and extracts `ticket_id` from `result.structured_content` (or JSON text fallback).

### 2.10 LangSmith (`langsmith>=0.16.0,<1.0.0`)
1. **What is it?** LangChain's observability and tracing platform for inspecting LLM prompts, latency, retrieved documents, and LangGraph step execution.
2. **Why did we use it?** Makes debugging AI behavior easy when deployed or tested live, while staying 100% optional (off by default).
3. **Where is it used?** `src/config.py` (`configure_langsmith()`, `LANGSMITH_TRACING`, `LANGSMITH_PROJECT`) and `.env.example`.
4. **How does it work here?** LangChain and LangGraph automatically read `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` environment variables at runtime—no decorators needed in business logic.

### 2.11 Python Testing Tools (`unittest`, `unittest.mock`, `AppTest`, and note on `pytest`)
1. **What is it?** OpsPilot AI uses Python's built-in **`unittest`**, **`unittest.mock`** (`MagicMock`, `AsyncMock`, `patch`), **`tempfile`**, and Streamlit's **`streamlit.testing.v1.AppTest`**. (`pytest` is a popular third-party Python test runner; while **`pytest` is not in `requirements.txt`**, it can also discover and run all our `unittest.TestCase` files automatically.)
2. **Why did we use `unittest` + `AppTest`?** Zero extra test dependencies, built straight into Python, and `AppTest` lets us simulate Streamlit clicks, file uploads, radio switches, search filters, and theme toggles without opening Chrome.
3. **Where is it used?** All 9 test modules inside `tests/`.

---

## PART 3 – Complete Folder and File Structure

### 3.1 Actual Directory Tree
```text
OpsPilot-AI/
├── .env                        # Local secret keys (ignored by Git)
├── .env.example                # Safe template documenting required/optional env vars
├── .gitignore                  # Prevents committing secrets, .venv, chroma_db, uploads, tickets.json
├── .streamlit/
│   └── config.toml             # Default Dark SaaS theme, Inter/JetBrains Mono fonts, radii, padding
├── app.py                      # Streamlit frontend UI (Sidebar, AI Assistant page, Support Tickets page)
├── README.md                   # Basic Day 1 project setup instructions
├── requirements.txt            # Compatible package version constraints
├── chroma_db/                  # Persistent ChromaDB vector database storage (gitignored)
│   ├── chroma.sqlite3          # Document metadata & collection index
│   └── 24b80188-.../*.bin      # HNSW vector index files
├── data/
│   ├── .gitkeep                # Keeps empty data/ folder tracked in Git
│   ├── tickets.json            # Local JSON ticket queue created by MCP tool (gitignored)
│   └── uploads/                # Saved uploaded PDF/TXT files (gitignored)
├── src/                        # Modular backend + UI helper package
│   ├── __init__.py             # Marks src/ as a Python package
│   ├── config.py               # Env loading, directory paths, chunk sizes, LangSmith setup
│   ├── ingestion.py            # PDF/TXT extraction + RecursiveCharacterTextSplitter
│   ├── vector_store.py         # HuggingFace embeddings + ChromaDB add/search helpers
│   ├── rag_chain.py            # Groq LLM setup, prompt formatting, RAG answer_question()
│   ├── graph.py                # LangGraph workflow, intent classifier, MCP stdio client
│   ├── mcp_server.py           # Custom FastMCP server exposing create_support_ticket
│   ├── evaluation.py           # CLI RAG evaluation module (4 cases, isolated temp ChromaDB)
│   └── ui_helpers.py           # Light/Dark CSS generator, TXT export formatter, ticket filters/stats
└── tests/                      # 63 automated unit, integration, and UI tests
    ├── __init__.py
    ├── test_app.py             # Streamlit AppTest UI & state tests (12 tests)
    ├── test_config.py          # LangSmith config safeguard tests (3 tests)
    ├── test_evaluation.py      # Offline RAG evaluation tests (7 tests)
    ├── test_graph.py           # LangGraph routing + real MCP stdio tests (9 tests)
    ├── test_ingestion.py       # PDF/TXT loader & chunker tests (7 tests)
    ├── test_mcp_server.py      # MCP tool, JSON persistence, stdio protocol tests (4 tests)
    ├── test_rag_chain.py       # RAG retrieval, prompt, citations, error tests (7 tests)
    ├── test_ui_helpers.py      # Theme CSS, export, ticket filter/stats tests (8 tests)
    └── test_vector_store.py    # Real HF embeddings + Chroma persistence/search tests (6 tests)
```

### 3.2 File-by-File Responsibilities & Connections

- **`app.py` (Frontend Entry Point)**
  - Configures page title/layout (`st.set_page_config`), initializes `st.session_state` (`messages`, `indexed_files`, `dark_mode`, `active_page`), renders sidebar navigation + circular Moon/Sun `theme_toggle_btn` + Groq connection badge + file uploader + **Clear Chat**.
  - Routes between `render_assistant_page()` (hero banner, Online badge + disabled/enabled **Export Chat** download button, welcome screen + 3 clickable suggested question buttons, chat history, bottom `st.chat_input`, ticket confirmation cards, source citation cards) and `render_tickets_page()` (KPI metrics, search box, status filter dropdown, Refresh button, empty states, ticket cards).
  - Talks to: `src.config`, `src.ingestion`, `src.vector_store`, `src.graph`, `src.mcp_server` (reads tickets directly via `load_tickets()`), and `src.ui_helpers`.

- **`src/config.py` (Central Settings)**
  - Sets `BASE_DIR`, loads `.env` via `load_dotenv(BASE_DIR / ".env")`, configures `UPLOAD_DIR`, `CHROMA_DIR`, `SUPPORTED_EXTENSIONS` (`{".pdf", ".txt"}`), `CHUNK_SIZE` (`1000`), `CHUNK_OVERLAP` (`200`), `CHROMA_COLLECTION_NAME` (`"opspilot_knowledge_base"`), `EMBEDDING_MODEL` (`"sentence-transformers/all-MiniLM-L6-v2"`), `GROQ_MODEL` (`"openai/gpt-oss-20b"`), `GROQ_API_KEY`, and `LANGSMITH_PROJECT` (`"opspilot-ai"`).
  - Runs `configure_langsmith()` on import to ensure tracing only activates when `LANGSMITH_TRACING=true` AND a non-placeholder `LANGSMITH_API_KEY` is provided.
  - Provides `ensure_directories()` to create `data/uploads/` and `chroma_db/` safely.

- **`src/ingestion.py` (Document Loading & Splitting)**
  - `load_pdf()` uses `pypdf.PdfReader` to extract non-empty pages (preserving 1-based `page` number and `source` filename; rejects password-protected or corrupt/empty PDFs). *(Note: uses `pypdf.PdfReader` directly rather than LangChain's `PyPDFLoader` / `TextLoader` wrapper classes.)*
  - `load_txt()` reads raw bytes, rejects empty or binary files (`\x00`), decodes via UTF-8 (`utf-8-sig`) with Windows-1252 (`cp1252`) fallback.
  - `load_document()` dispatches via `_LOADERS` dict (`.pdf` -> `load_pdf`, `.txt` -> `load_txt`).
  - `split_documents()` uses `RecursiveCharacterTextSplitter` with `separators=["\n\n", "\n", " ", ""]`, validating positive `chunk_size` and `0 <= chunk_overlap < chunk_size`.
  - `ingest_file()` and `ingest_files()` tie loading + splitting together and collect errors per file without crashing a multi-file batch.

- **`src/vector_store.py` (Embeddings & ChromaDB)**
  - `get_embeddings()`: instantiates `HuggingFaceEmbeddings`.
  - `get_vector_store()`: creates/loads persistent `Chroma(...)` in `CHROMA_DIR`.
  - `_sanitize_documents()`: skips blank docs and drops `None` metadata values (important because TXT files do not have a `page` key, or `None` causes Chroma metadata errors).
  - `add_documents()` and `similarity_search()`: add chunks and perform top-`k` semantic search.

- **`src/rag_chain.py` (Groq Q&A Engine)**
  - `get_llm()`: validates `GROQ_API_KEY` (rejecting empty or placeholder `"your_groq_api_key_here"`) and initializes `ChatGroq(..., temperature=0.0)`.
  - `format_context()`: prepends `[Source: <file>, Page <N>]` headers to each chunk separated by `---`.
  - `extract_sources()`: deduplicates `(source, page)` pairs cleanly.
  - `_extract_response_text()`: normalizes string or list-based LLM message contents.
  - `answer_question()`: validates query/`k`, calls `similarity_search()`, returns `NO_CONTEXT_MESSAGE` early without calling Groq if Chroma has no matches, otherwise prompts `RAG_PROMPT` -> `ChatGroq.invoke()` -> returns `{"question", "answer", "sources", "retrieved_docs"}`.

- **`src/graph.py` (LangGraph Orchestrator & MCP Client)**
  - Defines `AgentState`, `CLASSIFIER_PROMPT`, `classify_question()`, `route_question()`, `rag_node()`, `_build_ticket_fields()`, `_call_create_ticket_async()`, `create_ticket_via_mcp()`, `ticket_node()`, `build_graph()`, and `run_assistant()`.

- **`src/mcp_server.py` (Local MCP Ticket Tool)**
  - Creates `mcp = MCPServer("OpsPilotTickets")`.
  - Implements `get_tickets_file()` (honors `OPSPILOT_TICKETS_FILE` env var for test isolation, else `data/tickets.json`), `generate_ticket_id()`, `load_tickets()`, `save_tickets()`, and `@mcp.tool() create_support_ticket(title, description)`.
  - Entry point `if __name__ == "__main__": mcp.run(transport="stdio")`.

- **`src/evaluation.py` (CLI RAG Quality Evaluator)**
  - Holds `SAMPLE_DOCUMENTS` (3 docs) and `EVALUATION_CASES` (4 test cases).
  - Implements `check_relevance()`, `check_context_support()`, `check_citations()`, `evaluate_single_result()`, `run_evaluation()`, `_evaluate_against_store()`, `_build_summary()`, and `format_evaluation_report()`.

- **`src/ui_helpers.py` (Frontend Pure Helper Functions)**
  - Holds `DARK_PALETTE` and `LIGHT_PALETTE`, `build_theme_css(dark_mode)` (high-specificity CSS rules targeting `.stApp`, sidebar, uploader, chat input, selectbox portal, alerts, buttons, and cards), `format_chat_export()`, `filter_tickets()`, and `compute_ticket_stats()`.

- **Configuration & Data Files**
  - **`.env`:** Stores your real private `GROQ_API_KEY` and optional `LANGSMITH_API_KEY` locally; never tracked in Git.
  - **`.env.example`:** Safe shareable template showing every variable (`GROQ_API_KEY`, `GROQ_MODEL`, `EMBEDDING_MODEL`, `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`).
  - **`.gitignore`:** Excludes `.env`, `.venv/`, `__pycache__/`, `chroma_db/`, `data/uploads/`, and `data/tickets.json` so neither secrets nor personal demo documents/databases get uploaded to GitHub.
  - **`requirements.txt`:** Pins safe minor/major bounds (`>=...,<...`) for Streamlit, LangChain packages, LangGraph, ChromaDB, Sentence Transformers, PyPDF, Python-Dotenv, MCP, and LangSmith.
  - **`.streamlit/config.toml`:** Sets Streamlit's native base Dark theme (`base = "dark"`, `#0B1020`, `#6366F1`, Inter + JetBrains Mono Google Fonts, rounded `10px` radius, sidebar `#080D18`).

---

## PART 4 – Complete Application Workflow

### A. RAG Workflow (Step by Step)
1. **Upload (`app.py`):** User chooses PDF/TXT files in the sidebar `st.file_uploader` (`key="doc_uploader"`) and clicks **Process Documents**. `process_uploaded_files()` computes a SHA-256 hash of `uploaded_file.getvalue()`, skips files matching `<filename>:<sha256>` in `st.session_state["indexed_files"]`, and writes new files to `data/uploads/`.
2. **Document Loading (`src/ingestion.py`):** `load_document()` checks extension -> calls `load_pdf()` (extracts each non-blank page with `page` metadata `1, 2, ...`) or `load_txt()` (reads raw bytes, rejects binary `\x00`, decodes UTF-8/CP1252).
3. **Text Splitting (`src/ingestion.py`):** `split_documents()` uses `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""])`. Why? Keeps paragraphs/sentences intact when possible while preserving `200` overlapping characters so facts near chunk boundaries aren't cut in half. Each child chunk automatically inherits its parent `Document`'s metadata (`source`, `page`, `file_type`).
4. **Embedding Generation (`src/vector_store.py`):** `add_documents()` filters empty chunks and `None` metadata fields, then calls `store.add_documents(valid_docs)`, which internally invokes `HuggingFaceEmbeddings("sentence-transformers/all-MiniLM-L6-v2")` on CPU to turn each chunk into a numeric vector.
5. **Storing in ChromaDB (`src/vector_store.py`):** Chroma persists vectors + text + metadata to disk inside `chroma_db/` (`chroma.sqlite3` + HNSW binary files).
6. **User Asks a Question (`app.py` -> `src/graph.py`):** Either via bottom `st.chat_input` or clicking one of the 3 suggestion cards on the welcome screen, `app.py` sends `question` and the cached Chroma `store` to `graph.run_assistant()`. (Assuming LangGraph classifies it as `rag_qa`, it calls `rag_chain.answer_question()`.)
7. **Similarity Search (`src/vector_store.py`):** `similarity_search(query, k=4)` embeds the user question with the exact same `all-MiniLM-L6-v2` model and asks Chroma for the `k=4` nearest document chunks.
8. **Prompt Construction (`src/rag_chain.py`):** If no chunks are returned, `answer_question()` immediately returns `NO_CONTEXT_MESSAGE` without calling Groq. Otherwise `format_context()` builds `[Source: vpn_guide.pdf, Page 2]\n...` blocks and fills `RAG_PROMPT` (`"Answer using ONLY the provided context..."`).
9. **LLM Generation (`src/rag_chain.py`):** `chat_model.invoke(messages)` calls Groq (`openai/gpt-oss-20b` at `temperature=0.0`). Errors are caught and raised as clear `RuntimeError("Groq API call failed: ...")` messages.
10. **Source Citations (`src/rag_chain.py` -> `app.py`):** `extract_sources()` builds deduplicated dicts (e.g., `{"source": "vpn_guide.pdf", "page": 2, "file_type": "pdf"}`), and `render_sources()` displays them under the assistant reply in bordered grid cards (`vpn_guide.pdf` + `Page 2` or `TXT document`).

### B. LangGraph Workflow

```mermaid
flowchart TD
    S["START"] --> C["classify_question (Groq LLM)"]
    C -->|"intent == rag_qa (default)"| R["rag_node -> rag_chain.answer_question()"]
    C -->|"intent == create_ticket"| T["ticket_node -> MCP create_support_ticket()"]
    R --> E["END"]
    T --> E
```

- **What is LangGraph?** A state-machine graph engine where each processing step is a **node** that reads/updates a shared state dictionary, and **edges** control what runs next.
- **`AgentState` (`TypedDict, total=False`):** The shared dictionary flowing from node to node (`question`, `intent`, `answer`, `sources`, `retrieved_docs`, `needs_ticket`, `ticket_details`). `total=False` means nodes can return partial updates (e.g., `classify_question` returns just `{"intent": ...}`, and LangGraph merges it into state).
- **Classifier (`classify_question`):** Formats `CLASSIFIER_PROMPT` telling Groq to output `"create_ticket"` ONLY for explicit ticket/escalation requests, and `"rag_qa"` for everything else. If the reply string contains `"create_ticket"`, intent becomes `"create_ticket"`; any ambiguous reply defaults safely to `"rag_qa"`.
- **Nodes & Edges:**
  - `START` -> `classify_question` (fixed entry edge via `add_edge`).
  - `classify_question` -> `route_question` (conditional edge via `add_conditional_edges`) returns `"ticket_node"` or `"rag_node"`.
  - `rag_node` calls `answer_question()` cleanly without duplicating RAG code (`needs_ticket=False`).
  - `ticket_node` builds fields and calls MCP (`needs_ticket=True`).
  - Both end nodes connect via `add_edge(..., END)`.
- **`build_graph()` and `run_assistant()`:** `build_graph()` defines thin wrapper functions `_classify_step(state)` and `_rag_step(state)` so LangGraph nodes take only `(state)` while still receiving injected `k`, `vector_store`, and `llm` (especially useful for offline tests!). `build_graph()` compiles the workflow (`workflow.compile()`); `run_assistant()` validates inputs (`question` non-empty, `k > 0`) and invokes `graph.invoke({"question": question.strip()})`.

### C. MCP Workflow
- **What is MCP?** Model Context Protocol—a client-server protocol allowing AI systems to list and invoke tools over standard transports like `stdio`.
- **Why use MCP here?** Decouples tool execution from the LangGraph app. Today `mcp_server.py` saves tickets to local JSON; tomorrow you could swap it for a Jira/ServiceNow MCP server without touching `app.py` or `rag_chain.py`.
- **Custom Server (`src/mcp_server.py`):** Instantiates `MCPServer("OpsPilotTickets")` and registers one tool with `@mcp.tool()`:
  - `create_support_ticket(title: str, description: str) -> dict[str, str]`
- **Client-Server Communication (`src/graph.py`):**
  1. `_build_ticket_fields(question)` strips common polite/command prefixes (e.g., `"Please create a ticket for my broken monitor"` -> `"My broken monitor"`), capitalizes the first letter, truncates >80 chars, and keeps the full request as `description`. *(Note: prefixes not in the 18-item tuple, like `"Please create a support ticket because ..."`, stay untouched as the title.)*
  2. `create_ticket_via_mcp()` calls `asyncio.run(_call_create_ticket_async(...))`.
  3. `_call_create_ticket_async()` builds `StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER_PATH)], env=os.environ.copy())`, spawns `mcp_server.py`, opens `stdio_client(server_params)` pipes, opens `ClientSession`, runs `await session.initialize()`, and executes `await session.call_tool("create_support_ticket", arguments=...)`.
- **ID Generation & Persistence (`src/mcp_server.py`):** `generate_ticket_id()` returns `"TKT-" + uuid.uuid4().hex[:8].upper()`. `create_support_ticket()` appends `{"ticket_id", "title", "description", "status": "open", "created_at": UTC ISO}` to existing `load_tickets()` data and saves indented JSON to `OPSPILOT_TICKETS_FILE` (or `data/tickets.json`).
- **Error Handling:** Empty title/description raises `ValueError` inside the server (returned as MCP `result.is_error = True`). `_call_create_ticket_async` checks `result.is_error` and checks that a non-empty `ticket_id` exists in `payload`. `ticket_node` catches exceptions and returns `ticket_details: {"status": "error", ...}` so `app.py` (`has_created_ticket()`) **never** shows a green ticket confirmation card unless creation truly succeeded.

### D. LangSmith Workflow
- **What is LangSmith?** An observability/tracing service for LLM chains and graphs.
- **What is tracing?** Recording a tree of execution steps ("runs") showing inputs, prompts, retrieved chunks, LLM outputs, errors, and timings.
- **What gets traced here?** When enabled, LangGraph (`build_graph`), `ChatPromptTemplate`, `ChatGroq` (`classify_question` and `answer_question`), and `Chroma` retriever calls emit trace spans automatically. (Pure Python helpers like `load_pdf()` or direct file writes in `mcp_server.py` are not decorated with `@traceable`.)
- **How did we configure it?** In `src/config.py`: `configure_langsmith()` sets `LANGSMITH_TRACING = "true"` ONLY if `LANGSMITH_TRACING` is `"true"` AND `LANGSMITH_API_KEY` is non-empty and not `"your_langsmith_api_key_here"`. Otherwise it forces `LANGSMITH_TRACING = "false"` so missing keys never crash the app. (During offline tests, if tracing is enabled in local `.env` without internet, LangSmith logs a non-fatal warning cleanly.)
- **How to view traces:** Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY=<real_key>`, and `LANGSMITH_PROJECT=opspilot-ai` in `.env`, run the app online, ask a question, then log in to LangSmith (`smith.langchain.com`) and open project **`opspilot-ai`**.

### E. RAG Evaluation (`src/evaluation.py`)
- **Why create `evaluation.py`?** Automated unit tests mock the LLM. We also need a way to measure **real end-to-end RAG answer quality** against known test questions without corrupting your real `chroma_db/` or `data/uploads/`.
- **Three Checks Implemented:**
  1. **Relevance (`check_relevance`):** Fraction of `expected_keywords` present (case-insensitive substring match) in the answer. Passes if score `>= 0.6` (`RELEVANCE_THRESHOLD`). Refusals (`NO_CONTEXT_MESSAGE`) automatically fail answerable cases (`0.0`).
  2. **Context Support / Approximate Groundedness (`check_context_support`):** Strips common `_STOP_WORDS` and measures `(answer_content_words ∩ retrieved_context_words) / len(answer_content_words)`. Passes if score `>= 0.5` (`GROUNDEDNESS_THRESHOLD`).
  3. **Citations (`check_citations`):** Confirms `expected_source` (and `expected_page`, if applicable) appears in `result["sources"]`.
- **Isolated Dataset & 4 Evaluation Cases:**
  - `SAMPLE_DOCUMENTS`: 3 synthetic documents (`vpn_guide.pdf` p.2, `mfa_policy.pdf` p.4, `printer_setup.txt`).
  - `EVALUATION_CASES`:
    1. `"How do I connect to the corporate VPN?"` -> expects `"anyconnect"`, `"vpn.company.com"`, `"sso"`, source `vpn_guide.pdf` p.2.
    2. `"How can I reset my Okta MFA token?"` -> expects `"id.company.com"`, `"security settings"`, `"okta verify"`, source `mfa_policy.pdf` p.4.
    3. `"How do I add a network printer on Windows?"` -> expects `"settings"`, `"printers"`, `"add device"`, source `printer_setup.txt`.
    4. `"What is the cafeteria lunch menu today?"` -> `expect_no_context=True` -> passes **only** if `_looks_like_no_context_reply(answer)` is `True` (refusal rather than hallucination).
- **Isolation on Disk:** `run_evaluation()` builds a temporary ChromaDB inside `tempfile.TemporaryDirectory(ignore_cleanup_errors=True)` and clears `SharedSystemClient.clear_system_cache()` + `gc.collect()` in `finally:` so your real `chroma_db/` is never touched and Windows SQLite locks don't mask real errors.
- **What `4/4 passed` means:** Every evaluation question was retrieved, answered with expected keywords, stayed above `0.5` lexical overlap with retrieved text, cited the right file/page, and cleanly declined the out-of-scope question.
- **Limitations:** Explicitly noted in `check_context_support`'s docstring: simple word overlap is **not a true semantic hallucination detector**—rephrasing answers with synonyms lowers the score, whereas inverting meaning (`"Do NOT open AnyConnect"`) while reusing the same words still scores high. Also, CLI live runs (`python -m src.evaluation`) require internet access + `GROQ_API_KEY`.

---

## PART 5 – Why Did We Create the `tests` Folder?

### 5.1 What Is Software Testing & Why `tests/` Exists
Software testing verifies automatically that every module behaves as expected—both on normal inputs ("happy path") and bad inputs (empty files, missing API keys, server errors)—before users encounter bugs. Having a dedicated `tests/` directory keeps test code separate from production `src/` code and lets us re-verify the entire project in one command (`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`) after any edit.

### 5.2 What Is `pytest` vs What This Project Uses
- **`pytest`** is a popular third-party Python testing framework known for concise `assert` statements and fixtures.
- **What OpsPilot AI actually uses:** Python's built-in **`unittest`** library + **`unittest.mock`** + **`streamlit.testing.v1.AppTest`**. We didn't need to install `pytest` into `requirements.txt` because `unittest` comes with Python (and `pytest` can still run `unittest.TestCase` classes if someone prefers it).

### 5.3 Unit Tests vs Integration Tests in Our Repo
- **Unit tests** test one small function/module in isolation using temporary files or mocks (e.g., `test_ingestion.py`, `test_ui_helpers.py`, `test_config.py`, `test_rag_chain.py` with mocked `ChatGroq`).
- **Integration tests** test multiple real components wired together:
  - `test_vector_store.py`: real `HuggingFaceEmbeddings` + real `ChromaDB` persistence/reload + `ingestion.ingest_file`.
  - `test_mcp_server.py` & `test_graph.py`: real subprocess launch of `src/mcp_server.py` communicating via real `stdio_client` + `ClientSession` JSON-RPC protocol writing to a temp `tickets.json`.
  - `test_app.py`: Streamlit's headless `AppTest` simulator executing the real `app.py` script end-to-end across button clicks, file uploads, and page navigation (with `graph.run_assistant` and `vector_store` mocked).

### 5.4 Test Suite Breakdown (`63/63` Tests)
| Test File | Tests | What It Verifies |
|---|---:|---|
| `tests/test_app.py` | 12 | Initial render, API key warning, upload dedup, Q&A + citations, MCP ticket cards + error guard, unique card keys, Dark/Light state preservation, clickable suggestion buttons, Support Tickets KPIs/search/filter/malformed entries, TXT export |
| `tests/test_config.py` | 3 | LangSmith disabled by default, blocked on empty/placeholder key, enabled cleanly on valid key |
| `tests/test_evaluation.py` | 7 | Grounded answer pass, off-topic/refusal relevance fail, hallucination overlap fail, PDF/TXT citation checks, out-of-scope refusal, temp-Chroma report (`4/4`), Windows cleanup error preservation |
| `tests/test_graph.py` | 9 | Question/`k` validation, classifier labels/fallback/errors, `route_question` edge, RAG flow with citations, empty-store fallback, real stdio MCP ticket routing, MCP error & missing-ID guards, `_build_ticket_fields` |
| `tests/test_ingestion.py` | 7 | `Config` defaults, TXT/PDF loading & metadata/page numbers, blank page skipping, splitting with metadata preservation, missing/corrupt/binary/encrypted errors, `ingest_files` error collection |
| `tests/test_mcp_server.py` | 4 | Unique `TKT-...` generation, JSON persistence, empty-input & invalid-JSON errors, live `stdio_client`/`ClientSession` list & tool call |
| `tests/test_rag_chain.py` | 7 | Empty question/`k` validation, retrieval + prompt formatting + citations with mocked `ChatGroq`, deduped sources, empty-store early return, missing API key/model, Groq API exception handling |
| `tests/test_ui_helpers.py` | 8 | Dark & Light palette CSS + Light selector overrides, chat TXT export (populated/empty/no citations), ticket filtering, ticket KPI stats + missing-timestamp handling |
| `tests/test_vector_store.py` | 6 | Real `all-MiniLM-L6-v2` embeddings, Chroma creation + empty input skip, metadata preservation, disk persistence/reload, ingestion-to-search pipeline, `RuntimeError` wrapping |
| **Total** | **63** | **All 63 tests pass (`OK`)** |

### 5.5 Examples from Actual Test Code
1. **Deterministic Retrieval Without Downloads (`tests/test_rag_chain.py`):**  
   `_KeywordEmbeddings` maps keywords like `"vpn"` and `"printer"` to simple 4-float vectors `[1.0, 0.0, 0.0, 0.0]` so `answer_question()` runs real Chroma vector similarity search deterministically with a `MagicMock` LLM (`AIMessage(...)`).
2. **Real Subprocess MCP Protocol Check (`tests/test_mcp_server.py`):**  
   `test_mcp_stdio_client_server_communication()` spawns `src/mcp_server.py` with `OPSPILOT_TICKETS_FILE` pointing to a `TemporaryDirectory`, verifies `list_tools()` returns `["create_support_ticket"]`, calls it over stdio, and verifies `tickets.json` contains the created ticket.
3. **Never Claim Ticket Success on Partial Failure (`tests/test_graph.py`):**  
   `test_ticket_node_handles_mcp_errors_gracefully()` mocks `create_ticket_via_mcp` returning `{"status": "open"}` *without* a `ticket_id`, and mocks `CallToolResult(is_error=True)`, asserting `status == "error"` and `"created successfully" not in answer`.
4. **Windows Temp-Dir Error Preservation (`tests/test_evaluation.py`):**  
   `test_run_evaluation_preserves_real_error_on_windows_cleanup()` mocks a failing LLM (`RuntimeError("Groq API unavailable")`) and confirms `run_evaluation()` re-raises `"Groq API unavailable"` cleanly rather than crashing in `TemporaryDirectory` cleanup with Windows `PermissionError [WinError 32]`.
5. **End-to-End Headless UI Flow (`tests/test_app.py`):**  
   `test_sidebar_navigation_and_theme_toggle_preserve_session_state()` uploads `"faq.txt"`, clicks `process_docs_btn`, submits `"How do I connect to VPN?"`, clicks `theme_toggle_btn` (Dark -> Light), switches `active_page` radio to `"Support Tickets"`, switches back, and asserts both `messages` (`2`) and `indexed_files` (`1`) remained intact.

### 5.6 What `63/63 Passing` Means — And What Tests Cannot Guarantee
- **Bugs caught during development/audit by these tests:** Windows `TemporaryDirectory` Chroma file-lock exception masking, `AttributeError` crash in `render_tickets_page()` if `tickets.json` contains malformed non-dict items (`[null, ...]`), Light Mode missing CSS selectors, duplicate widget keys across multiple chat turns, and accidental ticket confirmation display when `ticket_id` is missing.
- **What `63/63` does NOT guarantee:**
  - Live Groq Cloud API connectivity, latency, rate limits, or exact live LLM wording (Groq calls are mocked in `test_rag_chain`, `test_graph`, `test_evaluation`, `test_app`).
  - Live LangSmith cloud trace delivery (`api.smith.langchain.com` requires internet).
  - Exact visual pixel rendering, fonts, and CSS layout in Chrome/Edge at specific viewport sizes (must still be checked manually in a real browser).
  - Scanned/image-only PDF OCR (not supported by PyPDF text extraction).

---

## PART 6 – Important Code Explanation

### 6.1 `src/config.py` -> `configure_langsmith()`
- **Purpose:** Safely turns LangSmith tracing on or off based on `.env` without exposing keys or crashing when keys are absent.
- **Input parameters:** None (reads `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` via `os.getenv`).
- **Output:** `bool` (`True` if tracing is enabled, `False` otherwise).
- **Step-by-step:**
  1. Checks if `LANGSMITH_TRACING` lowercased equals `"true"`.
  2. Checks that `LANGSMITH_API_KEY` is non-empty and not the `.env.example` placeholder `"your_langsmith_api_key_here"`.
  3. Only if both pass: sets `os.environ["LANGSMITH_TRACING"] = "true"`, ensures `LANGSMITH_PROJECT` defaults to `"opspilot-ai"`, and returns `True`.
  4. Otherwise forces `"false"` and returns `False`.
- **Where called:** Top-level module import in `src/config.py` (`LANGSMITH_TRACING = configure_langsmith()`) and tested in `tests/test_config.py`.
- **Practical example:** A user clones the repo with `.env.example` copied to `.env` and forgets to edit `LANGSMITH_API_KEY`. `configure_langsmith()` sees the placeholder, disables tracing, and lets OpsPilot AI run without LangSmith auth errors.

### 6.2 `src/ingestion.py` -> `load_pdf(file_path: Path)` & `split_documents(...)`
- **Purpose (`load_pdf`):** Extracts readable text page-by-page from a PDF into LangChain `Document` objects with citation metadata.
- **Input / Output:** `Path` -> `list[Document]`.
- **Step-by-step (`load_pdf`):** Opens `PdfReader(str(file_path))`, tries decrypting empty password if encrypted (raises friendly `ValueError` if locked), loops over `reader.pages` (`start=1`), skips blank pages, wraps each page into `Document(page_content=text, metadata={"source": file_path.name, "page": page_number, "file_type": "pdf"})`, and raises `ValueError` if every page was empty.
- **Purpose (`split_documents`):** Splits large documents into overlapping chunks (`chunk_size=1000`, `chunk_overlap=200`) using `RecursiveCharacterTextSplitter`.
- **Where called:** Called by `ingest_file()` -> `ingest_files()` -> `app.py` (`process_uploaded_files`).
- **Practical example:** A 3-page `vpn_handbook.pdf` where page 2 is blank yields 2 `Document`s (`page: 1` and `page: 3`). Splitting page 1 into 2 chunks keeps `metadata={"source": "vpn_handbook.pdf", "page": 1, "file_type": "pdf"}` on both chunks so citations always show the exact page number.

### 6.3 `src/vector_store.py` -> `add_documents(...)` & `similarity_search(...)`
- **Purpose:** Persistently stores document chunks as vectors in ChromaDB and retrieves the top `k` closest matches for a query.
- **Inputs (`similarity_search`):** `query: str`, `k: int = 4`, optional `vector_store`, `persist_directory`, `collection_name`.
- **Output:** `list[Document]` sorted by semantic similarity.
- **Step-by-step:** `add_documents()` calls `_sanitize_documents()` (drops blank docs and `None` metadata fields like `page=None` on TXT files), initializes or reuses `Chroma`, and inserts them. `similarity_search()` validates non-empty query and `k > 0`, calls `store.similarity_search(query.strip(), k=k)`, and wraps low-level errors as `RuntimeError`.
- **Where called:** `app.py` (`process_uploaded_files` calls `add_documents`), `src/rag_chain.py` (`answer_question` calls `similarity_search`), and `src/evaluation.py` (`run_evaluation` calls `add_documents`).
- **Practical example:** Searching `"CorpWiFi authentication problem"` finds the stored chunk `"For CorpWiFi 5GHz issues, forget the network and re-authenticate with your SSO credentials."` from `wifi_help.txt`.

### 6.4 `src/rag_chain.py` -> `answer_question(...)`
- **Purpose:** Runs the core RAG pipeline: retrieve context -> format citations -> prompt Groq -> return grounded answer + unique sources.
- **Inputs:** `question: str`, `k: int = 4`, optional `vector_store`, `llm`, `persist_directory`, `collection_name`.
- **Output:** `dict` with `"question"`, `"answer"`, `"sources"`, `"retrieved_docs"`.
- **Step-by-step:**
  1. Validates non-empty `question` and `k > 0`.
  2. Retrieves `k` chunks via `similarity_search()`.
  3. Formats context with `[Source: file, Page N]` headers via `format_context()`.
  4. If `retrieved_docs` or `context` is empty, immediately returns `NO_CONTEXT_MESSAGE` (`sources: []`) without calling Groq.
  5. Otherwise initializes `get_llm()` (unless injected), renders `RAG_PROMPT`, invokes Groq (`chat_model.invoke()`), extracts clean text, and deduplicates citation entries via `extract_sources()`.
- **Where called:** `src/graph.py` (`rag_node`) and `src/evaluation.py` (`_evaluate_against_store`).
- **Practical example:** When `"What is the guest Wi-Fi password?"` matches nothing in Chroma, `answer_question()` returns `NO_CONTEXT_MESSAGE` at step 4—preventing hallucination and saving an unnecessary API call.

### 6.5 `src/graph.py` -> `build_graph(...)` & `run_assistant(...)`
- **Purpose:** Orchestrates intent routing between document Q&A (`rag_node`) and MCP ticket creation (`ticket_node`).
- **Inputs (`run_assistant`):** `question: str`, `k: int = 4`, optional `vector_store`, `llm`.
- **Output:** Final `AgentState` dictionary (`question`, `intent`, `answer`, `sources`, `retrieved_docs`, `needs_ticket`, `ticket_details`).
- **Step-by-step:**
  1. Validates `question` and `k`.
  2. `build_graph()` wraps `classify_question` and `rag_node` in thin closures (`_classify_step`, `_rag_step`) so LangGraph's runtime only passes `state` while injected `vector_store`/`llm` flow through cleanly.
  3. Registers nodes `classify_question`, `rag_node`, `ticket_node`, wires `START -> classify_question -> conditional(route_question) -> rag_node/ticket_node -> END`, and compiles.
  4. `graph.invoke({"question": question.strip()})` executes the graph and returns the final state.
- **Where called:** `app.py` inside `render_assistant_page()`.
- **Practical example:** Input `"How do I reset my password?"` -> `classify_question` returns `{"intent": "rag_qa"}` -> `route_question` selects `"rag_node"` -> `rag_node` executes `answer_question()` -> returns answer + sources with `needs_ticket=False`.

### 6.6 `src/graph.py` -> `ticket_node(state)` & `_call_create_ticket_async(title, description)`
- **Purpose:** Converts an explicit ticket request into structured fields and calls the MCP server over `stdio`.
- **Inputs / Output:** `AgentState` -> updated `AgentState` (`answer`, `needs_ticket=True`, `ticket_details`, `sources=[]`).
- **Step-by-step:** `_build_ticket_fields()` strips phrases like `"Please create a ticket for "` to produce a clean title (max 80 chars), `_call_create_ticket_async()` spawns `python src/mcp_server.py` with `StdioServerParameters`, opens `stdio_client` + `ClientSession`, calls `"create_support_ticket"`, checks `result.is_error` and `ticket_id`, and `ticket_node()` wraps success or error into friendly state fields.
- **Where called:** Invoked by LangGraph when `route_question` returns `"ticket_node"`.
- **Practical example:** `"Please create a ticket for my broken monitor"` -> `title="My broken monitor"`, `description="Please create a ticket for my broken monitor"` -> MCP tool returns `{"ticket_id": "TKT-1234ABCD", "status": "open", ...}` -> UI shows confirmation card.

### 6.7 `src/mcp_server.py` -> `create_support_ticket(title: str, description: str)`
- **Purpose:** Official `@mcp.tool()` endpoint that validates, creates, and persists local support tickets.
- **Inputs:** `title: str`, `description: str`.
- **Output:** `{"ticket_id", "title", "status": "open", "message"}`.
- **Step-by-step:** Trims and validates non-empty title/description (raises `ValueError` if blank), calls `generate_ticket_id()` (`TKT-` + 8 uppercase hex chars), reads existing tickets from `get_tickets_file()` (`OPSPILOT_TICKETS_FILE` or `data/tickets.json`), appends new ticket dict with UTC `created_at`, writes JSON back, and returns confirmation payload.
- **Where called:** Exposed over MCP `stdio` when `src/mcp_server.py` is run by `src/graph.py` (or directly in `tests/test_mcp_server.py`).

### 6.8 `src/evaluation.py` -> `run_evaluation(...)`
- **Purpose:** Runs all 4 RAG evaluation cases end-to-end against an isolated temporary Chroma database.
- **Inputs:** Optional `cases`, `documents`, `vector_store`, `llm`, `embeddings`, `k: int = 3`.
- **Output:** Summary report dict (`total_cases`, `passed_cases`, `pass_rate`, `avg_relevance_score`, `avg_groundedness_score`, `results`).
- **Step-by-step:** When no custom `vector_store` is passed, creates a `TemporaryDirectory(ignore_cleanup_errors=True)`, indexes `SAMPLE_DOCUMENTS`, calls `answer_question()` + `evaluate_single_result()` on each case, clears Chroma's cache in `finally:`, and builds aggregated pass rate and averages.
- **Where called:** CLI (`.\.venv\Scripts\python.exe -m src.evaluation`) and `tests/test_evaluation.py`.

### 6.9 `src/ui_helpers.py` -> `build_theme_css(dark_mode)`, `format_chat_export(messages)`, `filter_tickets(...)`, `compute_ticket_stats(...)`
- **Purpose:** Keeps UI styling, `.txt` export formatting, ticket search/status filtering, and KPI calculation cleanly separated from `app.py` so they are easy to unit-test without Streamlit.
- **Practical example:** `compute_ticket_stats()` counts total tickets, counts `status == "open"`, parses ISO `created_at` timestamps safely via `_parse_ticket_timestamp()`, and returns `latest_ticket_id` (or `"N/A"` when empty).

### 6.10 `app.py` -> `process_uploaded_files(...)`, `render_assistant_page()`, `render_tickets_page()`
- **Purpose:** Coordinates user interaction in Streamlit without duplicating backend logic.
- **`process_uploaded_files()`:** Computes `sha256` fingerprints against `st.session_state["indexed_files"]`, saves new files to `data/uploads/`, calls `ingestion.ingest_files()`, stores chunks in cached `vector_store`, and only marks files as indexed if they produced `> 0` chunks (so failed files can be retried).
- **`render_assistant_page()`:** Renders the utility bar (`Online` pill + `Export Chat` download button), left-aligned hero banner, clickable suggestion cards when chat is empty, message history with unique `card_prefix` keys (`hist_{msg_idx}`, `live`), `st.chat_input`, and routes typed or clicked prompts to `graph.run_assistant()`.
- **`render_tickets_page()`:** Calls `mcp_server.load_tickets()`, filters out any malformed non-dict entries, displays 3 KPI `st.metric` cards, applies search + status dropdown (`ui_helpers.filter_tickets()`), handles **Refresh**, shows clean empty/no-match cards, and renders ticket cards newest-first.

---

## PART 7 – Complete Architecture

```mermaid
flowchart LR
    User["User Browser"] --> UI["Streamlit UI: app.py + ui_helpers.py"]
    UI -->|"Upload PDF/TXT"| Ing["src/ingestion.py (PyPDF + Text Splitter)"]
    Ing -->|"Chunks"| VS["src/vector_store.py"]
    VS <-->|"all-MiniLM-L6-v2 Embeddings"| Chroma["ChromaDB: chroma_db/"]
    UI -->|"Ask Question / Ticket"| LG["LangGraph: src/graph.py"]
    LG -->|"1. Classify Intent"| Groq["Groq API (openai/gpt-oss-20b)"]
    LG -->|"2a. rag_qa -> rag_node"| RAG["src/rag_chain.py"]
    RAG <-->|"Similarity Search (k=4)"| VS
    RAG -->|"2b. Grounded Prompt"| Groq
    LG -->|"2c. create_ticket -> ticket_node"| MCP["MCP Client -> stdio -> src/mcp_server.py"]
    MCP -->|"Save/Read"| JSON["Local Storage: data/tickets.json"]
    UI -.->|"Read Tickets Dashboard"| MCP
    LG -.->|"Optional Trace Spans"| LS["LangSmith (when enabled in .env)"]
    RAG -.->|"Return Answer + Citations"| UI
    MCP -.->|"Return Ticket Confirmation"| UI
    Eval["CLI Evaluation: src/evaluation.py"] -.->|"Isolated Temp Chroma + Mock/Groq"| RAG
```

**How all pieces connect cleanly:**
1. **`app.py` knows nothing about prompts, chunking math, Chroma internals, or JSON file schemas**—it delegates ingestion to `src/ingestion.py`, storage to `src/vector_store.py`, Q&A & ticket creation to `src/graph.py`, ticket reads to `src/mcp_server.py`, and formatting/CSS to `src/ui_helpers.py`.
2. **`src/graph.py` reuses `src/rag_chain.py`** (`answer_question`) directly rather than rewriting RAG inside LangGraph, and delegates ticket persistence cleanly over the standard **MCP `stdio` protocol** to `src/mcp_server.py`.
3. **LangSmith** (`src/config.py`) observes LangChain/LangGraph calls passively via environment variables—zero pollution inside business logic.

---

## PART 8 – Project Limitations and Future Improvements

### 8.1 Current Real Limitations (Based on Actual Code)
1. **Session-only upload deduplication:** `st.session_state["indexed_files"]` prevents duplicate indexing while your browser tab/server stays alive, but restarting the Streamlit server clears `session_state`, so re-uploading the exact same PDF later adds duplicate chunks into `chroma_db/`.
2. **Text-based PDFs only (no OCR):** `pypdf.PdfReader` cannot extract text from scanned image PDFs (`contains no extractable text` error).
3. **No conversation memory passed to Groq:** `app.py` stores chat history in `st.session_state["messages"]` for display and TXT export, **but** `graph.run_assistant(question=...)` only sends the current single `question`—follow-up pronouns like `"Explain step 2 of that"` are not resolved using previous chat turns.
4. **Local JSON ticket storage with no update/close flow:** `data/tickets.json` works great for single-user demos, not concurrent multi-user writes; also, users cannot close/resolve tickets from the UI yet.
5. **Simple lexical evaluation & non-UI runner:** `src/evaluation.py` relies on exact substring keywords and word-overlap (`check_context_support`), runs from the CLI only, and uses static sample docs rather than live uploaded files.
6. **Two LLM calls on every RAG question:** `classify_question` calls Groq first, and then `answer_question` calls Groq a second time, adding slightly higher latency and token usage.
7. **`README.md` still reflects Day 1:** Needs updating to list LangGraph, MCP, LangSmith, Evaluation, Ticket Dashboard, Export, and Light/Dark UI before GitHub publishing.

### 8.2 Practical Future Improvements (Right-Sized for a Portfolio Project)
1. **Update `README.md`** with accurate architecture diagram, screenshots, setup steps, and Day 1–3 features before publishing on GitHub.
2. **Add cross-session deduplication** by storing file hashes in `chroma_db` metadata or a lightweight local manifest file, plus a "Clear Knowledge Base" / delete document action.
3. **Pass recent chat history** (last 2–3 Q&A turns) into `AgentState` and `CLASSIFIER_PROMPT` / `RAG_PROMPT` for multi-turn follow-up questions.
4. **Add an `update_ticket_status` MCP tool** + "Mark Closed" button on ticket cards so the `"Closed"` dashboard filter has an in-app workflow.
5. **Upgrade ticket title extraction** with either a small LLM call inside `ticket_node` or smarter regex stripping so sentences like `"Please create a support ticket because my laptop is not starting."` turn into `"Laptop is not starting"`.

---

## PART 9 – Interview Preparation

### 9.1 Elevator Pitches (Based on Exact Code)

#### 30-Second Introduction
> "I built **OpsPilot AI**, an agentic IT support assistant using Python, Streamlit, LangChain, LangGraph, ChromaDB, Groq, and MCP. Users upload internal PDF or TXT IT guides, which are chunked and stored locally in ChromaDB using HuggingFace embeddings. When a user asks a question, LangGraph classifies the intent and routes it either to a grounded Groq RAG pipeline that answers with exact filename and page citations, or to a custom local MCP server tool that creates and tracks support tickets in a live dashboard."

#### 1-Minute Project Explanation
> "**OpsPilot AI** solves two everyday IT helpdesk problems: employees wasting time hunting through internal PDFs, and generic chatbots hallucinating wrong steps or failing to log tickets.
> On the backend, `src/ingestion.py` extracts PDF/TXT text with `pypdf` and splits it into `1000`-character chunks with `200`-character overlap. `src/vector_store.py` embeds those chunks locally with `sentence-transformers/all-MiniLM-L6-v2` and saves them in ChromaDB.
> When a query arrives from Streamlit, `src/graph.py` runs a LangGraph state machine (`classify_question` -> conditional `route_question`): normal queries go to `rag_node` (`src/rag_chain.py`), which searches Chroma and prompts Groq (`openai/gpt-oss-20b`) strictly from retrieved context—refusing politely if nothing relevant is found. Explicit ticket requests route to `ticket_node`, which invokes `create_support_ticket` on our custom MCP server (`src/mcp_server.py`) over `stdio` and persists tickets in JSON. I also added optional LangSmith tracing, a 4-case RAG evaluator, Light/Dark mode UI with ticket dashboard and TXT chat export, and 63 automated `unittest` + `AppTest` checks."

#### 3-Minute Detailed Explanation
Walk through in 5 crisp blocks:
1. **Problem & Goals:** Grounded IT self-service + automated ticket creation, built incrementally with clean separation between UI (`app.py`), helpers (`ui_helpers.py`), ingestion/vector DB, RAG, graph routing, MCP tool server, and evaluation.
2. **Data & RAG Pipeline:** Upload -> SHA-256 session deduplication -> `pypdf` / `cp1252`-safe TXT reading -> `RecursiveCharacterTextSplitter(1000, 200)` -> local HuggingFace embeddings -> persistent ChromaDB -> top-4 retrieval -> strict system prompt -> deduplicated citations `(source, page)`.
3. **Agentic Routing & MCP Tooling:** Why LangGraph (`AgentState`, conditional edges, reusing existing `answer_question()`) + why MCP (`MCPServer` over `stdio` via `StdioServerParameters` and `ClientSession`, strict `is_error` and `ticket_id` validation before rendering a green confirmation card).
4. **Frontend, Observability & Evaluation:** Streamlit UI with `st.session_state` preservation across Dark/Light CSS toggle & page switches, Support Tickets Dashboard (`compute_ticket_stats`, `filter_tickets`), TXT export, env-driven LangSmith tracing (`configure_langsmith()`), and isolated temporary-Chroma evaluation (`run_evaluation()` checking relevance, lexical overlap, citations, and out-of-scope refusal).
5. **Testing & Engineering Rigor:** Mention all 63 automated `unittest` tests (`unittest.mock` for Groq, real local Chroma + HF tests, real MCP stdio tests, Streamlit `AppTest`), plus a real bug you caught and fixed (Windows `TemporaryDirectory` Chroma SQLite lock masking exceptions in `evaluation.py`, and malformed JSON guard in the ticket dashboard).

---

### 9.2 20 General Technical Interview Questions & Answers

1. **Q: Why did you separate the backend into `src/` modules instead of putting everything in `app.py`?**  
   **A:** Keeping ingestion, vector storage, RAG, LangGraph, MCP, and evaluation in separate modules makes the code easy to read, lets `src/evaluation.py` and `src/graph.py` reuse `answer_question()` cleanly, and lets us unit-test backend logic without launching Streamlit.
2. **Q: What happens inside Streamlit when a user clicks a button or submits a chat message?**  
   **A:** Streamlit reruns `app.py` from top to bottom. State like `messages`, `indexed_files`, `dark_mode`, and `active_page` persists in `st.session_state`, while the Chroma store and embedding model stay cached across reruns via `@st.cache_resource`.
3. **Q: How did you prevent duplicate document indexing when Streamlit reruns?**  
   **A:** `process_uploaded_files()` computes a SHA-256 hash of each uploaded file's bytes (`f"{safe_name}:{file_hash}"`) and skips files already recorded in `st.session_state["indexed_files"]`. Files that fail to produce chunks are not recorded so users can fix and retry them.
4. **Q: Why did you choose `temperature=0.0` for `ChatGroq`?**  
   **A:** In IT support and intent classification, consistency and factual accuracy matter more than creativity. `temperature=0.0` makes responses deterministic and reduces off-context drift.
5. **Q: How do you protect API keys in this project?**  
   **A:** Keys live in `.env` (loaded by `python-dotenv` in `src/config.py`), `.gitignore` excludes `.env`, `.env.example` holds only safe placeholders, and both `get_llm()` and `configure_langsmith()` reject placeholder values instead of making failing auth calls.
6. **Q: Why does `src/config.py` define `ensure_directories()`?**  
   **A:** On a fresh clone (`data/uploads/` and `chroma_db/` are gitignored), `ensure_directories()` creates those folders on demand with `mkdir(parents=True, exist_ok=True)` so the app never crashes with `FileNotFoundError`.
7. **Q: How do you handle character encoding issues in uploaded `.txt` files on Windows?**  
   **A:** `load_txt()` rejects files containing null bytes (`\x00`), then `_decode_text_bytes()` tries `"utf-8-sig"` (handling BOM markers) followed by `"cp1252"` (standard Windows ANSI encoding).
8. **Q: Why does `src/vector_store.py` have `_sanitize_documents()`?**  
   **A:** Two reasons: it drops whitespace-only chunks, and it strips keys whose value is `None` from `metadata` because Chroma rejects `None` metadata values (and TXT documents don't have page numbers).
9. **Q: What if `GROQ_API_KEY` is missing when a user tries to ask a question?**  
   **A:** In the sidebar, `has_groq_api_key()` displays a friendly warning banner. If the user submits a question anyway and Chroma returns no matches, `answer_question()` returns `NO_CONTEXT_MESSAGE`; if context exists, `get_llm()` raises a clean `ValueError` which `app.py` catches and shows inside `st.error(...)` instead of crashing the UI.
10. **Q: Why did you configure `.streamlit/config.toml` AND also write `build_theme_css()` in `src/ui_helpers.py`?**  
    **A:** `.streamlit/config.toml` sets the default Dark SaaS palette, typography (`Inter`, `JetBrains Mono`), and radii. Streamlit does not allow Python callbacks to swap `config.toml` sections dynamically at runtime, so clicking our sidebar Moon/Sun button injects Light or Dark CSS variables cleanly via `st.html()` without resetting `st.session_state`.
11. **Q: Why did you use high-specificity CSS selectors like `.stApp [data-testid="stSidebar"] ...` in `build_theme_css()`?**  
    **A:** Lazy-loaded Streamlit components inject Emotion `<style>` rules dynamically with `(0,1,0)` specificity after `st.html` runs. Prefixing selectors with `.stApp`, `[data-testid="stSidebar"]`, or `body div[data-testid="stSelectboxVirtualDropdown"]` ensures our Light Mode overrides win cleanly over Dark-base Emotion styles.
12. **Q: How did you prevent `StreamlitDuplicateElementKey` errors in the chat interface?**  
    **A:** `render_assistant_message_body()` and `render_sources()` accept a `card_prefix` argument (`hist_{msg_idx}` for saved messages and `"live"` for the current reply), giving every citation and ticket card a unique key.
13. **Q: How does Chat Export work cleanly even when the conversation is empty?**  
    **A:** `export_slot.download_button(...)` is disabled while `st.session_state["messages"]` is empty (`disabled=not bool(current_messages)`), and `ui_helpers.format_chat_export([])` safely returns a header + `"No messages in this conversation."` instead of crashing.
14. **Q: How does `compute_ticket_stats()` handle tickets missing `created_at` timestamps?**  
    **A:** `_parse_ticket_timestamp()` falls back to `datetime.min` (UTC), and `compute_ticket_stats()` uses `>=` when comparing timestamps so tickets lacking timestamps fall back to list order (newest appended last).
15. **Q: What happens if `data/tickets.json` contains malformed data?**  
    **A:** `mcp_server.load_tickets()` raises `ValueError` if the JSON root is not a list (shown nicely in `st.error` on the dashboard), and `render_tickets_page()` filters `[t for t in raw_tickets if isinstance(t, dict)]` so a stray `null` or string item never triggers an `AttributeError`.
16. **Q: Why did you pass an explicit `text_alignment="left"` and reset `margin-bottom: 0` on hero containers?**  
    **A:** Streamlit applies `margin-bottom: -1rem` on `[data-testid="stMarkdownContainer"]` and `[data-testid="stCaptionContainer"]`, expecting `1rem` `<p>`/`h1` margins to cancel it out. Removing `<p>`/`h1` bottom margins without resetting the container caused text to pull downward and clip near the hero banner border.
17. **Q: How did the Groq model get configured cleanly across `.env.example`, `src/config.py`, and `src/rag_chain.py`?**  
    **A:** `config.py` sets `GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")` as default, and `get_llm()` checks explicit argument -> live env var `GROQ_MODEL` -> `config.GROQ_MODEL`, avoiding hardcoded model strings scattered across files.
18. **Q: What does `_extract_response_text()` in `src/rag_chain.py` handle?**  
    **A:** LangChain chat model `response.content` is usually a `str`, but some providers/versions can return a `list` of content blocks or dicts (`{"text": ...}`). `_extract_response_text()` normalizes both safely into plain text.
19. **Q: Why are clickable suggested questions routed through `active_prompt = typed_prompt or selected_suggestion`?**  
    **A:** Reusing one execution block guarantees clicking a suggestion button triggers the exact same LangGraph + RAG/MCP pipeline, spinner, citation rendering, and `session_state["messages"]` storage as typing in `st.chat_input`.
20. **Q: Why is `chroma_db/`, `data/uploads/`, and `data/tickets.json` in `.gitignore`?**  
    **A:** Binary vector indexes, user-uploaded PDFs (like `new_resume.pdf`), and demo tickets are runtime data—not source code—so excluding them keeps the GitHub repository clean and avoids leaking personal documents.

---

### 9.3 10 Questions Specifically About RAG

1. **Q: Walk me through what happens from PDF upload to final cited answer.**  
   **A:** PDF -> `pypdf` extracts per-page text + `{source, page, file_type}` -> `RecursiveCharacterTextSplitter(1000, 200)` splits pages -> `HuggingFaceEmbeddings` embeds chunks -> `ChromaDB` persists them -> question embeds -> `similarity_search(k=4)` fetches top 4 chunks -> `format_context` adds `[Source: ..., Page ...]` headers -> `RAG_PROMPT` + `ChatGroq` generates answer -> `extract_sources` deduplicates citations -> Streamlit displays answer + source cards.
2. **Q: Why did we use `CHUNK_SIZE=1000` and `CHUNK_OVERLAP=200`?**  
   **A:** `1000` characters gives enough context for a full troubleshooting step without stuffing too much noise into the prompt. A `200`-character overlap keeps sentences/steps that span a split boundary readable in at least one chunk.
3. **Q: Why `RecursiveCharacterTextSplitter` instead of fixed-character slicing?**  
   **A:** Fixed slicing breaks words mid-sentence. `RecursiveCharacterTextSplitter` tries `"\n\n"` (paragraphs), then `"\n"` (lines), then `" "` (words), keeping logical sections intact as much as possible.
4. **Q: How does OpsPilot AI avoid hallucinating when a question isn't in the uploaded documents?**  
   **A:** Two layers: (1) if `similarity_search()` returns empty (e.g., empty Chroma store), `answer_question()` immediately returns `NO_CONTEXT_MESSAGE` without calling Groq; (2) `RAG_PROMPT` instructs Groq to answer *only* from `{context}` and otherwise reply with `NO_CONTEXT_MESSAGE`.
5. **Q: What happens if a Chroma store already has some documents (e.g., VPN guide) and the user asks about `"cafeteria lunch menu"`?**  
   **A:** Notice how Chroma similarity search works! Even when nothing is truly relevant, Chroma still returns the `k` closest vectors if the DB is non-empty! Layer 2 (`RAG_PROMPT`'s strict system instruction) makes the LLM look at the VPN chunks, see they don't answer the lunch question, and respond with `NO_CONTEXT_MESSAGE`.
6. **Q: How are source citations constructed and deduplicated?**  
   **A:** `extract_sources()` iterates over retrieved `Document`s, builds a `(source_name, page)` tuple key in a `seen` set so two chunks from `vpn_guide.pdf` Page 2 only produce one citation entry while preserving order.
7. **Q: Why do TXT citations show `"TXT document"` instead of a page number?**  
   **A:** Plain text files don't have pages, so `load_txt()` sets `metadata={"source": name, "file_type": "txt"}` with no `"page"` key, and `render_sources()` falls back to `f"{file_type} document"` when `page is None`.
8. **Q: Why did `test_rag_chain.py` inject `_KeywordEmbeddings` instead of using `all-MiniLM-L6-v2`?**  
   **A:** Using tiny deterministic keyword embeddings keeps `test_rag_chain.py` fast, completely offline, and predictable (`k=1` always pulls the exact expected doc), while `test_vector_store.py` verifies the real HuggingFace embedding model separately.
9. **Q: What happens if a PDF is scanned images only or password-protected?**  
   **A:** `load_pdf()` checks `reader.is_encrypted` (failing gracefully if locked) and raises `ValueError("PDF '...' contains no extractable text.")` if `extract_text()` yields nothing—which `app.py` surfaces as an ingestion error notice instead of adding empty vectors.
10. **Q: Why is `k=4` in `rag_chain.py` and `k=3` in `evaluation.py`?**  
    **A:** Both are simple top-`k` defaults kept configurable via parameter `k`: `4` chunks give broad coverage in real multi-document user queries, while `3` matches our small 3-document evaluation set nicely.

---

### 9.4 10 Questions Specifically About LangGraph and MCP

1. **Q: Why use LangGraph when our workflow only has two branches?**  
   **A:** A simple `if/else` wouldn't give us a typed shared `AgentState`, modular nodes, native LangSmith graph span visualization, or clean extensibility to add more nodes (like multi-step diagnostics or confirmation prompts) later without rewriting UI code.
2. **Q: Walk through `AgentState` and how state updates flow across nodes.**  
   **A:** `AgentState` is a `TypedDict(total=False)`. `run_assistant()` seeds `{"question": ...}`; `classify_question()` returns `{"intent": "rag_qa" | "create_ticket"}` which merges into state; `rag_node()` or `ticket_node()` adds `answer`, `sources`, `retrieved_docs`, `needs_ticket`, and `ticket_details`; `END` returns the full merged dictionary.
3. **Q: What happens if the classifier LLM outputs unexpected text like `"maybe a guide"`?**  
   **A:** `classify_question()` checks `if "create_ticket" in reply:` and otherwise defaults safely to `"rag_qa"`. That ensures accidental ticket creation doesn't happen unless Groq explicitly outputs `create_ticket`.
4. **Q: Why do `build_graph()` nodes use `_classify_step` and `_rag_step` wrapper functions?**  
   **A:** LangGraph expects node callables to accept only `(state)`. Wrapper closures capture optional `k`, `vector_store`, and `llm` arguments passed to `build_graph()`, which lets tests inject mocked LLMs and temporary Chroma stores cleanly without global variables.
5. **Q: What is MCP and why didn't `ticket_node` just import `create_support_ticket` directly as a Python function?**  
   **A:** Calling a Python function works in a monolith, but MCP standardizes tool discovery (`list_tools`) and execution (`call_tool`) over a protocol boundary (`stdio`). Running `mcp_server.py` as an external tool server proves the assistant can interact with decoupled tools cleanly and can later integrate external MCP tools without changing the graph.
6. **Q: Explain `StdioServerParameters`, `stdio_client`, and `ClientSession`.**  
   **A:** `StdioServerParameters` defines *what* command to launch (`sys.executable`, `[".../src/mcp_server.py"]`, `env`); `stdio_client` starts that subprocess and provides async `read_stream` and `write_stream` pipes over standard input/output; `ClientSession` speaks the MCP JSON-RPC protocol over those pipes (`initialize()`, `list_tools()`, `call_tool()`).
7. **Q: Why does `create_ticket_via_mcp()` use `asyncio.run(...)`?**  
   **A:** The official MCP Python client (`stdio_client` and `ClientSession`) is asynchronous (`async`/`await`), whereas LangGraph's compiled `graph.invoke(...)` call in our Streamlit app runs synchronously. `asyncio.run()` executes the async MCP coroutine cleanly and returns the resulting `dict`. *(In a single-threaded Streamlit request, no event loop is running on the script thread.)*
8. **Q: How does `ticket_node` ensure a failed MCP tool call is never shown as a success?**  
   **A:** `_call_create_ticket_async()` checks `if result.is_error: raise RuntimeError(...)`, parses `result.structured_content` (or text JSON), and verifies `ticket_id` is non-empty. `ticket_node()` catches any error and returns `ticket_details={"status": "error", ...}`. Finally, `app.py` checks `has_created_ticket()` (`bool(ticket_id) and status != "error"`) before drawing the green ticket card.
9. **Q: How does `_build_ticket_fields()` build ticket titles, and what edge case exists?**  
   **A:** It strips 18 common prefixes like `"please "` and `"create a ticket for "`, capitalizes the remaining phrase, truncates over 80 chars, and preserves the full user text as `description`. Edge case: phrasing not in that tuple (e.g., `"Please create a support ticket because ..."`) leaves `"Create a support ticket because ..."` as the title.
10. **Q: How do tests prevent MCP tests from polluting your real `data/tickets.json`?**  
    **A:** `mcp_server.get_tickets_file()` checks `OPSPILOT_TICKETS_FILE` first; both `test_mcp_server.py` and `test_graph.py` set `OPSPILOT_TICKETS_FILE` to a temporary directory path passed down via `os.environ.copy()` inside `StdioServerParameters`.

---

### 9.5 Questions About ChromaDB, Embeddings, Groq, and LangSmith

1. **Q: Why use embeddings instead of simple SQL `LIKE` keyword search?**  
   **A:** Keyword search fails when words differ (asking about `"authentication timeout"` vs a document saying `"sign in failed with SSO"`). `all-MiniLM-L6-v2` maps semantically similar meanings near each other in vector space.
2. **Q: Where are embeddings computed in our project—cloud or local?**  
   **A:** Locally on CPU via `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`). Only LLM generation (`ChatGroq`) goes to the cloud.
3. **Q: How does ChromaDB persistence work across app restarts?**  
   **A:** `Chroma(..., persist_directory="chroma_db")` writes metadata/collections to `chroma.sqlite3` and vector graphs to binary `.bin` files in `chroma_db/`, so reloading `get_vector_store()` reads previously indexed documents immediately (`test_persistence_and_reloading` proves this).
4. **Q: Why did you choose Groq (`openai/gpt-oss-20b`)?**  
   **A:** Groq provides low-latency hosted LLM inference accessible via a free developer tier and LangChain's `ChatGroq` wrapper, making multi-step RAG + classification responsive in Streamlit.
5. **Q: How does LangSmith tracing work without `@traceable` decorators in `rag_chain.py`?**  
   **A:** LangChain Core and LangGraph natively inspect `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` environment variables and automatically emit traces for `StateGraph`, `ChatPromptTemplate`, and `ChatGroq` runs.
6. **Q: What happens if LangSmith tracing is enabled in `.env` while offline?**  
   **A:** During testing we observed LangSmith's background client logs a `LangSmithConnectionError` warning with masked credentials and falls back gracefully without crashing the core RAG or MCP execution.

---

### 9.6 Questions About Testing and Evaluation

1. **Q: How do you test an LLM application without spending money or requiring internet during `unittest`?**  
   **A:** We inject `llm=mock_llm` (`MagicMock` returning `AIMessage(...)`) into `answer_question()`, `classify_question()`, `run_assistant()`, and `run_evaluation()`, and patch `graph.run_assistant` in `tests/test_app.py`.
2. **Q: How did you test Streamlit UI state and buttons without Selenium or Playwright?**  
   **A:** Using Streamlit's official `AppTest.from_file("app.py")` in `tests/test_app.py`, which runs the app in-process and lets us upload files, click buttons, switch radios, type search queries, and inspect `at.session_state`, `at.main.markdown`, `at.html`, and `at.exception`.
3. **Q: Why did `evaluation.py` need `ignore_cleanup_errors=True` and `SharedSystemClient.clear_system_cache()` on Windows?**  
   **A:** Chroma holds memory-mapped/SQLite locks (`data_level0.bin`) on Windows until cleared and garbage-collected. Without clearing cache and setting `ignore_cleanup_errors=True`, any mid-evaluation exception (like an offline `Groq API call failed`) kept handles alive in the traceback and caused `PermissionError [WinError 32]` during `TemporaryDirectory` cleanup—masking the true error.
4. **Q: How do you evaluate out-of-scope questions in `src/evaluation.py`?**  
   **A:** Case 4 (`"What is the cafeteria lunch menu today?"`) sets `expect_no_context=True`. `evaluate_single_result()` passes all three metrics *only* when the LLM's reply matches `_looks_like_no_context_reply()` (`"do not contain enough information..."`); if the LLM invents a lunch menu, it fails.
5. **Q: What is the weakness of word-overlap groundedness (`check_context_support`)?**  
   **A:** It checks vocabulary overlap, not factual truth or negation. Paraphrasing accurately with synonyms lowers the score, while contradicting the document (`"Do NOT open Cisco AnyConnect"`) can still score high.

---

### 9.7 Common Interviewer Follow-Up Questions

- **"If a user asks `'My Wi-Fi is broken and I can't work, please help'`, which branch does LangGraph pick?"**  
  *Answer:* `CLASSIFIER_PROMPT` reserves `create_ticket` strictly for *explicit* requests to open/log/create/submit a ticket. `"Please help"` classifies as `rag_qa` and searches Wi-Fi troubleshooting guides first.
- **"What happens if the user asks to create a ticket when `GROQ_API_KEY` is valid, or when ChromaDB is completely empty?"**  
  *Answer:* Ticket creation does *not* depend on ChromaDB at all (`ticket_node` bypasses `answer_question()` completely!), though `classify_question` still needs Groq (`GROQ_API_KEY`) to decide `create_ticket`.
- **"Could an attacker pass `../../secret` as an uploaded filename?"**  
  *Answer:* `app.py` sanitizes uploaded filenames with `Path(uploaded_file.name).name`, stripping any directory traversal segments before saving under `data/uploads/`.
- **"If two Streamlit users click 'Create Ticket' at the exact same millisecond, what happens to `data/tickets.json`?"**  
  *Answer:* Honestly, `load_tickets()` + `save_tickets()` is plain JSON read-modify-write without file locking or a database transaction—fine for a single-user local portfolio demo, and migrating to SQLite/PostgreSQL is the natural next step for multi-user concurrency.

---

## PART 10 – Final Learning Roadmap

### 10.1 Learn Concepts in This Order
1. Python basics used heavily here: `Path`, dictionaries/`TypedDict`, `try/except/finally`, `with` context managers, env vars (`os.getenv`), `json`, basic `async/await`.
2. Vector embeddings & cosine/semantic similarity (`all-MiniLM-L6-v2` + ChromaDB).
3. RAG pipeline (load -> chunk with overlap -> embed -> retrieve top-`k` -> grounded prompt -> citations).
4. LangGraph state machines (`StateGraph`, `START`, `END`, conditional routing).
5. MCP tool protocol (`MCPServer`, `@mcp.tool`, `stdio_client`, `ClientSession`).
6. Streamlit execution model (full script rerun, `st.session_state`, `@st.cache_resource`) & CSS theming basics.
7. Testing & observability (`unittest`, `MagicMock` / `patch`, `AppTest`, LangSmith env tracing, basic RAG evaluation).

### 10.2 Study Project Files in This Order
1. [config.py](file:///d:/Vikas%20Tarange/Vikas%20Tarange/OpsPilot-AI/src/config.py) & [.env.example](file:///d:/Vikas%20Tarange/Vikas%20Tarange/OpsPilot-AI/.env.example) (15 min)
2. [ingestion.py](file:///d:/Vikas%20Tarange/Vikas%20Tarange/OpsPilot-AI/src/ingestion.py) (20 min)
3. [vector_store.py](file:///d:/Vikas%20Tarange/Vikas%20Tarange/OpsPilot-AI/src/vector_store.py) (20 min)
4. [rag_chain.py](file:///d:/Vikas%20Tarange/Vikas%20Tarange/OpsPilot-AI/src/rag_chain.py) (30 min)
5. [mcp_server.py](file:///d:/Vikas%20Tarange/Vikas%20Tarange/OpsPilot-AI/src/mcp_server.py) (15 min)
6. [graph.py](file:///d:/Vikas%20Tarange/Vikas%20Tarange/OpsPilot-AI/src/graph.py) (35 min)
7. [ui_helpers.py](file:///d:/Vikas%20Tarange/Vikas%20Tarange/OpsPilot-AI/src/ui_helpers.py) (focus first on `format_chat_export`, `filter_tickets`, `compute_ticket_stats`; skim CSS later) (20 min)
8. [app.py](file:///d:/Vikas%20Tarange/Vikas%20Tarange/OpsPilot-AI/app.py) (35 min)
9. [evaluation.py](file:///d:/Vikas%20Tarange/Vikas%20Tarange/OpsPilot-AI/src/evaluation.py) (20 min)
10. `tests/` (read `test_rag_chain.py`, `test_graph.py`, `test_mcp_server.py`, and `test_app.py`) (30 min)

### 10.3 Top Functions You Must Know Cold (Without Looking at Code)
- `ingest_files()` / `split_documents()` (`src/ingestion.py`)
- `add_documents()` / `similarity_search()` (`src/vector_store.py`)
- `answer_question()` / `extract_sources()` (`src/rag_chain.py`)
- `classify_question()` / `route_question()` / `ticket_node()` / `build_graph()` / `run_assistant()` (`src/graph.py`)
- `create_support_ticket()` (`src/mcp_server.py`)
- `process_uploaded_files()` / `render_assistant_page()` / `render_tickets_page()` (`app.py`)

### 10.4 What You Can Treat as Optional in Fresher Interviews
- Exact CSS custom property names (`--opspilot-*`), Emotion `(0,1,0)` selector specificity rules, and Streamlit `margin-bottom: -1rem` layout overrides inside `build_theme_css()` (knowing *why* CSS variables & `:root` overrides were needed conceptually is more than enough!).
- Inline SVG markup inside `app.py` (`SIDEBAR_BRAND_HTML`, `HERO_BOT_HTML`, `WELCOME_HTML`).
- Low-level MCP wire serialization internals (`StdioServerParameters` pipes suffice at a conceptual level).
