# Research Assistant With Memory

An AI-powered research workspace that lets users ingest multiple website URLs into a persistent vector knowledge base, ask grounded questions across all sources with citations, maintain multi-turn conversations with cross-chat personal memory, compare sources for agreements and contradictions, and generate and export structured 12-section research reports as PDF or Markdown.

## 1. Problem Statement & Overview

**Problem Statement:** *"Drop URLs, ask questions across all of them like they are one document."*

Researchers often collect information across many web pages and lose track of where claims came from or how sources agree and conflict. **Research Assistant With Memory** solves this by:
- Validating, scraping, cleaning, chunking, and embedding web URLs into a user-isolated `pgvector` knowledge base in Supabase.
- Supporting both synchronous FastAPI ingestion and asynchronous **Make.com** webhook-orchestrated ingestion.
- Generating answers grounded in retrieved source chunks, with validated citations linked to retrieved source chunks and an explicit insufficient-context fallback (`"The requested information was not found in your ingested sources."`).
- Persisting multi-turn conversations and extracting durable personal memory across chats, separated from factual research evidence.
- Comparing multiple sources and synthesizing grounded 12-section academic research reports with downloadable PDF and Markdown exports.

## 2. Implemented Features

- **Authentication & User Isolation:** Supabase Auth JWT verification via JWKS (`ES256` / `RS256`) and legacy `HS256`, paired with Supabase Row-Level Security (RLS) on all user tables and `SECURITY INVOKER` RPCs.
- **URL Source Management & Ingestion:**
  - SSRF-hardened URL validation (DNS pinning, private/loopback/metadata IP blocking, redirect re-validation, `robots.txt` check, streaming byte limits).
  - Synchronous FastAPI pipeline (`MAKE_INGEST_ENABLED=false`) or asynchronous Make.com pipeline (`MAKE_INGEST_ENABLED=true`, returning HTTP `202 Accepted` with `job_id`).
  - Atomic chunk replacement (`replace_source_chunks`) and stale-job protection (`active_job_id`).
- **Grounded RAG Q&A:** Single-query 1536-dim vector retrieval (`rag_match_count=12`, `rag_match_threshold=0.45`), untrusted-source prompt framing, validated citations linked to retrieved source chunks (filtering invalid/duplicate Gemini-selected indexes and returning `[]` when none are valid, without claim-level verification in Q&A), and relevant-passage excerpt extraction (`<= 280` chars).
- **Persistent Conversations & Cross-Chat Personal Memory:** Conversation CRUD, bounded turn history, `Idempotency-Key` support, separate `user_memories` vector table (`1536` dims), automatic memory extraction (`MEMORY_EXTRACTION_ENABLED`), and independent `include_memory` toggle.
- **Multi-Source Comparison & Grounded Reports:**
  - Per-source bounded retrieval (`POST /api/v1/comparisons/retrieve`).
  - Agreement, direct contradiction, contextual difference, and research gap analysis (`POST /api/v1/comparisons/analyze`).
  - 12-section structured research report generation with claim-level grounding verification (`GroundingVerificationService`), report persistence (`public.research_reports`), atomic report idempotency (`007_report_idempotency.sql`), and PDF/Markdown export.
- **Next.js Web Frontend (`frontend/`):** Login/auth callback, Dashboard, Sources vault, AI Assistant with memory controls, Comparisons workspace, Conversations, Reports viewer with PDF/Markdown download, Memory manager, Profile, and Settings.

## 3. Technology Stack

- **Backend:** Python 3.11, FastAPI `0.115.6`, Uvicorn `0.34.0`, Pydantic `2.10.4`, Pydantic Settings `2.7.1`, `httpx 0.28.1`, `google-genai`, `supabase`, `beautifulsoup4`, `lxml`, `tiktoken`, `reportlab`, `pytest 8.3.4`.
- **Database & Auth:** Supabase PostgreSQL + `pgvector` (HNSW cosine index) + Supabase Auth (JWKS `ES256`/`RS256` & `HS256`) + Row-Level Security.
- **Frontend:** Next.js `16.5.1` (App Router), React `19.3.1`, TypeScript `^5`, Tailwind CSS `4.3.3`, `@supabase/supabase-js ^2.120.0`, `lucide-react`.
- **Automation:** Make.com Custom Webhook + HTTP/JSON/Flow Control blueprint (`make/blueprints/url_ingestion_blueprint.json`).

## 4. System Architecture & RAG Workflow

1. **Client (`frontend/`):** Authenticates via Supabase Auth and sends bearer JWT requests to FastAPI (`/api/v1/*`).
2. **Ingestion (`POST /api/v1/sources`):**
   - Validates URL against SSRF rules and checks duplicate URLs (`409 Conflict`).
   - Either runs synchronously in FastAPI (`201 Created`) or dispatches an authenticated, HMAC-signed job to Make.com (`202 Accepted`), which fetches HTML through `/api/internal/make/fetch-url` and posts chunks + embeddings to `/api/internal/make/callback`.
3. **RAG Question Answering (`POST /api/v1/chat/ask`):**
   - Validates optional `source_ids` ownership and loads bounded conversation history if `conversation_id` is supplied.
   - Embeds the user's question with `gemini-embedding-001` (`RETRIEVAL_QUERY`, `1536` dims).
   - Queries `match_document_chunks` (`match_count=12`, `match_threshold=0.45`) and optionally `match_user_memories` (`match_count=5`, `match_threshold=0.55`).
   - Builds a prompt separating `<personal_memory>`, `<conversation_history>`, `<retrieved_sources>` (labeled `[Source 0..N-1]`), and `<user_question>`.
   - Calls Gemini structured JSON generation (`GroundedAnswerPayload`: `answer`, `insufficient_context`, `cited_chunk_indices`).
   - `CitationService` filters `cited_chunk_indices` to valid retrieved bounds (returning `[]` if none are valid) and extracts relevant `<= 280`-char excerpts.

## 5. AI Models & Rationale

| Role | Model | Configuration | Rationale |
| :--- | :--- | :--- | :--- |
| **Embeddings** | `gemini-embedding-001` | `1536` dimensions; `RETRIEVAL_DOCUMENT` (chunks/memories) & `RETRIEVAL_QUERY` (questions) | Produces asymmetric task-tuned embeddings aligned with the `vector(1536)` `pgvector` HNSW schema, avoiding local ML model memory overhead in deployment. |
| **Answer, Comparison & Report Generation** | `gemini-2.5-flash` (code default in `backend/app/core/config.py`) vs. `gemini-flash-lite-latest` (`backend/.env.example` template) | Configured via `GEMINI_MODEL`, `temperature=0.2`, `max_output_tokens=1024`, structured JSON schema (`response_schema`) | Fast, low-latency, cost-efficient Gemini Flash models with native structured JSON output (`GroundedAnswerPayload`, comparison/report/grounding schemas). When `GEMINI_MODEL` is explicitly configured in `backend/.env` or deployment environment variables, it overrides the `config.py` code default. |

## 6. Backend Setup & Execution

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Populate SUPABASE_URL, SUPABASE_ANON_KEY, SUPABASE_SERVICE_ROLE_KEY, GEMINI_API_KEY, etc.
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Run the backend test suite:

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

*(Note: Run `uvicorn` from inside `backend/` so `Settings` loads `backend/.env` via `env_file=".env"`.)*

## 7. Frontend Setup & Execution

```powershell
cd frontend
npm install
# Create frontend/.env.local with NEXT_PUBLIC_SUPABASE_URL, NEXT_PUBLIC_SUPABASE_ANON_KEY, NEXT_PUBLIC_API_BASE_URL
npm run dev
```

Build and lint commands:

```powershell
cd frontend
npm run build
npm run lint
```

The frontend runs on `http://localhost:3000` by default and communicates with the FastAPI backend configured in `NEXT_PUBLIC_API_BASE_URL` (e.g., `http://localhost:8000`).

## 8. Required Environment Variables

### Backend (`backend/.env` — see `backend/.env.example`)

| Variable | Description |
| :--- | :--- |
| `APP_NAME`, `APP_VERSION`, `ENVIRONMENT`, `DEBUG`, `API_V1_PREFIX` | FastAPI metadata, runtime mode (`development`/`production`/`test`), and `/api/v1` prefix. |
| `CORS_ORIGINS` | JSON array of allowed frontend origins (e.g., `["http://localhost:3000"]`). |
| `RATE_LIMIT_ENABLED`, `RATE_LIMIT_REQUESTS_PER_MINUTE`, `RATE_LIMIT_WINDOW_SECONDS` | Sliding-window in-memory rate limiter settings. |
| `SUPABASE_URL`, `SUPABASE_ANON_KEY` | Supabase project base URL and anon/publishable key for user-scoped RLS clients and JWKS auth. |
| `SUPABASE_SERVICE_ROLE_KEY` | Supabase service-role key, used **only** by internal Make.com `/fetch-url` and `/callback` endpoints (never user-facing routes). |
| `SUPABASE_JWT_SECRET`, `SUPABASE_DB_URL` | Optional legacy HS256 JWT secret and direct Postgres connection URL. |
| `GEMINI_API_KEY` | Google Gemini API key for embeddings and generation. |
| `GEMINI_EMBEDDING_MODEL`, `GEMINI_EMBEDDING_DIMENSIONS`, `GEMINI_EMBEDDING_BATCH_SIZE`, `GEMINI_EMBEDDING_TIMEOUT_SECONDS`, `GEMINI_EMBEDDING_MAX_RETRIES` | Embedding model (`gemini-embedding-001`), dimension (`1536`), batching, and retry settings. |
| `GEMINI_MODEL`, `GEMINI_GENERATION_TIMEOUT_SECONDS`, `GEMINI_GENERATION_MAX_RETRIES`, `GEMINI_GENERATION_TEMPERATURE`, `GEMINI_GENERATION_MAX_OUTPUT_TOKENS` | Generation model and inference parameters. |
| `RAG_MATCH_THRESHOLD`, `RAG_MATCH_COUNT`, `RAG_HISTORY_MESSAGE_LIMIT` | Vector search threshold (`0.45`), top-k count (`12`), and conversation history window (`10`). |
| `MEMORY_EXTRACTION_ENABLED`, `MEMORY_DUPLICATE_THRESHOLD`, `MEMORY_CONFLICT_THRESHOLD`, `MEMORY_MATCH_THRESHOLD`, `MEMORY_MATCH_COUNT` | Personal memory extraction toggle and similarity thresholds. |
| `SCRAPER_TIMEOUT_SECONDS`, `SCRAPER_MAX_REDIRECTS`, `SCRAPER_MAX_CONTENT_BYTES`, `SCRAPER_MAX_URL_LENGTH`, `SCRAPER_RESPECT_ROBOTS_TXT` | SSRF-safe web scraper limits. |
| `CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS`, `CHUNK_MIN_TOKENS` | Token-based chunking configuration for synchronous FastAPI ingestion. |
| `MAKE_INGEST_ENABLED` | Enables async Make.com ingestion (`true`) or synchronous FastAPI fallback (`false`). |
| `MAKE_INGEST_WEBHOOK_URL` | Make.com Custom Webhook URL receiving dispatched ingestion jobs. |
| `MAKE_WEBHOOK_API_KEY` | API key sent by FastAPI in the `x-make-apikey` header when calling Make.com. |
| `MAKE_WEBHOOK_SECRET` | Shared secret for HMAC-SHA256 signing (`X-Make-Signature`) and verifying Make.com calls (`X-Make-Secret`). |
| `MAKE_CALLBACK_BASE_URL` | Public base URL of FastAPI so Make.com can reach `/api/internal/make/fetch-url` and `/callback`. |
| `MAKE_WEBHOOK_TIMEOUT_SECONDS` | Timeout (`1.0`–`60.0`s, default `10.0`) for outbound Make.com webhook dispatch. |

### Frontend (`frontend/.env.local`)

| Variable | Description |
| :--- | :--- |
| `NEXT_PUBLIC_SUPABASE_URL` | Supabase project URL for browser authentication (`@supabase/supabase-js`). |
| `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Supabase anon/publishable key for client-side auth sessions. |
| `NEXT_PUBLIC_API_BASE_URL` | Base URL of the FastAPI backend (e.g., `http://localhost:8000`). |

## 9. Database Setup & Migrations

Execute the SQL scripts in `database/migrations/` sequentially in the Supabase SQL Editor:

1. `001_enable_pgvector.sql` — Enables `pgvector` and `pgcrypto` extensions.
2. `002_create_core_tables.sql` — Creates `sources`, `document_chunks` (`vector(1536)`), `conversations`, `messages`, and `research_reports`.
3. `003_vector_index_and_search.sql` — Creates the HNSW cosine index and `match_document_chunks` (`SECURITY INVOKER`).
4. `004_enable_rls_policies.sql` — Enables RLS, ownership policies, and `authenticated` table/RPC grants.
5. `005_atomic_chunk_replacement.sql` — Adds `replace_source_chunks` for atomic chunk + status replacement.
6. `006_user_memories.sql` — Creates `user_memories` (`vector(1536)`), RLS policies, and `match_user_memories`.
7. `007_report_idempotency.sql` — Creates `report_idempotency_keys` and `claim_report_idempotency_key` RPC.
8. `008_source_active_job_id.sql` — Adds `active_job_id UUID` and partial index on `public.sources` for Make.com stale-callback protection.

## 10. Make.com URL Ingestion Automation

This project uses **Make.com** (not n8n) for external URL ingestion orchestration. The exportable scenario blueprint is committed at `make/blueprints/url_ingestion_blueprint.json`.

**Workflow:**
1. FastAPI (`POST /api/v1/sources` or `/reprocess` with `MAKE_INGEST_ENABLED=true`) creates/updates the source as `pending` with a fresh `active_job_id`, returns HTTP `202 Accepted`, and dispatches `{job_id, source_id, user_id, url, mode, fetch_url_endpoint, callback_endpoint}` to Make.com with `x-make-apikey`, `X-Make-Secret`, `X-Make-Timestamp`, and `X-Make-Signature`.
2. Make.com calls `POST /api/internal/make/fetch-url` (`X-Make-Secret`) so FastAPI's SSRF-hardened `WebScraperService` fetches the HTML safely.
3. Make.com extracts `<title>`, strips HTML tags/scripts, validates non-empty and `<= 200`-chunk bounds (`1800`-char chunks, `200`-char overlap), generates `1536`-dim embeddings via Gemini `gemini-embedding-001` (`RETRIEVAL_DOCUMENT`), and aggregates the chunk array.
4. Make.com posts the result to `POST /api/internal/make/callback` (including `is_reprocess`), where FastAPI validates `active_job_id`, normalizes vectors, and atomically stores chunks via `replace_source_chunks`. Every stage has `onerror` handlers using `json:TransformToJSON` to report failures cleanly.

## 11. API Endpoints & Swagger Documentation

Interactive OpenAPI/Swagger documentation is served by FastAPI at:
- Swagger UI: `GET /docs`
- ReDoc: `GET /redoc`
- OpenAPI JSON: `GET /openapi.json`

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health`, `GET /api/v1/health` | Liveness and configuration status (exempt from rate limiting) |
| `POST /api/v1/sources` | Ingest a URL (`201` sync fallback or `202` async Make.com dispatch) |
| `GET /api/v1/sources`, `GET /api/v1/sources/{source_id}` | List user sources or retrieve source detail + chunk count |
| `POST /api/v1/sources/{source_id}/reprocess`, `DELETE /api/v1/sources/{source_id}` | Reprocess or delete a user-owned source |
| `POST /api/v1/chat/ask` | Grounded RAG Q&A with citations, optional `conversation_id`, `include_memory`, and `Idempotency-Key` |
| `POST/GET /api/v1/conversations`, `GET/PATCH/DELETE /api/v1/conversations/{conversation_id}` | Persistent conversation CRUD and message history |
| `POST/GET /api/v1/memories`, `GET/PATCH/DELETE /api/v1/memories/{memory_id}` | Personal memory CRUD and semantic embedding updates |
| `POST /api/v1/comparisons/retrieve`, `POST /api/v1/comparisons/analyze` | Multi-source chunk retrieval and grounded comparison analysis |
| `POST /api/v1/reports/generate`, `POST /api/v1/reports` | Generate stateless or persistent 12-section structured research reports |
| `GET /api/v1/reports`, `GET/PATCH/DELETE /api/v1/reports/{report_id}` | List, view, rename, or delete saved research reports |
| `GET /api/v1/reports/{report_id}/export/pdf`, `.../export/markdown` | Export a saved research report as PDF or Markdown |
| `POST /api/internal/make/fetch-url`, `POST /api/internal/make/callback` | Internal Make.com SSRF fetch proxy and atomic callback endpoints |

## 12. PDF Export Functionality

Saved structured research reports can be downloaded as A4 academic PDFs (`GET /api/v1/reports/{report_id}/export/pdf`) or Markdown (`GET /api/v1/reports/{report_id}/export/markdown`) via `backend/app/services/report_export_service.py` (using `reportlab`), with IST (`UTC+05:30`) timestamps and sanitized filenames.

*Note:* PDF export is implemented for **saved research reports** only; standalone PDF export for Q&A conversation sessions is not currently implemented.

## 13. Project Structure

```text
Capstone/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── internal/make.py        # Internal Make.com fetch-url & callback routes
│   │   │   └── v1/                     # Versioned REST endpoints (sources, chat, conversations, memories, comparisons, reports)
│   │   ├── core/                       # Config, Supabase clients, JWKS security, exceptions
│   │   ├── models/                     # Database record models
│   │   ├── repositories/               # Supabase repository layer
│   │   ├── schemas/                    # Pydantic request/response schemas
│   │   └── services/                   # Scraper, chunker, embeddings, RAG, citations, memory, comparison, report & PDF export, Make client
│   ├── scripts/                        # Live acceptance & verification scripts
│   ├── tests/                          # Automated pytest suite
│   ├── .env.example
│   └── requirements.txt
├── database/
│   └── migrations/                     # 001..008 Supabase PostgreSQL + pgvector + RLS migrations
├── frontend/
│   ├── src/
│   │   ├── app/                        # Next.js App Router pages (dashboard, sources, assistant, comparisons, conversations, reports, memories, settings)
│   │   ├── components/                 # UI components
│   │   ├── hooks/                      # Auth & API hooks
│   │   ├── lib/                        # Typed API client & Supabase browser helpers
│   │   └── types/                      # TypeScript API types
│   └── package.json
├── make/
│   └── blueprints/
│       └── url_ingestion_blueprint.json # Exportable Make.com URL ingestion blueprint
└── README.md
```

## 14. Current Limitations & Future Improvements

- **Q&A Session PDF Export:** Currently only saved research reports support PDF/Markdown export; exporting individual Q&A conversation threads to PDF is a planned improvement.
- **Retrieval & Citations:** RAG Q&A uses single-query dense cosine search (`rag_match_count=12`, `rag_match_threshold=0.45`) without hybrid keyword search or per-claim citation binding (claim-level grounding verification is currently applied to multi-source comparisons and reports).
- **Process-Local State:** `InMemoryRateLimiter` (`main.py`) and chat `_idempotency_cache` (`rag_service.py`) are process-local; multi-worker production deployments should back them with Redis or database storage. Report idempotency (`007_report_idempotency.sql`) is already database-backed.
- **Make.com Blueprint Placeholders:** `make/blueprints/url_ingestion_blueprint.json` requires filling `<MAKE_CUSTOM_WEBHOOK_ID>`, `<MAKE_WEBHOOK_SECRET>`, and `<GEMINI_API_KEY>` upon import into a Make.com workspace.
