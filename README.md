# Research Assistant With Memory

A production-oriented Generative AI backend application that allows users to submit website URLs, extract and clean content, build a persistent user-specific knowledge base in Supabase (`pgvector`), hold multi-turn conversations with cross-chat personal memory, compare multiple sources for agreements/contradictions/gaps, and generate and persist 12-section structured research reports.

## Implemented Backend Architecture (Stage 1 — Phases 1–8E)

- **FastAPI & Middleware (`backend/app/main.py`):** Versioned REST API (`/api/v1`), centralized error handling (`exceptions.py`), security response headers (`nosniff`, `DENY`, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control: no-store` on `/api/v1/*`), tightened CORS, and sliding-window rate limiting (`InMemoryRateLimiter`).
- **Authentication & RLS (`backend/app/core/security.py`, `database.py`):** Supabase Auth JWT verification via JWKS (`ES256`/`RS256`) + legacy `HS256`, strict `aud`/`iss`/`exp` validation, and user-scoped Supabase clients (`get_supabase_user_client`). `service_role` is never used for user-facing routes.
- **URL Ingestion Pipeline (`backend/app/services/`):** SSRF-hardened URL validator (with DNS pinning and redirect re-validation), `httpx` scraper (`robots.txt` streaming limit), HTML extraction, cleaning, token-aware chunking, and atomic chunk replacement (`replace_source_chunks`).
- **Embeddings & RAG (`embedding_service.py`, `gemini_service.py`, `rag_service.py`):** `google-genai` `gemini-embedding-001` (`1536` dimensions, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) and grounded `GEMINI_MODEL` generation with citation verification and insufficient-context fallback.
- **Persistent Conversations & Personal Memory (Phases 6A–6D):** Conversation CRUD + bounded history, `user_memories` (`1536`-dim pgvector, RLS), best-effort automatic memory extraction (`MEMORY_EXTRACTION_ENABLED`), and independent cross-chat personal memory retrieval (`include_memory`) separated from research evidence.
- **Multi-Source Comparison & Research Reports (Phases 8A–8E):**
  - Phase 8A: Per-source bounded retrieval (`POST /api/v1/comparisons/retrieve`).
  - Phase 8B: Grounded agreement, direct contradiction, contextual difference, and research gap analysis (`POST /api/v1/comparisons/analyze`).
  - Phase 8C: 12-section structured research report synthesis (`POST /api/v1/reports/generate`).
  - Phase 8D–8E: Report persistence & management (`public.research_reports`) and database-backed atomic report idempotency (`007_report_idempotency.sql`).

## Planned Next Phases

- **Stage 2:** Next.js + TypeScript + Tailwind CSS frontend (`frontend/`).
- **Future Enhancements:** PDF export (`pdf_storage_path`) and n8n Community Edition automation workflows.

## API Endpoint Inventory

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health`, `GET /api/v1/health` | Liveness and configuration status (exempt from rate limiting) |
| `POST /api/v1/sources` | Validate, scrape, chunk, embed, and store a URL |
| `GET /api/v1/sources` | List user-owned sources (paginated) |
| `GET /api/v1/sources/{source_id}` | Get source metadata and chunk count |
| `POST /api/v1/sources/{source_id}/reprocess` | Re-fetch and atomically replace chunks if content changed |
| `DELETE /api/v1/sources/{source_id}` | Delete source and cascade-delete chunks |
| `POST /api/v1/chat/ask` | Grounded RAG Q&A (stateless or conversation-persisted, optional `include_memory`, `Idempotency-Key`) |
| `POST /api/v1/conversations` | Create conversation |
| `GET /api/v1/conversations` | List user-owned conversations (paginated) |
| `GET /api/v1/conversations/{conversation_id}` | Get conversation and chronological messages |
| `PATCH /api/v1/conversations/{conversation_id}` | Rename conversation |
| `DELETE /api/v1/conversations/{conversation_id}` | Delete conversation and cascade-delete messages |
| `POST /api/v1/memories` | Create personal memory with 1536-dim embedding |
| `GET /api/v1/memories` | List personal memories (`active_only`, paginated) |
| `GET /api/v1/memories/{memory_id}` | Get personal memory by ID |
| `PATCH /api/v1/memories/{memory_id}` | Update memory fields / re-embed on content change |
| `DELETE /api/v1/memories/{memory_id}` | Delete personal memory |
| `POST /api/v1/comparisons/retrieve` | Phase 8A multi-source bounded chunk retrieval |
| `POST /api/v1/comparisons/analyze` | Phase 8B agreement, contradiction, contextual difference & gap analysis |
| `POST /api/v1/reports/generate` | Phase 8C stateless 12-section research report generation |
| `POST /api/v1/reports` | Phase 8D–8E generate & save report (atomic `Idempotency-Key`, skips save on insufficient evidence) |
| `GET /api/v1/reports` | List saved reports (paginated) |
| `GET /api/v1/reports/{report_id}` | Get saved report and references |
| `PATCH /api/v1/reports/{report_id}` | Update report title only (content & references immutable) |
| `DELETE /api/v1/reports/{report_id}` | Delete saved report without deleting sources or chunks |
| `POST /api/internal/make/fetch-url` | Internal Make.com SSRF-safe URL fetch proxy (`X-Make-Secret`) |
| `POST /api/internal/make/callback` | Internal Make.com completion/failure callback & atomic chunk storage (`X-Make-Secret`) |

## Database Migrations

Execute SQL migrations in `database/migrations/` in order in the Supabase SQL Editor:
1. `001_enable_pgvector.sql`
2. `002_create_core_tables.sql`
3. `003_vector_index_and_search.sql`
4. `004_enable_rls_policies.sql`
5. `005_atomic_chunk_replacement.sql`
6. `006_user_memories.sql`
7. `007_report_idempotency.sql` (adds `public.report_idempotency_keys` and `claim_report_idempotency_key` RPC for multi-worker/concurrent report idempotency)

## Setup, Running Locally & Testing

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Populate SUPABASE_URL, SUPABASE_ANON_KEY, GEMINI_API_KEY, etc. in backend/.env
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Run the full mocked regression suite:
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

## Security Architecture & Known Limitations

- **Security:** JWKS (`ES256`/`RS256`) + `HS256` JWT validation, Supabase RLS on all user tables, `SECURITY INVOKER` RPCs with `auth.uid()` checks, SSRF DNS-pinning & redirect re-validation, `robots.txt` streaming cap, untrusted-data prompt framing, security headers, and log-secret suppression (`httpx`/`httpcore`/`hpack`/`h2`).
- **Known Limitations:**
  - `InMemoryRateLimiter` (`main.py`) and chat `_idempotency_cache` (`rag_service.py`) are process-local; multi-worker deployments should back rate limiting and chat idempotency with Redis or a database table.
  - Report idempotency (`007_report_idempotency.sql`) is database-backed and multi-worker safe once migration `007` is executed in Supabase.
  - Automatic memory extraction in `RAGService.ask` runs synchronously within the request lifecycle when `MEMORY_EXTRACTION_ENABLED=true`.
  - Set `ENVIRONMENT="production"`, `DEBUG=false`, and explicit `CORS_ORIGINS` (never `["*"]`) before production deployment.
