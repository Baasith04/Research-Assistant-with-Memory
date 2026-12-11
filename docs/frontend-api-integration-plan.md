# Frontend API Integration Plan

Grounded in the existing FastAPI backend (`backend/app/api/v1/` and `backend/app/schemas/`).

## 1. Base URL & Transport
- `NEXT_PUBLIC_API_BASE_URL` (default `http://127.0.0.1:8000`)
- Backend CORS allows `http://localhost:3000` (`backend/app/core/config.py`).
- All authenticated routes require `Authorization: Bearer <supabase_access_token>` validated by `verify_supabase_jwt` (`ES256`/`RS256` JWKS or `HS256`).

## 2. Authentication (Phase 9B)
- Supabase Auth JS client (`@supabase/supabase-js`) using public `NEXT_PUBLIC_SUPABASE_URL` and `NEXT_PUBLIC_SUPABASE_ANON_KEY` (never `service_role`).
- Supports Email + Password, Google OAuth 2.0, and GitHub OAuth 2.0.
- Frontend attaches the active session `access_token` as `Authorization: Bearer <token>` on `/api/v1/*` requests and handles `401` by refreshing or redirecting to `/login`.

## 3. Endpoint Mapping (Phases 9C–9E)

| Feature Area | Endpoint | Request Schema | Response Schema |
|---|---|---|---|
| Health | `GET /api/v1/health` | — | `HealthResponse` |
| Sources (9C) | `POST /api/v1/sources` | `SourceCreateRequest` (`url`) | `SourceIngestResponse` (`source`, `chunks_created`, `unchanged`) |
| Sources (9C) | `GET /api/v1/sources?limit=&offset=` | Query params | `SourceListResponse` (`items`, `limit`, `offset`) |
| Sources (9C) | `GET /api/v1/sources/{source_id}` | Path UUID | `SourceDetailResponse` (`SourceResponse` + `chunk_count`) |
| Sources (9C) | `POST /api/v1/sources/{source_id}/reprocess` | Path UUID | `SourceIngestResponse` |
| Sources (9C) | `DELETE /api/v1/sources/{source_id}` | Path UUID | `SourceDeleteResponse` (`deleted`, `source_id`) |
| Chat / RAG (9D) | `POST /api/v1/chat/ask` | `QuestionRequest` (`question`, `source_ids`, `conversation_id`, `include_memory`) + optional `Idempotency-Key` header | `QuestionResponse` (`answer`, `citations`, `insufficient_context`, `retrieved_chunks`, `conversation_id`, `message_id`, `memories_extracted`, `memories_used`, `memory_references`) |
| Conversations (9D) | `POST /api/v1/conversations` | `ConversationCreateRequest` (`title`) | `ConversationResponse` |
| Conversations (9D) | `GET /api/v1/conversations?limit=&offset=` | Query params | `ConversationListResponse` |
| Conversations (9D) | `GET /api/v1/conversations/{conversation_id}` | Path UUID | `ConversationDetailResponse` (`messages`) |
| Conversations (9D) | `PATCH /api/v1/conversations/{conversation_id}` | `ConversationUpdateRequest` (`title`) | `ConversationResponse` |
| Conversations (9D) | `DELETE /api/v1/conversations/{conversation_id}` | Path UUID | `ConversationDeleteResponse` |
| Personal Memory (9D) | `POST /api/v1/memories` | `MemoryCreateRequest` (`memory_type`, `content`, `importance`, `source_conversation_id`, `is_active`) | `MemoryResponse` |
| Personal Memory (9D) | `GET /api/v1/memories?active_only=&limit=&offset=` | Query params | `MemoryListResponse` |
| Personal Memory (9D) | `PATCH /api/v1/memories/{memory_id}` | `MemoryUpdateRequest` | `MemoryResponse` |
| Personal Memory (9D) | `DELETE /api/v1/memories/{memory_id}` | Path UUID | `MemoryDeleteResponse` |
| Comparison (9E) | `POST /api/v1/comparisons/retrieve` | `ComparisonRetrieveRequest` (`topic`, `source_ids` [2–10], `max_chunks_per_source`, `match_threshold`) | `ComparisonRetrieveResponse` (`chunk_groups`, `total_chunks`, `sources_without_results`) |
| Comparison (9E) | `POST /api/v1/comparisons/analyze` | `ComparisonAnalyzeRequest` | `ComparisonAnalyzeResponse` (`agreements`, `contradictions`, `contextual_differences`, `research_gaps`, `insufficient_evidence`) |
| Reports (9E) | `POST /api/v1/reports` | `ReportCreateRequest` + optional `Idempotency-Key` | `SavedReportResponse` (`saved`, `id`, `report` [12 sections], `source_references`, `insufficient_evidence`) |
| Reports (9E) | `POST /api/v1/reports/generate` | `ReportGenerateRequest` | `ReportGenerateResponse` |
| Reports (9E) | `GET /api/v1/reports?limit=&offset=` | Query params | `ReportListResponse` |
| Reports (9E) | `GET /api/v1/reports/{report_id}` | Path UUID | `SavedReportResponse` |
| Reports (9E) | `PATCH /api/v1/reports/{report_id}` | `ReportUpdateRequest` (`title`) | `SavedReportResponse` |
| Reports (9E) | `DELETE /api/v1/reports/{report_id}` | Path UUID | `ReportDeleteResponse` |

## 4. Honest Limitations Noted for UI
- No backend global semantic search endpoint exists across all resources; search in the UI will be scoped per resource list (or client-side filtering on loaded items).
- No backend deadline/milestone or PDF upload endpoints exist; those will not be fabricated.
