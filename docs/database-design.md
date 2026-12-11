# Database Design & Supabase Setup (`pgvector`)

## Overview
The Research Assistant With Memory backend uses **Supabase PostgreSQL** with the **`pgvector`** extension for persistent relational storage and 1536-dimensional vector similarity search (matching Google Gemini `gemini-embedding-001` with `output_dimensionality=1536`).

## Schema & Relationships

| Table | Purpose | Key Relationships & Cascades |
|---|---|---|
| `sources` | Ingested URLs, metadata, content hash, and status | `user_id -> auth.users(id) ON DELETE CASCADE`; unique `(user_id, url)` |
| `document_chunks` | Extracted text chunks + `vector(1536)` embeddings | `source_id -> sources(id) ON DELETE CASCADE`; `user_id -> auth.users(id) ON DELETE CASCADE`; unique `(source_id, chunk_index)` |
| `conversations` | Multi-turn research chat sessions | `user_id -> auth.users(id) ON DELETE CASCADE` |
| `messages` | User/assistant messages and validated JSONB citations | `conversation_id -> conversations(id) ON DELETE CASCADE`; `user_id -> auth.users(id) ON DELETE CASCADE`; role check (`user`, `assistant`, `system`) |
| `research_reports` | Generated AI research reports and PDF paths | `user_id -> auth.users(id) ON DELETE CASCADE`; `conversation_id -> conversations(id) ON DELETE SET NULL` |

## pgvector & Similarity Search
- **Extension:** `vector` (enabled in `001_enable_pgvector.sql`).
- **Dimensions:** `vector(1536)` on `document_chunks.embedding`.
- **Index:** HNSW index (`idx_document_chunks_embedding_hnsw`) using `vector_cosine_ops` (`m = 16`, `ef_construction = 64`).
- **RPC Function:** `public.match_document_chunks(query_embedding, match_threshold, match_count, filter_user_id, filter_source_ids)`
  - Computes cosine similarity `1 - (embedding <=> query_embedding)`.
  - Uses `SECURITY INVOKER` and enforces `auth.uid()` isolation so authenticated callers can never query another user's chunks.

## Migration Files & Execution Order
Execute these files in order inside the **Supabase SQL Editor**:

1. [001_enable_pgvector.sql](file:///c:/Users/CFRSI%204/Documents/Projects/Capstone/database/migrations/001_enable_pgvector.sql)
2. [002_create_core_tables.sql](file:///c:/Users/CFRSI%204/Documents/Projects/Capstone/database/migrations/002_create_core_tables.sql)
3. [003_vector_index_and_search.sql](file:///c:/Users/CFRSI%204/Documents/Projects/Capstone/database/migrations/003_vector_index_and_search.sql)
4. [004_enable_rls_policies.sql](file:///c:/Users/CFRSI%204/Documents/Projects/Capstone/database/migrations/004_enable_rls_policies.sql)
5. [005_atomic_chunk_replacement.sql](file:///c:/Users/CFRSI%204/Documents/Projects/Capstone/database/migrations/005_atomic_chunk_replacement.sql)

## Manual Supabase Setup Steps
1. Create a new project in [Supabase](https://supabase.com/).
2. Open **SQL Editor** in the Supabase dashboard and run migrations `001` through `004` in order.
3. Copy your project credentials from **Project Settings -> API** into `backend/.env` (never commit `backend/.env`):
   - `SUPABASE_URL`
   - `SUPABASE_ANON_KEY`
   - `SUPABASE_SERVICE_ROLE_KEY` (server-side only; never expose to frontend)
   - `SUPABASE_JWT_SECRET` (from **Project Settings -> API -> JWT Settings**)
   - `SUPABASE_DB_URL` (optional, from **Project Settings -> Database**)

## Verifying Schema & Vector Search in Supabase SQL Editor
```sql
-- 1. Verify pgvector extension
SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';

-- 2. Verify tables and RLS status
SELECT tablename, rowsecurity
FROM pg_tables
WHERE schemaname = 'public'
  AND tablename IN ('sources', 'document_chunks', 'conversations', 'messages', 'research_reports');

-- 3. Verify HNSW index
SELECT indexname, indexdef
FROM pg_indexes
WHERE tablename = 'document_chunks';

-- 4. Verify match_document_chunks function signature
SELECT proname, pg_get_function_arguments(oid)
FROM pg_proc
WHERE proname = 'match_document_chunks';
```
