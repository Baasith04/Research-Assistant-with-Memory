-- Migration 003: Create HNSW vector index (cosine distance) and similarity search RPC
-- Requires: 001_enable_pgvector.sql, 002_create_core_tables.sql

-- HNSW index for fast approximate nearest-neighbor search using cosine distance
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
    ON public.document_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Similarity search function scoped to the authenticated user (and optional source IDs)
CREATE OR REPLACE FUNCTION public.match_document_chunks(
    query_embedding vector(1536),
    match_threshold double precision DEFAULT 0.5,
    match_count integer DEFAULT 10,
    filter_user_id uuid DEFAULT NULL,
    filter_source_ids uuid[] DEFAULT NULL
)
RETURNS TABLE (
    chunk_id uuid,
    source_id uuid,
    user_id uuid,
    chunk_index integer,
    content text,
    token_count integer,
    metadata jsonb,
    source_url text,
    source_title text,
    source_domain text,
    similarity double precision
)
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public
AS $$
DECLARE
    effective_user_id uuid;
BEGIN
    -- Prevent authenticated users from querying another user's records.
    -- When called with a user JWT, auth.uid() is non-null and takes precedence.
    -- When called by backend service_role, filter_user_id must be provided.
    effective_user_id := COALESCE(auth.uid(), filter_user_id);

    IF effective_user_id IS NULL THEN
        RAISE EXCEPTION 'User ID is required for similarity search';
    END IF;

    IF auth.uid() IS NOT NULL AND filter_user_id IS NOT NULL AND filter_user_id <> auth.uid() THEN
        RAISE EXCEPTION 'Access denied: cannot query another user''s chunks';
    END IF;

    RETURN QUERY
    SELECT
        dc.id AS chunk_id,
        dc.source_id,
        dc.user_id,
        dc.chunk_index,
        dc.content,
        dc.token_count,
        dc.metadata,
        s.url AS source_url,
        s.title AS source_title,
        s.domain AS source_domain,
        (1 - (dc.embedding <=> query_embedding))::double precision AS similarity
    FROM public.document_chunks AS dc
    INNER JOIN public.sources AS s
        ON s.id = dc.source_id
    WHERE dc.user_id = effective_user_id
      AND s.user_id = effective_user_id
      AND dc.embedding IS NOT NULL
      AND (filter_source_ids IS NULL OR dc.source_id = ANY(filter_source_ids))
      AND (1 - (dc.embedding <=> query_embedding)) >= match_threshold
    ORDER BY dc.embedding <=> query_embedding ASC
    LIMIT GREATEST(1, LEAST(match_count, 100));
END;
$$;
