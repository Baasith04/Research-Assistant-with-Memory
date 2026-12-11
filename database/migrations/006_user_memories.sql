
-- Migration 006: Personal Memory Foundation
-- Creates public.user_memories and match_user_memories RPC.
-- Requires migrations 001, 002, and 004.

BEGIN;

-- =========================================================
-- 1. CREATE USER MEMORIES TABLE
-- =========================================================

CREATE TABLE IF NOT EXISTS public.user_memories (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    user_id UUID NOT NULL
        REFERENCES auth.users(id) ON DELETE CASCADE,

    memory_type TEXT NOT NULL
        CHECK (
            memory_type IN (
                'preference',
                'profile_fact',
                'research_goal',
                'constraint',
                'domain_context'
            )
        ),

    content TEXT NOT NULL
        CHECK (char_length(trim(content)) > 0),

    embedding vector(1536),

    importance SMALLINT NOT NULL DEFAULT 3
        CHECK (importance BETWEEN 1 AND 5),

    source_conversation_id UUID
        REFERENCES public.conversations(id) ON DELETE SET NULL,

    is_active BOOLEAN NOT NULL DEFAULT true,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);


-- =========================================================
-- 2. UPDATED_AT TRIGGER
-- =========================================================

DROP TRIGGER IF EXISTS trg_user_memories_updated_at
ON public.user_memories;

CREATE TRIGGER trg_user_memories_updated_at
    BEFORE UPDATE ON public.user_memories
    FOR EACH ROW
    EXECUTE FUNCTION public.set_updated_at();


-- =========================================================
-- 3. INDEXES
-- =========================================================

-- User and active-memory filtering
CREATE INDEX IF NOT EXISTS idx_user_memories_user_active_updated
    ON public.user_memories (
        user_id,
        is_active,
        updated_at DESC
    );

-- Vector similarity search using cosine distance
CREATE INDEX IF NOT EXISTS idx_user_memories_embedding_hnsw
    ON public.user_memories
    USING hnsw (embedding vector_cosine_ops)
    WITH (
        m = 16,
        ef_construction = 64
    );


-- =========================================================
-- 4. ENABLE ROW LEVEL SECURITY
-- =========================================================

ALTER TABLE public.user_memories
    ENABLE ROW LEVEL SECURITY;


-- SELECT: Users can view only their own memories

DROP POLICY IF EXISTS "user_memories_select_own"
ON public.user_memories;

CREATE POLICY "user_memories_select_own"
    ON public.user_memories
    FOR SELECT
    TO authenticated
    USING (auth.uid() = user_id);


-- INSERT: Users can insert only their own memories

DROP POLICY IF EXISTS "user_memories_insert_own"
ON public.user_memories;

CREATE POLICY "user_memories_insert_own"
    ON public.user_memories
    FOR INSERT
    TO authenticated
    WITH CHECK (auth.uid() = user_id);


-- UPDATE: Users can update only their own memories

DROP POLICY IF EXISTS "user_memories_update_own"
ON public.user_memories;

CREATE POLICY "user_memories_update_own"
    ON public.user_memories
    FOR UPDATE
    TO authenticated
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);


-- DELETE: Users can delete only their own memories

DROP POLICY IF EXISTS "user_memories_delete_own"
ON public.user_memories;

CREATE POLICY "user_memories_delete_own"
    ON public.user_memories
    FOR DELETE
    TO authenticated
    USING (auth.uid() = user_id);


-- Explicit table privileges
GRANT SELECT, INSERT, UPDATE, DELETE
ON TABLE public.user_memories
TO authenticated;


-- =========================================================
-- 5. SEMANTIC MEMORY RETRIEVAL RPC
-- =========================================================

CREATE OR REPLACE FUNCTION public.match_user_memories(
    query_embedding vector(1536),
    match_threshold DOUBLE PRECISION DEFAULT 0.5,
    match_count INTEGER DEFAULT 5,
    filter_user_id UUID DEFAULT NULL
)
RETURNS TABLE (
    memory_id UUID,
    user_id UUID,
    memory_type TEXT,
    content TEXT,
    importance SMALLINT,
    source_conversation_id UUID,
    is_active BOOLEAN,
    created_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ,
    similarity DOUBLE PRECISION
)
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public
AS $$
DECLARE
    effective_user_id UUID;
BEGIN

    -- Authentication is mandatory
    IF auth.uid() IS NULL THEN
        RAISE EXCEPTION 'Authentication required';
    END IF;

    -- Query embedding validation
    IF query_embedding IS NULL THEN
        RAISE EXCEPTION 'Query embedding is required';
    END IF;

    -- Similarity threshold validation
    IF match_threshold IS NULL
       OR match_threshold < -1
       OR match_threshold > 1 THEN
        RAISE EXCEPTION 'Invalid similarity threshold';
    END IF;

    -- Result count validation
    IF match_count IS NULL
       OR match_count < 1
       OR match_count > 50 THEN
        RAISE EXCEPTION 'Invalid match count';
    END IF;

    -- Always use the authenticated user's identity
    effective_user_id := auth.uid();

    -- Reject attempts to query another user's memories
    IF filter_user_id IS NOT NULL
       AND filter_user_id <> auth.uid() THEN
        RAISE EXCEPTION
            'Access denied: cannot query another user''s memories';
    END IF;

    -- Retrieve only active memories belonging to this user
    RETURN QUERY
    SELECT
        um.id AS memory_id,
        um.user_id,
        um.memory_type,
        um.content,
        um.importance,
        um.source_conversation_id,
        um.is_active,
        um.created_at,
        um.updated_at,
        (
            1 - (um.embedding <=> query_embedding)
        )::DOUBLE PRECISION AS similarity

    FROM public.user_memories AS um

    WHERE um.user_id = effective_user_id
      AND um.is_active = TRUE
      AND um.embedding IS NOT NULL
      AND (
          1 - (um.embedding <=> query_embedding)
      ) >= match_threshold

    ORDER BY
        um.embedding <=> query_embedding ASC,
        um.importance DESC

    LIMIT match_count;

END;
$$;


-- =========================================================
-- 6. FUNCTION EXECUTION PRIVILEGES
-- =========================================================

REVOKE ALL ON FUNCTION public.match_user_memories(
    vector(1536),
    DOUBLE PRECISION,
    INTEGER,
    UUID
)
FROM PUBLIC, anon;

GRANT EXECUTE ON FUNCTION public.match_user_memories(
    vector(1536),
    DOUBLE PRECISION,
    INTEGER,
    UUID
)
TO authenticated, service_role;


-- =========================================================
-- 7. COMPLETE MIGRATION
-- =========================================================

COMMIT;