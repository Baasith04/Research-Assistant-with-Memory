-- Migration 004: Enable Row Level Security (RLS) and user-isolation policies
-- Requires: 002_create_core_tables.sql, 003_vector_index_and_search.sql

-- Enable RLS on all user-owned tables
ALTER TABLE public.sources ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.document_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.conversations ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.messages ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.research_reports ENABLE ROW LEVEL SECURITY;

-- ---------------------------------------------------------------------------
-- sources policies
-- ---------------------------------------------------------------------------
CREATE POLICY "sources_select_own"
    ON public.sources FOR SELECT
    TO authenticated
    USING (auth.uid() = user_id);

CREATE POLICY "sources_insert_own"
    ON public.sources FOR INSERT
    TO authenticated
    WITH CHECK (auth.uid() = user_id);

CREATE POLICY "sources_update_own"
    ON public.sources FOR UPDATE
    TO authenticated
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

CREATE POLICY "sources_delete_own"
    ON public.sources FOR DELETE
    TO authenticated
    USING (auth.uid() = user_id);

-- ---------------------------------------------------------------------------
-- document_chunks policies (also verify parent source ownership)
-- ---------------------------------------------------------------------------
CREATE POLICY "document_chunks_select_own"
    ON public.document_chunks FOR SELECT
    TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.sources s
            WHERE s.id = document_chunks.source_id
              AND s.user_id = auth.uid()
        )
    );

CREATE POLICY "document_chunks_insert_own"
    ON public.document_chunks FOR INSERT
    TO authenticated
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.sources s
            WHERE s.id = document_chunks.source_id
              AND s.user_id = auth.uid()
        )
    );

CREATE POLICY "document_chunks_update_own"
    ON public.document_chunks FOR UPDATE
    TO authenticated
    USING (auth.uid() = user_id)
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.sources s
            WHERE s.id = document_chunks.source_id
              AND s.user_id = auth.uid()
        )
    );

CREATE POLICY "document_chunks_delete_own"
    ON public.document_chunks FOR DELETE
    TO authenticated
    USING (auth.uid() = user_id);

-- ---------------------------------------------------------------------------
-- conversations policies
-- ---------------------------------------------------------------------------
CREATE POLICY "conversations_select_own"
    ON public.conversations FOR SELECT
    TO authenticated
    USING (auth.uid() = user_id);

CREATE POLICY "conversations_insert_own"
    ON public.conversations FOR INSERT
    TO authenticated
    WITH CHECK (auth.uid() = user_id);

CREATE POLICY "conversations_update_own"
    ON public.conversations FOR UPDATE
    TO authenticated
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

CREATE POLICY "conversations_delete_own"
    ON public.conversations FOR DELETE
    TO authenticated
    USING (auth.uid() = user_id);

-- ---------------------------------------------------------------------------
-- messages policies (also verify parent conversation ownership)
-- ---------------------------------------------------------------------------
CREATE POLICY "messages_select_own"
    ON public.messages FOR SELECT
    TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.conversations c
            WHERE c.id = messages.conversation_id
              AND c.user_id = auth.uid()
        )
    );

CREATE POLICY "messages_insert_own"
    ON public.messages FOR INSERT
    TO authenticated
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.conversations c
            WHERE c.id = messages.conversation_id
              AND c.user_id = auth.uid()
        )
    );

CREATE POLICY "messages_delete_own"
    ON public.messages FOR DELETE
    TO authenticated
    USING (auth.uid() = user_id);

-- ---------------------------------------------------------------------------
-- research_reports policies
-- ---------------------------------------------------------------------------
CREATE POLICY "research_reports_select_own"
    ON public.research_reports FOR SELECT
    TO authenticated
    USING (auth.uid() = user_id);

CREATE POLICY "research_reports_insert_own"
    ON public.research_reports FOR INSERT
    TO authenticated
    WITH CHECK (auth.uid() = user_id);

CREATE POLICY "research_reports_update_own"
    ON public.research_reports FOR UPDATE
    TO authenticated
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

CREATE POLICY "research_reports_delete_own"
    ON public.research_reports FOR DELETE
    TO authenticated
    USING (auth.uid() = user_id);

-- ---------------------------------------------------------------------------
-- Function execution permissions
-- ---------------------------------------------------------------------------
REVOKE ALL ON FUNCTION public.match_document_chunks(
    vector(1536), double precision, integer, uuid, uuid[]
) FROM PUBLIC, anon;

GRANT EXECUTE ON FUNCTION public.match_document_chunks(
    vector(1536), double precision, integer, uuid, uuid[]
) TO authenticated, service_role;
