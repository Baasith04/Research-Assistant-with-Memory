    -- Migration 005: Atomic chunk replacement RPC for safe source ingestion and reprocessing
    -- Requires: 002_create_core_tables.sql, 004_enable_rls_policies.sql

    CREATE OR REPLACE FUNCTION public.replace_source_chunks(
        p_source_id uuid,
        p_user_id uuid,
        p_chunks jsonb,
        p_title text DEFAULT NULL,
        p_content_hash text DEFAULT NULL
    )
    RETURNS SETOF public.document_chunks
    LANGUAGE plpgsql
    SECURITY INVOKER
    SET search_path = public
    AS $$
    DECLARE
        effective_user_id uuid;
    BEGIN
        -- Enforce authenticated user ownership; never allow cross-user replacement.
        effective_user_id := COALESCE(auth.uid(), p_user_id);

        IF effective_user_id IS NULL THEN
            RAISE EXCEPTION 'User ID is required for chunk replacement';
        END IF;

        IF auth.uid() IS NOT NULL AND p_user_id IS NOT NULL AND p_user_id <> auth.uid() THEN
            RAISE EXCEPTION 'Access denied: cannot replace another user''s chunks';
        END IF;

        -- Lock the parent source row to serialize concurrent reprocesses and verify ownership.
        PERFORM 1
        FROM public.sources s
        WHERE s.id = p_source_id
        AND s.user_id = effective_user_id
        FOR UPDATE;

        IF NOT FOUND THEN
            RAISE EXCEPTION 'Source not found or access denied';
        END IF;

        -- 1. Delete existing chunks for this source
        DELETE FROM public.document_chunks dc
        WHERE dc.source_id = p_source_id
        AND dc.user_id = effective_user_id;

        -- 2. Insert replacement chunks
        INSERT INTO public.document_chunks (
            source_id,
            user_id,
            chunk_index,
            content,
            token_count,
            embedding,
            metadata
        )
        SELECT
            p_source_id,
            effective_user_id,
            (elem->>'chunk_index')::integer,
            elem->>'content',
            COALESCE((elem->>'token_count')::integer, 0),
            CASE
                WHEN elem ? 'embedding'
                    AND elem->'embedding' IS NOT NULL
                    AND jsonb_typeof(elem->'embedding') = 'array'
                THEN (elem->>'embedding')::vector(1536)
                ELSE NULL
            END,
            COALESCE(elem->'metadata', '{}'::jsonb)
        FROM jsonb_array_elements(COALESCE(p_chunks, '[]'::jsonb)) AS elem;

        -- 3. Atomically update source metadata and mark completed
        UPDATE public.sources
        SET
            status = 'completed',
            title = COALESCE(p_title, title),
            content_hash = COALESCE(p_content_hash, content_hash),
            error_message = NULL,
            updated_at = now()
        WHERE id = p_source_id
        AND user_id = effective_user_id;

        RETURN QUERY
        SELECT *
        FROM public.document_chunks dc
        WHERE dc.source_id = p_source_id
        AND dc.user_id = effective_user_id
        ORDER BY dc.chunk_index ASC;
    END;
    $$;

    REVOKE ALL ON FUNCTION public.replace_source_chunks(
        uuid, uuid, jsonb, text, text
    ) FROM PUBLIC, anon;

    GRANT EXECUTE ON FUNCTION public.replace_source_chunks(
        uuid, uuid, jsonb, text, text
    ) TO authenticated, service_role;
