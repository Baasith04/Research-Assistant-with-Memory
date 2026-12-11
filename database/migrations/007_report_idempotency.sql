-- Migration 007: Database-backed atomic idempotency for research report generation (Phase 8E)

CREATE TABLE IF NOT EXISTS public.report_idempotency_keys (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    idempotency_key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'in_progress'
        CHECK (status IN ('in_progress', 'completed', 'failed')),
    report_id UUID REFERENCES public.research_reports(id) ON DELETE SET NULL,
    response_payload JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ NOT NULL DEFAULT (now() + interval '10 minutes'),
    CONSTRAINT uq_report_idempotency_user_key UNIQUE (user_id, idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_report_idempotency_expires_at
    ON public.report_idempotency_keys (expires_at);

DROP TRIGGER IF EXISTS trg_report_idempotency_set_updated_at
    ON public.report_idempotency_keys;

CREATE TRIGGER trg_report_idempotency_set_updated_at
    BEFORE UPDATE ON public.report_idempotency_keys
    FOR EACH ROW
    EXECUTE FUNCTION public.set_updated_at();

ALTER TABLE public.report_idempotency_keys ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "report_idempotency_select_own" ON public.report_idempotency_keys;
CREATE POLICY "report_idempotency_select_own"
    ON public.report_idempotency_keys FOR SELECT
    TO authenticated
    USING (auth.uid() = user_id);

DROP POLICY IF EXISTS "report_idempotency_insert_own" ON public.report_idempotency_keys;
CREATE POLICY "report_idempotency_insert_own"
    ON public.report_idempotency_keys FOR INSERT
    TO authenticated
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "report_idempotency_update_own" ON public.report_idempotency_keys;
CREATE POLICY "report_idempotency_update_own"
    ON public.report_idempotency_keys FOR UPDATE
    TO authenticated
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "report_idempotency_delete_own" ON public.report_idempotency_keys;
CREATE POLICY "report_idempotency_delete_own"
    ON public.report_idempotency_keys FOR DELETE
    TO authenticated
    USING (auth.uid() = user_id);

GRANT SELECT, INSERT, UPDATE, DELETE ON public.report_idempotency_keys TO authenticated;

-- Atomic claim function using row-level locking (FOR UPDATE) to prevent
-- concurrent duplicate report creation across multiple workers or restarts.
CREATE OR REPLACE FUNCTION public.claim_report_idempotency_key(
    p_user_id UUID,
    p_idempotency_key TEXT,
    p_request_hash TEXT,
    p_stale_after_seconds INTEGER DEFAULT 120,
    p_ttl_seconds INTEGER DEFAULT 600
)
RETURNS TABLE (
    outcome TEXT,
    report_id UUID,
    response_payload JSONB
)
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
DECLARE
    v_inserted_id UUID;
    v_row public.report_idempotency_keys%ROWTYPE;
    v_now TIMESTAMPTZ := now();
BEGIN
    IF auth.uid() IS NULL OR auth.uid() <> p_user_id THEN
        RAISE EXCEPTION 'Unauthorized idempotency claim'
            USING ERRCODE = '42501';
    END IF;

    INSERT INTO public.report_idempotency_keys (
        user_id,
        idempotency_key,
        request_hash,
        status,
        expires_at
    )
    VALUES (
        p_user_id,
        p_idempotency_key,
        p_request_hash,
        'in_progress',
        v_now + make_interval(secs => GREATEST(p_ttl_seconds, 60))
    )
    ON CONFLICT (user_id, idempotency_key) DO NOTHING
    RETURNING id INTO v_inserted_id;

    -- Exactly one concurrent caller receives v_inserted_id IS NOT NULL.
    IF v_inserted_id IS NOT NULL THEN
        RETURN QUERY SELECT 'acquired'::TEXT, NULL::UUID, NULL::JSONB;
        RETURN;
    END IF;

    SELECT *
    INTO v_row
    FROM public.report_idempotency_keys
    WHERE user_id = p_user_id
      AND idempotency_key = p_idempotency_key
    FOR UPDATE;

    -- Completed and still within TTL
    IF v_row.status = 'completed' AND v_row.expires_at > v_now THEN
        IF v_row.request_hash <> p_request_hash THEN
            RETURN QUERY SELECT 'conflict'::TEXT, NULL::UUID, NULL::JSONB;
            RETURN;
        END IF;
        RETURN QUERY SELECT 'completed'::TEXT, v_row.report_id, v_row.response_payload;
        RETURN;
    END IF;

    -- Expired, previously failed, or stale/abandoned in_progress lock -> reclaim
    IF v_row.expires_at <= v_now
       OR v_row.status = 'failed'
       OR (v_row.status = 'in_progress' AND v_row.updated_at < v_now - make_interval(secs => GREATEST(p_stale_after_seconds, 10))) THEN
        UPDATE public.report_idempotency_keys
        SET request_hash = p_request_hash,
            status = 'in_progress',
            report_id = NULL,
            response_payload = NULL,
            expires_at = v_now + make_interval(secs => GREATEST(p_ttl_seconds, 60)),
            updated_at = v_now
        WHERE id = v_row.id
          AND user_id = p_user_id;

        RETURN QUERY SELECT 'acquired'::TEXT, NULL::UUID, NULL::JSONB;
        RETURN;
    END IF;

    -- Active in_progress request by another worker
    IF v_row.request_hash <> p_request_hash THEN
        RETURN QUERY SELECT 'conflict'::TEXT, NULL::UUID, NULL::JSONB;
        RETURN;
    END IF;

    RETURN QUERY SELECT 'in_progress'::TEXT, NULL::UUID, NULL::JSONB;
END;
$$;

REVOKE ALL ON FUNCTION public.claim_report_idempotency_key(UUID, TEXT, TEXT, INTEGER, INTEGER) FROM PUBLIC;
REVOKE ALL ON FUNCTION public.claim_report_idempotency_key(UUID, TEXT, TEXT, INTEGER, INTEGER) FROM anon;
GRANT EXECUTE ON FUNCTION public.claim_report_idempotency_key(UUID, TEXT, TEXT, INTEGER, INTEGER) TO authenticated;
