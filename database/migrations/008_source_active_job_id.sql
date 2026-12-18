-- Migration 008: Add active_job_id to public.sources for Make.com stale-callback protection
-- Requires: 002_create_core_tables.sql

ALTER TABLE public.sources
    ADD COLUMN IF NOT EXISTS active_job_id UUID;

CREATE INDEX IF NOT EXISTS idx_sources_active_job_id
    ON public.sources (active_job_id)
    WHERE active_job_id IS NOT NULL;
