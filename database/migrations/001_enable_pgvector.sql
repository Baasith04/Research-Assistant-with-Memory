-- Migration 001: Enable required PostgreSQL extensions (pgcrypto and pgvector)
-- Execute first in Supabase SQL Editor.

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;
