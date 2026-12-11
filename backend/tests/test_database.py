"""Tests for Phase 2: Supabase configuration, database client, repositories, and migrations."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.core.database import (
    get_supabase_admin_client,
    get_supabase_anon_client,
    get_supabase_user_client,
)
from app.core.exceptions import ConfigurationError, DatabaseError, ValidationError
from app.repositories import (
    ChunkRepository,
    ConversationRepository,
    MessageRepository,
    ReportRepository,
    SourceRepository,
)


def _make_query_builder(return_data: list[dict] | None = None, raise_exc: Exception | None = None):
    """Build a chainable mock PostgREST query builder."""
    builder = MagicMock()
    for method in (
        "select",
        "insert",
        "update",
        "delete",
        "eq",
        "order",
        "range",
        "limit",
    ):
        getattr(builder, method).return_value = builder

    if raise_exc is not None:
        builder.execute.side_effect = raise_exc
    else:
        builder.execute.return_value = SimpleNamespace(data=return_data or [])
    return builder


# ---------------------------------------------------------------------------
# 1. Configuration & Lazy Client Validation
# ---------------------------------------------------------------------------


def test_settings_supabase_configured_flag() -> None:
    empty = Settings(supabase_url="", supabase_anon_key="", supabase_service_role_key="")
    assert empty.is_supabase_configured is False
    assert empty.gemini_embedding_dimensions == 1536

    configured = Settings(
        supabase_url="https://example.supabase.co",
        supabase_anon_key="anon-key",
    )
    assert configured.is_supabase_configured is True


def test_missing_supabase_credentials_raises_configuration_error() -> None:
    empty = Settings(supabase_url="", supabase_anon_key="", supabase_service_role_key="")
    with pytest.raises(ConfigurationError):
        get_supabase_admin_client(empty)
    with pytest.raises(ConfigurationError):
        get_supabase_anon_client(empty)
    with pytest.raises(ConfigurationError):
        get_supabase_user_client("fake-jwt", empty)

    url_only = Settings(
        supabase_url="https://example.supabase.co",
        supabase_anon_key="",
        supabase_service_role_key="",
    )
    with pytest.raises(ConfigurationError):
        get_supabase_admin_client(url_only)


# ---------------------------------------------------------------------------
# 2. Repository Operations & User Isolation (Mocked Supabase Client)
# ---------------------------------------------------------------------------


def test_source_repository_crud_and_user_isolation() -> None:
    user_id = uuid4()
    source_id = uuid4()
    now = datetime.now(timezone.utc).isoformat()
    sample_row = {
        "id": str(source_id),
        "user_id": str(user_id),
        "url": "https://example.com/article",
        "title": "Example Article",
        "domain": "example.com",
        "content_hash": None,
        "status": "pending",
        "error_message": None,
        "created_at": now,
        "updated_at": now,
    }

    builder = _make_query_builder([sample_row])
    client = MagicMock()
    client.table.return_value = builder

    repo = SourceRepository(client)
    created = repo.create(user_id=user_id, url="https://example.com/article", domain="example.com")
    assert created.id == source_id
    assert created.user_id == user_id
    assert created.status == "pending"

    fetched = repo.get_by_id(source_id=source_id, user_id=user_id)
    assert fetched is not None
    builder.eq.assert_any_call("id", str(source_id))
    builder.eq.assert_any_call("user_id", str(user_id))

    deleted = repo.delete(source_id=source_id, user_id=user_id)
    assert deleted is True


def test_repository_wraps_client_errors_in_database_error() -> None:
    builder = _make_query_builder(raise_exc=RuntimeError("connection refused"))
    client = MagicMock()
    client.table.return_value = builder

    repo = SourceRepository(client)
    with pytest.raises(DatabaseError) as exc_info:
        repo.list_by_user(user_id=uuid4())
    assert "list sources" in exc_info.value.message


def test_conversation_message_and_report_repositories() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    msg_id = uuid4()
    report_id = uuid4()
    now = datetime.now(timezone.utc).isoformat()

    conv_row = {
        "id": str(conv_id),
        "user_id": str(user_id),
        "title": "AI Research",
        "created_at": now,
        "updated_at": now,
    }
    msg_row = {
        "id": str(msg_id),
        "conversation_id": str(conv_id),
        "user_id": str(user_id),
        "role": "user",
        "content": "What is RAG?",
        "citations": [],
        "created_at": now,
    }
    report_row = {
        "id": str(report_id),
        "user_id": str(user_id),
        "conversation_id": str(conv_id),
        "title": "RAG Report",
        "content": "# Report",
        "source_references": [],
        "pdf_storage_path": None,
        "created_at": now,
    }

    client = MagicMock()
    client.table.side_effect = [
        _make_query_builder([conv_row]),
        _make_query_builder([msg_row]),
        _make_query_builder([report_row]),
    ]

    conv = ConversationRepository(client).create(user_id=user_id, title="AI Research")
    msg = MessageRepository(client).create(
        conversation_id=conv.id, user_id=user_id, role="user", content="What is RAG?"
    )
    report = ReportRepository(client).create(
        user_id=user_id, title="RAG Report", content="# Report", conversation_id=conv.id
    )

    assert conv.id == conv_id
    assert msg.role == "user"
    assert report.id == report_id


# ---------------------------------------------------------------------------
# 3. Similarity Search Query Construction & Validation
# ---------------------------------------------------------------------------


def test_similarity_search_params_construction_and_validation() -> None:
    user_id = uuid4()
    source_id = uuid4()
    valid_vec = [0.01] * 1536

    params = ChunkRepository.build_similarity_search_params(
        user_id=user_id,
        query_embedding=valid_vec,
        match_threshold=0.7,
        match_count=5,
        source_ids=[source_id],
    )
    assert params["filter_user_id"] == str(user_id)
    assert params["filter_source_ids"] == [str(source_id)]
    assert params["match_threshold"] == 0.7
    assert params["match_count"] == 5
    assert len(params["query_embedding"]) == 1536

    with pytest.raises(ValidationError):
        ChunkRepository.build_similarity_search_params(
            user_id=user_id,
            query_embedding=[0.01] * 384,
        )

    with pytest.raises(ValidationError):
        ChunkRepository.build_similarity_search_params(
            user_id=user_id,
            query_embedding=valid_vec,
            match_threshold=1.5,
        )


def test_chunk_repository_search_similar_calls_rpc() -> None:
    user_id = uuid4()
    source_id = uuid4()
    chunk_id = uuid4()
    rpc_row = {
        "chunk_id": str(chunk_id),
        "source_id": str(source_id),
        "user_id": str(user_id),
        "chunk_index": 0,
        "content": "Grounded evidence chunk.",
        "token_count": 4,
        "metadata": {"section": "intro"},
        "source_url": "https://example.com",
        "source_title": "Example",
        "source_domain": "example.com",
        "similarity": 0.89,
    }

    rpc_builder = MagicMock()
    rpc_builder.execute.return_value = SimpleNamespace(data=[rpc_row])
    client = MagicMock()
    client.rpc.return_value = rpc_builder

    results = ChunkRepository(client).search_similar(
        user_id=user_id,
        query_embedding=[0.02] * 1536,
        match_threshold=0.6,
        match_count=5,
    )
    assert len(results) == 1
    assert results[0].similarity == 0.89
    assert results[0].user_id == user_id
    client.rpc.assert_called_once()


# ---------------------------------------------------------------------------
# 4. SQL Migration Static Verification
# ---------------------------------------------------------------------------


def test_sql_migrations_exist_and_enforce_pgvector_and_rls() -> None:
    migrations_dir = Path(__file__).resolve().parents[2] / "database" / "migrations"
    expected_files = [
        "001_enable_pgvector.sql",
        "002_create_core_tables.sql",
        "003_vector_index_and_search.sql",
        "004_enable_rls_policies.sql",
    ]
    contents = {}
    for fname in expected_files:
        fpath = migrations_dir / fname
        assert fpath.is_file(), f"Missing migration file: {fname}"
        contents[fname] = fpath.read_text(encoding="utf-8")

    assert "CREATE EXTENSION IF NOT EXISTS vector" in contents["001_enable_pgvector.sql"]
    assert "embedding vector(1536)" in contents["002_create_core_tables.sql"]
    assert "USING hnsw (embedding vector_cosine_ops)" in contents["003_vector_index_and_search.sql"]
    assert "match_document_chunks" in contents["003_vector_index_and_search.sql"]
    assert "auth.uid()" in contents["003_vector_index_and_search.sql"]

    rls_sql = contents["004_enable_rls_policies.sql"]
    for table in ("sources", "document_chunks", "conversations", "messages", "research_reports"):
        assert f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY" in rls_sql
