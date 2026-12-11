"""Tests for Phase 6B: Personal Memory Foundation (user_memories, MemoryRepository, /api/v1/memories)."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app.api.v1.memories import MemoryDeps, get_memory_deps
from app.core.exceptions import ValidationError
from app.core.security import AuthenticatedUser, get_current_user
from app.main import app
from app.models.database import UserMemoryRecord
from app.repositories.memory_repository import MemoryRepository


def _make_memory(
    user_id: UUID,
    *,
    memory_id: UUID | None = None,
    memory_type: str = "preference",
    content: str = "Prefer concise bullet-point answers.",
    importance: int = 4,
    is_active: bool = True,
) -> UserMemoryRecord:
    now = datetime.now(timezone.utc)
    return UserMemoryRecord(
        id=memory_id or uuid4(),
        user_id=user_id,
        memory_type=memory_type,
        content=content,
        embedding=[0.01] * 1536,
        importance=importance,
        source_conversation_id=None,
        is_active=is_active,
        created_at=now,
        updated_at=now,
    )


# ---------------------------------------------------------------------------
# 1. Repository, Embedding Dimension & RPC Tests
# ---------------------------------------------------------------------------


def test_memory_record_parses_pgvector_string_and_repo_validates_dims() -> None:
    user_id = uuid4()
    now = datetime.now(timezone.utc).isoformat()
    rec = UserMemoryRecord.model_validate(
        {
            "id": str(uuid4()),
            "user_id": str(user_id),
            "memory_type": "profile_fact",
            "content": "PhD student studying RAG.",
            "embedding": "[" + ",".join(["0.01"] * 1536) + "]",
            "importance": 5,
            "source_conversation_id": None,
            "is_active": True,
            "created_at": now,
            "updated_at": now,
        }
    )
    assert rec.embedding is not None and len(rec.embedding) == 1536

    repo = MemoryRepository(MagicMock())
    with pytest.raises(ValidationError):
        repo.create(
            user_id=user_id,
            memory_type="preference",
            content="Too small vector",
            embedding=[0.01] * 384,
        )
    with pytest.raises(ValidationError):
        repo.update(
            memory_id=uuid4(),
            user_id=user_id,
            embedding=[0.01] * 384,
        )


def test_memory_search_rpc_params_and_execution() -> None:
    user_id = uuid4()
    mem_id = uuid4()
    now = datetime.now(timezone.utc).isoformat()
    rpc_row = {
        "memory_id": str(mem_id),
        "user_id": str(user_id),
        "memory_type": "research_goal",
        "content": "Focus on healthcare AI citations.",
        "importance": 4,
        "source_conversation_id": None,
        "is_active": True,
        "created_at": now,
        "updated_at": now,
        "similarity": 0.87,
    }
    rpc_builder = MagicMock()
    rpc_builder.execute.return_value = SimpleNamespace(data=[rpc_row])
    client = MagicMock()
    client.rpc.return_value = rpc_builder

    repo = MemoryRepository(client)
    results = repo.search_similar(
        user_id=user_id,
        query_embedding=[0.02] * 1536,
        match_threshold=0.5,
        match_count=5,
    )
    assert len(results) == 1
    assert results[0].memory_id == mem_id
    assert results[0].similarity == 0.87
    client.rpc.assert_called_once_with(
        "match_user_memories",
        {
            "query_embedding": [0.02] * 1536,
            "match_threshold": 0.5,
            "match_count": 5,
            "filter_user_id": str(user_id),
        },
    )

    with pytest.raises(ValidationError):
        repo.search_similar(user_id=user_id, query_embedding=[0.02] * 384)
    with pytest.raises(ValidationError):
        repo.search_similar(
            user_id=user_id, query_embedding=[0.02] * 1536, match_threshold=1.2
        )


# ---------------------------------------------------------------------------
# 2. Memory API Endpoints, Validation, Ownership & Active Filtering
# ---------------------------------------------------------------------------


def test_memories_endpoints_crud_validation_active_filter_and_isolation() -> None:
    client = TestClient(app)
    assert client.get("/api/v1/memories").status_code == 401

    user_a = uuid4()
    user_b = uuid4()
    active_mem = _make_memory(user_a, is_active=True)
    inactive_mem = _make_memory(
        user_a, content="Old inactive memory", is_active=False
    )
    store: dict[UUID, UserMemoryRecord] = {
        active_mem.id: active_mem,
        inactive_mem.id: inactive_mem,
    }

    memory_repo = MagicMock()
    memory_repo.create.side_effect = lambda **kw: _make_memory(
        kw["user_id"],
        memory_type=kw["memory_type"],
        content=kw["content"],
        importance=kw["importance"],
        is_active=kw["is_active"],
    )
    memory_repo.list_by_user.side_effect = lambda user_id, *, active_only, limit, offset: [
        m
        for m in store.values()
        if m.user_id == user_id and (not active_only or m.is_active)
    ]
    memory_repo.get_by_id.side_effect = lambda *, memory_id, user_id: (
        store[memory_id]
        if (memory_id in store and store[memory_id].user_id == user_id)
        else None
    )
    memory_repo.update.side_effect = lambda memory_id, user_id, **kw: (
        store[memory_id].model_copy(
            update={k: v for k, v in kw.items() if v is not None and k != "embedding"}
        )
        if (memory_id in store and store[memory_id].user_id == user_id)
        else None
    )
    memory_repo.delete.side_effect = lambda *, memory_id, user_id: (
        store.pop(memory_id, None) is not None
        if (memory_id in store and store[memory_id].user_id == user_id)
        else False
    )

    conv_repo = MagicMock()
    conv_repo.get_by_id.return_value = None  # No unowned/missing conversation

    embedder = MagicMock()
    embedder.embed_documents.side_effect = lambda texts: [[0.01] * 1536 for _ in texts]

    deps = MemoryDeps(
        memory_repo=memory_repo, conversation_repo=conv_repo, embedder=embedder
    )
    app.dependency_overrides[get_memory_deps] = lambda: deps

    try:
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            user_id=user_a, access_token="tok-a"
        )

        # Invalid requests (422)
        assert (
            client.post(
                "/api/v1/memories",
                json={"memory_type": "invalid_type", "content": "x"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/memories",
                json={"memory_type": "preference", "content": "   "},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/memories",
                json={"memory_type": "preference", "content": "ok", "importance": 9},
            ).status_code
            == 422
        )
        assert (
            client.patch(f"/api/v1/memories/{active_mem.id}", json={}).status_code
            == 422
        )

        # Unowned/missing source_conversation_id -> 404
        assert (
            client.post(
                "/api/v1/memories",
                json={
                    "memory_type": "preference",
                    "content": "Valid",
                    "source_conversation_id": str(uuid4()),
                },
            ).status_code
            == 404
        )

        # Create valid memory -> generates embedding & returns 201
        r_create = client.post(
            "/api/v1/memories",
            json={
                "memory_type": "preference",
                "content": "Always include code examples.",
                "importance": 5,
            },
        )
        assert r_create.status_code == 201
        assert r_create.json()["importance"] == 5
        embedder.embed_documents.assert_called_with(["Always include code examples."])

        # List active_only=true vs active_only=false
        r_active = client.get("/api/v1/memories?active_only=true")
        assert r_active.status_code == 200
        assert len(r_active.json()["items"]) == 1

        r_all = client.get("/api/v1/memories?active_only=false")
        assert r_all.status_code == 200
        assert len(r_all.json()["items"]) == 2

        # Get single memory
        assert client.get(f"/api/v1/memories/{active_mem.id}").status_code == 200

        # Update content re-embeds
        embedder.embed_documents.reset_mock()
        r_patch = client.patch(
            f"/api/v1/memories/{active_mem.id}",
            json={"content": "Updated preference", "is_active": False},
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["content"] == "Updated preference"
        assert r_patch.json()["is_active"] is False
        embedder.embed_documents.assert_called_once_with(["Updated preference"])

        # User B cannot GET, PATCH, or DELETE User A's memory (404)
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            user_id=user_b, access_token="tok-b"
        )
        assert client.get(f"/api/v1/memories/{active_mem.id}").status_code == 404
        assert (
            client.patch(
                f"/api/v1/memories/{active_mem.id}", json={"importance": 1}
            ).status_code
            == 404
        )
        assert client.delete(f"/api/v1/memories/{active_mem.id}").status_code == 404

        # User A deletes memory
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            user_id=user_a, access_token="tok-a"
        )
        r_del = client.delete(f"/api/v1/memories/{active_mem.id}")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True
    finally:
        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# 3. Migration 006 Security & Schema Static Verification
# ---------------------------------------------------------------------------


def test_migration_006_user_memories_security_and_schema() -> None:
    mig_path = (
        Path(__file__).resolve().parents[2]
        / "database"
        / "migrations"
        / "006_user_memories.sql"
    )
    assert mig_path.is_file()
    sql = " ".join(mig_path.read_text(encoding="utf-8").split())

    assert "CREATE TABLE IF NOT EXISTS public.user_memories" in sql
    assert "embedding vector(1536)" in sql
    assert "USING hnsw (embedding vector_cosine_ops)" in sql
    assert "ALTER TABLE public.user_memories ENABLE ROW LEVEL SECURITY" in sql
    assert "GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.user_memories TO authenticated" in sql
    assert "match_user_memories" in sql
    assert "SECURITY INVOKER" in sql
    assert "auth.uid()" in sql
    assert "FROM PUBLIC, anon" in sql
    assert "TO authenticated, service_role" in sql
