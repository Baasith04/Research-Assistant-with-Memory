"""Phase 1 Make.com internal integration tests (auth, ownership, SSRF, embeddings, atomic storage)."""

import math
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from app.api.internal.make import MakeInternalDeps, get_make_internal_deps
from app.core.config import Settings
from app.core.exceptions import ValidationError
from app.main import create_app
from app.models.database import SourceRecord
from app.services.scraper import ScrapedPage


def _make_settings(secret: str = "test-make-secret") -> Settings:
    return Settings(
        make_webhook_secret=secret,
        supabase_url="https://example.supabase.co",
        supabase_anon_key="anon",
        supabase_service_role_key="service-role",
    )


def _source_record(
    *,
    user_id: UUID,
    url: str = "https://example.com/article",
    status: str = "pending",
    content_hash: str | None = None,
    active_job_id: UUID | None = None,
) -> SourceRecord:
    now = datetime.now(timezone.utc)
    return SourceRecord(
        id=uuid4(),
        user_id=user_id,
        url=url,
        title=None,
        domain="example.com",
        content_hash=content_hash,
        status=status,  # type: ignore[arg-type]
        error_message=None,
        active_job_id=active_job_id,
        created_at=now,
        updated_at=now,
    )


def _build_test_client(
    *,
    settings: Settings,
    source_repo: MagicMock | None = None,
    chunk_repo: MagicMock | None = None,
    scraper: MagicMock | None = None,
):
    from app.core.config import get_settings

    app = create_app(settings_override=settings)
    app.dependency_overrides[get_settings] = lambda: settings

    deps = MakeInternalDeps(
        source_repo=source_repo or MagicMock(),
        chunk_repo=chunk_repo or MagicMock(),
        scraper=scraper or MagicMock(),
        settings=settings,
    )
    app.dependency_overrides[get_make_internal_deps] = lambda: deps
    return TestClient(app), deps


def test_make_endpoints_require_valid_secret() -> None:
    user_id = uuid4()
    source_id = uuid4()
    job_id = uuid4()

    # Missing or wrong secret -> 401
    client, _ = _build_test_client(settings=_make_settings("expected-secret"))
    payload = {"job_id": str(job_id), "source_id": str(source_id), "user_id": str(user_id)}
    assert client.post("/api/internal/make/fetch-url", json=payload).status_code == 401
    assert (
        client.post(
            "/api/internal/make/fetch-url",
            headers={"X-Make-Secret": "wrong-secret"},
            json=payload,
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/internal/make/callback",
            headers={"X-Make-Secret": "wrong-secret"},
            json={**payload, "status": "failed", "error_message": "boom"},
        ).status_code
        == 401
    )

    # Unconfigured secret -> 500 ConfigurationError
    client_no_cfg, _ = _build_test_client(settings=_make_settings(""))
    assert (
        client_no_cfg.post(
            "/api/internal/make/fetch-url",
            headers={"X-Make-Secret": "anything"},
            json=payload,
        ).status_code
        == 500
    )


def test_make_fetch_url_ownership_and_ssrf_protection(monkeypatch) -> None:
    owner_id = uuid4()
    other_id = uuid4()
    src = _source_record(user_id=owner_id, url="https://example.com/research")

    source_repo = MagicMock()
    source_repo.get_by_id.side_effect = (
        lambda *, source_id, user_id: src if source_id == src.id and user_id == owner_id else None
    )

    scraper = MagicMock()
    scraper.fetch = AsyncMock(
        return_value=ScrapedPage(
            final_url="https://example.com/research",
            domain="example.com",
            status_code=200,
            content_type="text/html",
            encoding="utf-8",
            html="<html><body><p>Research content</p></body></html>",
        )
    )

    client, _ = _build_test_client(
        settings=_make_settings(),
        source_repo=source_repo,
        scraper=scraper,
    )

    # Cross-user ownership check -> 404
    r_other = client.post(
        "/api/internal/make/fetch-url",
        headers={"X-Make-Secret": "test-make-secret"},
        json={"job_id": str(uuid4()), "source_id": str(src.id), "user_id": str(other_id)},
    )
    assert r_other.status_code == 404

    # SSRF check: private/metadata IP URL blocked before scraper.fetch runs
    ssrf_src = _source_record(user_id=owner_id, url="http://169.254.169.254/latest/meta-data/")
    source_repo.get_by_id.side_effect = lambda *, source_id, user_id: ssrf_src
    r_ssrf = client.post(
        "/api/internal/make/fetch-url",
        headers={"X-Make-Secret": "test-make-secret"},
        json={"job_id": str(uuid4()), "source_id": str(ssrf_src.id), "user_id": str(owner_id)},
    )
    assert r_ssrf.status_code == 400
    scraper.fetch.assert_not_called()

    # Valid owner + public URL -> transitions to processing and returns HTML
    source_repo.get_by_id.side_effect = (
        lambda *, source_id, user_id: src if source_id == src.id and user_id == owner_id else None
    )
    monkeypatch.setattr(
        "app.api.internal.make.validate_and_resolve_url",
        lambda url, max_length=2048: SimpleNamespace(normalized_url=url, domain="example.com"),
    )
    r_ok = client.post(
        "/api/internal/make/fetch-url",
        headers={"X-Make-Secret": "test-make-secret"},
        json={"job_id": str(uuid4()), "source_id": str(src.id), "user_id": str(owner_id)},
    )
    assert r_ok.status_code == 200
    assert r_ok.headers.get("cache-control") == "no-store"
    assert r_ok.json()["html"] == "<html><body><p>Research content</p></body></html>"
    source_repo.update_status.assert_called_once_with(
        source_id=src.id,
        user_id=owner_id,
        status="processing",
        error_message=None,
    )


def test_make_callback_validates_embeddings_and_stores_atomically() -> None:
    owner_id = uuid4()
    src = _source_record(user_id=owner_id, status="processing")

    source_repo = MagicMock()
    source_repo.get_by_id.side_effect = (
        lambda *, source_id, user_id: src if source_id == src.id and user_id == owner_id else None
    )
    chunk_repo = MagicMock()
    chunk_repo.replace_source_chunks.return_value = [SimpleNamespace(id=uuid4())]

    client, _ = _build_test_client(
        settings=_make_settings(),
        source_repo=source_repo,
        chunk_repo=chunk_repo,
    )
    headers = {"X-Make-Secret": "test-make-secret"}

    # Wrong dimension (384 != 1536) -> 422
    r_bad_dim = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(uuid4()),
            "source_id": str(src.id),
            "user_id": str(owner_id),
            "status": "completed",
            "chunks": [
                {"chunk_index": 0, "content": "Chunk", "token_count": 1, "embedding": [0.1] * 384}
            ],
        },
    )
    assert r_bad_dim.status_code == 422

    # Zero-norm 1536-dim vector -> 422
    r_zero = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(uuid4()),
            "source_id": str(src.id),
            "user_id": str(owner_id),
            "status": "completed",
            "chunks": [
                {"chunk_index": 0, "content": "Chunk", "token_count": 1, "embedding": [0.0] * 1536}
            ],
        },
    )
    assert r_zero.status_code == 400

    # Valid unnormalized 1536-dim vector -> normalized & stored atomically
    raw_vec = [2.0] + [0.0] * 1535
    r_ok = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(uuid4()),
            "source_id": str(src.id),
            "user_id": str(owner_id),
            "status": "completed",
            "title": "Parsed Title",
            "content_hash": "hash123",
            "chunks": [
                {
                    "chunk_index": 0,
                    "content": "Valid chunk content.",
                    "token_count": 3,
                    "embedding": raw_vec,
                    "metadata": {"source_url": src.url},
                }
            ],
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["chunks_stored"] == 1
    assert r_ok.json()["ignored"] is False

    call_kwargs = chunk_repo.replace_source_chunks.call_args.kwargs
    stored_vec = call_kwargs["chunks"][0]["embedding"]
    assert len(stored_vec) == 1536
    assert math.isclose(stored_vec[0], 1.0, rel_tol=1e-6)


def test_make_callback_stale_protection_and_failure_chunk_preservation() -> None:
    owner_id = uuid4()
    headers = {"X-Make-Secret": "test-make-secret"}

    # Completed source ignores stale failed callback (when not reprocess)
    completed_src = _source_record(user_id=owner_id, status="completed", content_hash="abc")
    source_repo = MagicMock()
    source_repo.get_by_id.return_value = completed_src
    chunk_repo = MagicMock()

    client, _ = _build_test_client(
        settings=_make_settings(),
        source_repo=source_repo,
        chunk_repo=chunk_repo,
    )
    r_stale = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(uuid4()),
            "source_id": str(completed_src.id),
            "user_id": str(owner_id),
            "status": "failed",
            "error_message": "Late timeout",
        },
    )
    assert r_stale.status_code == 200
    assert r_stale.json()["ignored"] is True
    assert r_stale.json()["status"] == "completed"
    source_repo.update_status.assert_not_called()

    # Reprocess failure preserves existing chunks
    reprocess_src = _source_record(user_id=owner_id, status="processing", content_hash="abc")
    source_repo.get_by_id.return_value = reprocess_src
    r_reproc_fail = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(uuid4()),
            "source_id": str(reprocess_src.id),
            "user_id": str(owner_id),
            "status": "failed",
            "is_reprocess": True,
            "error_message": "Gemini 503",
        },
    )
    assert r_reproc_fail.status_code == 200
    assert r_reproc_fail.json()["status"] == "failed"
    chunk_repo.delete_by_source.assert_not_called()

    # Fresh ingestion failure (content_hash=None) cleans up partial chunks
    fresh_src = _source_record(user_id=owner_id, status="processing", content_hash=None)
    source_repo.get_by_id.return_value = fresh_src
    r_fresh_fail = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(uuid4()),
            "source_id": str(fresh_src.id),
            "user_id": str(owner_id),
            "status": "failed",
            "error_message": "Empty text",
        },
    )
    assert r_fresh_fail.status_code == 200
    chunk_repo.delete_by_source.assert_called_once_with(
        source_id=fresh_src.id,
        user_id=owner_id,
    )


def test_make_stale_job_a_rejected_after_job_b_and_duplicate_callbacks_idempotent() -> None:
    owner_id = uuid4()
    job_a = uuid4()
    job_b = uuid4()
    headers = {"X-Make-Secret": "test-make-secret"}

    # Job B is active and already completed
    src_b_done = _source_record(
        user_id=owner_id,
        status="completed",
        content_hash="hash_b",
        active_job_id=job_b,
    )
    source_repo = MagicMock()
    source_repo.get_by_id.return_value = src_b_done
    chunk_repo = MagicMock()

    client, _ = _build_test_client(
        settings=_make_settings(),
        source_repo=source_repo,
        chunk_repo=chunk_repo,
    )

    # 1. Stale fetch-url from Job A -> 409 Conflict
    r_fetch_stale = client.post(
        "/api/internal/make/fetch-url",
        headers=headers,
        json={"job_id": str(job_a), "source_id": str(src_b_done.id), "user_id": str(owner_id)},
    )
    assert r_fetch_stale.status_code == 409

    # 2. Stale completion from Job A (even with is_reprocess=True and different content_hash) -> ignored
    r_comp_stale = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(job_a),
            "source_id": str(src_b_done.id),
            "user_id": str(owner_id),
            "status": "completed",
            "content_hash": "hash_a",
            "is_reprocess": True,
            "chunks": [
                {"chunk_index": 0, "content": "Stale A", "token_count": 2, "embedding": [0.1] * 1536}
            ],
        },
    )
    assert r_comp_stale.status_code == 200
    assert r_comp_stale.json()["ignored"] is True
    assert r_comp_stale.json()["status"] == "completed"
    chunk_repo.replace_source_chunks.assert_not_called()

    # 3. Stale failure from Job A (even with is_reprocess=True) -> ignored
    r_fail_stale = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(job_a),
            "source_id": str(src_b_done.id),
            "user_id": str(owner_id),
            "status": "failed",
            "is_reprocess": True,
            "error_message": "Stale A failure",
        },
    )
    assert r_fail_stale.status_code == 200
    assert r_fail_stale.json()["ignored"] is True
    source_repo.update_status.assert_not_called()

    # 4. Duplicate completed callback for active Job B (even with is_reprocess=True & content_hash=None) -> idempotent
    r_dup_b = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(job_b),
            "source_id": str(src_b_done.id),
            "user_id": str(owner_id),
            "status": "completed",
            "content_hash": None,
            "is_reprocess": True,
            "chunks": [
                {"chunk_index": 0, "content": "Job B", "token_count": 2, "embedding": [0.1] * 1536}
            ],
        },
    )
    assert r_dup_b.status_code == 200
    assert r_dup_b.json()["ignored"] is True
    chunk_repo.replace_source_chunks.assert_not_called()


def test_make_callback_schema_limits_and_413_body_limit(monkeypatch) -> None:
    from app.api.internal import make as make_mod

    owner_id = uuid4()
    src = _source_record(user_id=owner_id, status="processing", active_job_id=uuid4())
    source_repo = MagicMock()
    source_repo.get_by_id.return_value = src

    client, _ = _build_test_client(settings=_make_settings(), source_repo=source_repo)
    headers = {"X-Make-Secret": "test-make-secret"}

    # > 20,000 chars in a single chunk -> 422
    r_long_chunk = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(src.active_job_id),
            "source_id": str(src.id),
            "user_id": str(owner_id),
            "status": "completed",
            "chunks": [
                {"chunk_index": 0, "content": "x" * 20001, "token_count": 1, "embedding": [0.1] * 1536}
            ],
        },
    )
    assert r_long_chunk.status_code == 422

    # > 200 chunks -> 422
    r_too_many = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(src.active_job_id),
            "source_id": str(src.id),
            "user_id": str(owner_id),
            "status": "completed",
            "chunks": [
                {"chunk_index": i, "content": "ok", "token_count": 1, "embedding": [0.1] * 1536}
                for i in range(201)
            ],
        },
    )
    assert r_too_many.status_code == 422

    # Body exceeding MAX_CALLBACK_BODY_BYTES -> 413 Payload Too Large
    monkeypatch.setattr(make_mod, "MAX_CALLBACK_BODY_BYTES", 256)
    r_413 = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(src.active_job_id),
            "source_id": str(src.id),
            "user_id": str(owner_id),
            "status": "failed",
            "error_message": "z" * 300,
        },
    )
    assert r_413.status_code == 413


def test_make_callback_accepts_standard_and_make_aggregator_payloads() -> None:
    owner_id = uuid4()
    headers = {"X-Make-Secret": "test-make-secret"}

    # 1. Standard callback payload
    src_std = _source_record(user_id=owner_id, status="processing", active_job_id=uuid4())
    source_repo_std = MagicMock()
    source_repo_std.get_by_id.return_value = src_std
    chunk_repo_std = MagicMock()
    chunk_repo_std.replace_source_chunks.return_value = [MagicMock()]
    client_std, _ = _build_test_client(
        settings=_make_settings(), source_repo=source_repo_std, chunk_repo=chunk_repo_std
    )
    r_std = client_std.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(src_std.active_job_id),
            "source_id": str(src_std.id),
            "user_id": str(owner_id),
            "status": "completed",
            "chunks": [
                {
                    "chunk_index": 0,
                    "content": "Standard chunk text.",
                    "token_count": 4,
                    "embedding": [0.2] * 1536,
                    "metadata": {"url": "https://example.com/article"},
                }
            ],
        },
    )
    assert r_std.status_code == 200
    assert r_std.json()["chunks_stored"] == 1

    # 2. Make Array Aggregator payload with uppercase Data (19 items)
    src_upper = _source_record(user_id=owner_id, status="processing", active_job_id=uuid4())
    source_repo_upper = MagicMock()
    source_repo_upper.get_by_id.return_value = src_upper
    chunk_repo_upper = MagicMock()
    chunk_repo_upper.replace_source_chunks.return_value = [MagicMock() for _ in range(19)]
    client_upper, _ = _build_test_client(
        settings=_make_settings(), source_repo=source_repo_upper, chunk_repo=chunk_repo_upper
    )
    r_upper = client_upper.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(src_upper.active_job_id),
            "source_id": str(src_upper.id),
            "user_id": str(owner_id),
            "status": "completed",
            "chunks": [
                {
                    "i": 1 + idx * 1600,
                    "current_chunk": f"Make chunk {idx}",
                    "Data": {"embedding": {"values": [0.1] * 1536}},
                }
                for idx in range(19)
            ],
        },
    )
    assert r_upper.status_code == 200
    assert r_upper.json()["chunks_stored"] == 19
    stored_arg = chunk_repo_upper.replace_source_chunks.call_args.kwargs["chunks"]
    assert len(stored_arg) == 19
    assert stored_arg[0]["chunk_index"] == 1
    assert stored_arg[1]["chunk_index"] == 2
    assert stored_arg[2]["chunk_index"] == 3
    assert stored_arg[0]["content"] == "Make chunk 0"
    assert stored_arg[0]["token_count"] == 0
    assert stored_arg[0]["metadata"] == {}
    assert len(stored_arg[0]["embedding"]) == 1536

    # 3. Make Array Aggregator payload with lowercase data
    src_lower = _source_record(user_id=owner_id, status="processing", active_job_id=uuid4())
    source_repo_lower = MagicMock()
    source_repo_lower.get_by_id.return_value = src_lower
    chunk_repo_lower = MagicMock()
    chunk_repo_lower.replace_source_chunks.return_value = [MagicMock()]
    client_lower, _ = _build_test_client(
        settings=_make_settings(), source_repo=source_repo_lower, chunk_repo=chunk_repo_lower
    )
    r_lower = client_lower.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(src_lower.active_job_id),
            "source_id": str(src_lower.id),
            "user_id": str(owner_id),
            "status": "completed",
            "chunks": [
                {
                    "i": 0,
                    "current_chunk": "Lowercase data chunk",
                    "data": {"embedding": {"values": [0.3] * 1536}},
                }
            ],
        },
    )
    assert r_lower.status_code == 200
    assert r_lower.json()["chunks_stored"] == 1


def test_make_aggregator_payload_rejects_invalid_embedding_and_empty_content() -> None:
    owner_id = uuid4()
    src = _source_record(user_id=owner_id, status="processing", active_job_id=uuid4())
    source_repo = MagicMock()
    source_repo.get_by_id.return_value = src
    client, _ = _build_test_client(settings=_make_settings(), source_repo=source_repo)
    headers = {"X-Make-Secret": "test-make-secret"}

    # Missing Data.embedding.values -> 422
    r_missing = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(src.active_job_id),
            "source_id": str(src.id),
            "user_id": str(owner_id),
            "status": "completed",
            "chunks": [{"i": 0, "current_chunk": "Valid text", "Data": {}}],
        },
    )
    assert r_missing.status_code == 422

    # Wrong embedding dimension -> 422
    r_bad_dim = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(src.active_job_id),
            "source_id": str(src.id),
            "user_id": str(owner_id),
            "status": "completed",
            "chunks": [
                {"i": 0, "current_chunk": "Valid text", "Data": {"embedding": {"values": [0.1] * 10}}}
            ],
        },
    )
    assert r_bad_dim.status_code == 422

    # Empty / whitespace current_chunk -> 422
    r_empty = client.post(
        "/api/internal/make/callback",
        headers=headers,
        json={
            "job_id": str(src.active_job_id),
            "source_id": str(src.id),
            "user_id": str(owner_id),
            "status": "completed",
            "chunks": [
                {"i": 0, "current_chunk": "   ", "Data": {"embedding": {"values": [0.1] * 1536}}}
            ],
        },
    )
    assert r_empty.status_code == 422


def test_make_aggregator_offset_to_chunk_index_normalization() -> None:
    from app.schemas.make import MakeChunkPayload

    vec = [0.1] * 1536
    for offset, expected_index in [(1, 1), (1601, 2), (3201, 3)]:
        chunk = MakeChunkPayload.model_validate(
            {
                "i": offset,
                "current_chunk": f"Chunk at offset {offset}",
                "Data": {"embedding": {"values": vec}},
            }
        )
        assert chunk.chunk_index == expected_index
        assert chunk.token_count == 0
        assert chunk.metadata == {}
