"""Phase 8A tests for multi-source research comparison retrieval."""

from datetime import datetime, timezone
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from app.api.v1.comparisons import get_comparison_service
from app.core.exceptions import BadGatewayError, DatabaseError
from app.core.security import AuthenticatedUser, get_current_user
from app.main import create_app
from app.models.database import ChunkSearchResult, SourceRecord
from app.services.comparison_service import ComparisonRetrievalService


def _make_source(
    *,
    user_id: UUID,
    source_id: UUID | None = None,
    title: str = "Test Source",
    url: str = "https://example.com/article",
    domain: str = "example.com",
    status: str = "completed",
) -> SourceRecord:
    now = datetime.now(timezone.utc)
    return SourceRecord(
        id=source_id or uuid4(),
        user_id=user_id,
        url=url,
        title=title,
        domain=domain,
        content_hash="abc123",
        status=status,
        error_message=None,
        created_at=now,
        updated_at=now,
    )


def _make_chunk(
    *,
    user_id: UUID,
    source: SourceRecord,
    chunk_index: int = 0,
    content: str = "Relevant evidence paragraph.",
    similarity: float = 0.88,
) -> ChunkSearchResult:
    return ChunkSearchResult(
        chunk_id=uuid4(),
        source_id=source.id,
        user_id=user_id,
        chunk_index=chunk_index,
        content=content,
        token_count=5,
        metadata={},
        source_url=source.url,
        source_title=source.title,
        source_domain=source.domain,
        similarity=similarity,
    )


class _StubSourceRepo:
    def __init__(self, sources: list[SourceRecord]) -> None:
        self._sources = sources
        self.raise_error: Exception | None = None

    def get_by_ids(self, source_ids: list[UUID], user_id: UUID) -> list[SourceRecord]:
        if self.raise_error is not None:
            raise self.raise_error
        wanted = set(source_ids)
        return [s for s in self._sources if s.id in wanted and s.user_id == user_id]


class _StubChunkRepo:
    def __init__(self, chunks_by_source: dict[UUID, list[ChunkSearchResult]]) -> None:
        self._chunks_by_source = chunks_by_source
        self.calls: list[dict] = []
        self.raise_error: Exception | None = None

    def search_similar(
        self,
        *,
        user_id: UUID,
        query_embedding: list[float],
        match_threshold: float = 0.5,
        match_count: int = 10,
        source_ids: list[UUID] | None = None,
    ) -> list[ChunkSearchResult]:
        if self.raise_error is not None:
            raise self.raise_error
        self.calls.append(
            {
                "user_id": user_id,
                "dims": len(query_embedding),
                "match_threshold": match_threshold,
                "match_count": match_count,
                "source_ids": source_ids,
            }
        )
        assert source_ids is not None and len(source_ids) == 1
        return list(self._chunks_by_source.get(source_ids[0], []))[:match_count]


class _StubEmbedder:
    def __init__(self, raise_error: Exception | None = None) -> None:
        self.calls: list[str] = []
        self.raise_error = raise_error

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        if self.raise_error is not None:
            raise self.raise_error
        return [0.01] * 1536


def _build_client(
    *,
    user_id: UUID,
    source_repo: _StubSourceRepo,
    chunk_repo: _StubChunkRepo,
    embedder: _StubEmbedder | None = None,
) -> TestClient:
    app = create_app()
    auth_user = AuthenticatedUser(user_id=user_id, email="user@example.com", access_token="tok")
    app.dependency_overrides[get_current_user] = lambda: auth_user
    service = ComparisonRetrievalService(
        source_repo=source_repo,  # type: ignore[arg-type]
        chunk_repo=chunk_repo,  # type: ignore[arg-type]
        embedder=embedder or _StubEmbedder(),  # type: ignore[arg-type]
        default_match_threshold=0.45,
    )
    app.dependency_overrides[get_comparison_service] = lambda: service
    return TestClient(app)


def test_two_valid_owned_sources_grouped_and_bounded() -> None:
    user_id = uuid4()
    s1 = _make_source(user_id=user_id, title="Source One", url="https://a.example.com/1")
    s2 = _make_source(user_id=user_id, title="Source Two", url="https://b.example.com/2")
    unselected = _make_source(user_id=user_id, title="Unselected", url="https://c.example.com/3")

    chunks = {
        s1.id: [
            _make_chunk(user_id=user_id, source=s1, chunk_index=0, content="S1 chunk A", similarity=0.91),
            _make_chunk(user_id=user_id, source=s1, chunk_index=1, content="S1 chunk B", similarity=0.84),
            _make_chunk(user_id=user_id, source=s1, chunk_index=2, content="S1 chunk C", similarity=0.75),
        ],
        s2.id: [
            _make_chunk(user_id=user_id, source=s2, chunk_index=0, content="S2 chunk A", similarity=0.89),
            # Simulate a rogue unselected chunk returned by repo — service must filter it out.
            _make_chunk(user_id=user_id, source=unselected, chunk_index=0, content="Rogue chunk", similarity=0.99),
        ],
        unselected.id: [
            _make_chunk(user_id=user_id, source=unselected, chunk_index=0, content="Should never appear", similarity=0.95),
        ],
    }

    chunk_repo = _StubChunkRepo(chunks)
    embedder = _StubEmbedder()
    client = _build_client(
        user_id=user_id,
        source_repo=_StubSourceRepo([s1, s2, unselected]),
        chunk_repo=chunk_repo,
        embedder=embedder,
    )

    resp = client.post(
        "/api/v1/comparisons/retrieve",
        json={
            "topic": "Compare caching strategies",
            "source_ids": [str(s1.id), str(s2.id)],
            "max_chunks_per_source": 2,
            "match_threshold": 0.5,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["topic"] == "Compare caching strategies"
    assert [m["source_id"] for m in body["selected_sources"]] == [str(s1.id), str(s2.id)]
    assert body["total_chunks"] == 3
    assert body["sources_without_results"] == []

    g1, g2 = body["chunk_groups"]
    assert g1["source_id"] == str(s1.id)
    assert g1["chunk_count"] == 2
    assert len(g1["chunks"]) == 2
    assert g2["source_id"] == str(s2.id)
    assert g2["chunk_count"] == 1
    assert g2["chunks"][0]["excerpt"] == "S2 chunk A"

    # Retrieval only queried selected sources
    assert [c["source_ids"] for c in chunk_repo.calls] == [[s1.id], [s2.id]]
    assert all(c["match_count"] == 2 and c["match_threshold"] == 0.5 for c in chunk_repo.calls)
    assert embedder.calls == ["Compare caching strategies"]


def test_duplicate_and_fewer_than_two_source_ids_rejected() -> None:
    user_id = uuid4()
    s1 = _make_source(user_id=user_id)
    client = _build_client(
        user_id=user_id,
        source_repo=_StubSourceRepo([s1]),
        chunk_repo=_StubChunkRepo({}),
    )

    # Fewer than two (1 ID)
    r_one = client.post(
        "/api/v1/comparisons/retrieve",
        json={"topic": "Compare", "source_ids": [str(s1.id)]},
    )
    assert r_one.status_code == 422

    # Fewer than two (0 IDs)
    r_zero = client.post(
        "/api/v1/comparisons/retrieve",
        json={"topic": "Compare", "source_ids": []},
    )
    assert r_zero.status_code == 422

    # Duplicate source IDs
    r_dup = client.post(
        "/api/v1/comparisons/retrieve",
        json={"topic": "Compare", "source_ids": [str(s1.id), str(s1.id)]},
    )
    assert r_dup.status_code == 422


def test_nonexistent_and_other_users_sources_return_404() -> None:
    user_a = uuid4()
    user_b = uuid4()
    s_a = _make_source(user_id=user_a)
    s_b = _make_source(user_id=user_b)

    client = _build_client(
        user_id=user_a,
        source_repo=_StubSourceRepo([s_a, s_b]),
        chunk_repo=_StubChunkRepo({}),
    )

    # Nonexistent source ID
    r_missing = client.post(
        "/api/v1/comparisons/retrieve",
        json={"topic": "Compare", "source_ids": [str(s_a.id), str(uuid4())]},
    )
    assert r_missing.status_code == 404

    # Another user's source ID returns uniform 404 without revealing ownership
    r_other = client.post(
        "/api/v1/comparisons/retrieve",
        json={"topic": "Compare", "source_ids": [str(s_a.id), str(s_b.id)]},
    )
    assert r_other.status_code == 404
    assert str(s_b.id) not in r_other.text


def test_incomplete_source_rejected_with_400() -> None:
    user_id = uuid4()
    s_done = _make_source(user_id=user_id, status="completed")
    s_pending = _make_source(user_id=user_id, status="processing")

    client = _build_client(
        user_id=user_id,
        source_repo=_StubSourceRepo([s_done, s_pending]),
        chunk_repo=_StubChunkRepo({}),
    )

    resp = client.post(
        "/api/v1/comparisons/retrieve",
        json={"topic": "Compare", "source_ids": [str(s_done.id), str(s_pending.id)]},
    )
    assert resp.status_code == 400


def test_empty_retrieval_results_reports_sources_without_results() -> None:
    user_id = uuid4()
    s1 = _make_source(user_id=user_id, title="Empty One")
    s2 = _make_source(user_id=user_id, title="Empty Two")

    client = _build_client(
        user_id=user_id,
        source_repo=_StubSourceRepo([s1, s2]),
        chunk_repo=_StubChunkRepo({s1.id: [], s2.id: []}),
    )

    resp = client.post(
        "/api/v1/comparisons/retrieve",
        json={"topic": "Unrelated topic", "source_ids": [str(s1.id), str(s2.id)]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_chunks"] == 0
    assert body["sources_without_results"] == [str(s1.id), str(s2.id)]
    assert [g["chunk_count"] for g in body["chunk_groups"]] == [0, 0]


def test_embedding_and_database_failures_return_clean_errors() -> None:
    user_id = uuid4()
    s1 = _make_source(user_id=user_id)
    s2 = _make_source(user_id=user_id)

    # Embedding failure -> 502
    c_embed_err = _build_client(
        user_id=user_id,
        source_repo=_StubSourceRepo([s1, s2]),
        chunk_repo=_StubChunkRepo({}),
        embedder=_StubEmbedder(raise_error=BadGatewayError("Embedding upstream failed.")),
    )
    r_embed = c_embed_err.post(
        "/api/v1/comparisons/retrieve",
        json={"topic": "Compare", "source_ids": [str(s1.id), str(s2.id)]},
    )
    assert r_embed.status_code == 502

    # Database failure -> 503
    chunk_repo_err = _StubChunkRepo({})
    chunk_repo_err.raise_error = DatabaseError("Database RPC failed.")
    c_db_err = _build_client(
        user_id=user_id,
        source_repo=_StubSourceRepo([s1, s2]),
        chunk_repo=chunk_repo_err,
    )
    r_db = c_db_err.post(
        "/api/v1/comparisons/retrieve",
        json={"topic": "Compare", "source_ids": [str(s1.id), str(s2.id)]},
    )
    assert r_db.status_code == 503


def test_unauthenticated_comparison_request_rejected() -> None:
    app = create_app()
    client = TestClient(app)
    resp = client.post(
        "/api/v1/comparisons/retrieve",
        json={"topic": "Compare", "source_ids": [str(uuid4()), str(uuid4())]},
    )
    assert resp.status_code == 401
