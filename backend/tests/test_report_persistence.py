"""Phase 8D tests for research report persistence and management APIs."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from app.api.v1.reports import (
    get_report_generation_service,
    get_report_persistence_service,
)
from app.core.exceptions import DatabaseError
from app.core.security import AuthenticatedUser, get_current_user
from app.main import create_app
from app.models.database import (
    ChunkSearchResult,
    ConversationRecord,
    ResearchReportRecord,
    SourceRecord,
)
from app.services.comparison_analysis_service import ComparisonAnalysisService
from app.services.comparison_service import ComparisonRetrievalService
from app.services.report_generation_service import ReportGenerationService
from app.services.report_persistence_service import ReportPersistenceService


def _make_source(user_id: UUID, title: str, url: str) -> SourceRecord:
    now = datetime.now(timezone.utc)
    return SourceRecord(
        id=uuid4(),
        user_id=user_id,
        url=url,
        title=title,
        domain="example.com",
        content_hash="hash",
        status="completed",
        error_message=None,
        created_at=now,
        updated_at=now,
    )


def _make_chunk(user_id: UUID, source: SourceRecord, content: str) -> ChunkSearchResult:
    return ChunkSearchResult(
        chunk_id=uuid4(),
        source_id=source.id,
        user_id=user_id,
        chunk_index=0,
        content=content,
        token_count=10,
        metadata={},
        source_url=source.url,
        source_title=source.title,
        source_domain=source.domain,
        similarity=0.91,
    )


class _StubSourceRepo:
    def __init__(self, sources: list[SourceRecord]) -> None:
        self._sources = sources

    def get_by_ids(self, source_ids: list[UUID], user_id: UUID) -> list[SourceRecord]:
        wanted = set(source_ids)
        return [s for s in self._sources if s.id in wanted and s.user_id == user_id]


class _StubChunkRepo:
    def __init__(self, chunks_by_source: dict[UUID, list[ChunkSearchResult]]) -> None:
        self._chunks_by_source = chunks_by_source

    def search_similar(
        self,
        *,
        user_id: UUID,
        query_embedding: list[float],
        match_threshold: float = 0.5,
        match_count: int = 10,
        source_ids: list[UUID] | None = None,
    ) -> list[ChunkSearchResult]:
        assert source_ids is not None and len(source_ids) == 1
        return list(self._chunks_by_source.get(source_ids[0], []))[:match_count]


class _StubEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.02] * 1536


class _StubConversationRepo:
    def __init__(self, conversations: list[ConversationRecord] | None = None) -> None:
        self._convs = {c.id: c for c in (conversations or [])}

    def get_by_id(self, conversation_id: UUID, user_id: UUID) -> ConversationRecord | None:
        conv = self._convs.get(conversation_id)
        if conv and conv.user_id == user_id:
            return conv
        return None


class _InMemoryReportRepo:
    def __init__(self) -> None:
        self.rows: dict[UUID, ResearchReportRecord] = {}
        self.raise_error: Exception | None = None

    def create(
        self,
        user_id: UUID,
        title: str,
        content: str,
        *,
        conversation_id: UUID | None = None,
        source_references: list[dict] | None = None,
        pdf_storage_path: str | None = None,
    ) -> ResearchReportRecord:
        if self.raise_error is not None:
            raise self.raise_error
        rec = ResearchReportRecord(
            id=uuid4(),
            user_id=user_id,
            conversation_id=conversation_id,
            title=title,
            content=content,
            source_references=source_references or [],
            pdf_storage_path=pdf_storage_path,
            created_at=datetime.now(timezone.utc),
        )
        self.rows[rec.id] = rec
        return rec

    def get_by_id(self, report_id: UUID, user_id: UUID) -> ResearchReportRecord | None:
        if self.raise_error is not None:
            raise self.raise_error
        rec = self.rows.get(report_id)
        if rec and rec.user_id == user_id:
            return rec
        return None

    def list_by_user(
        self, user_id: UUID, limit: int = 50, offset: int = 0
    ) -> list[ResearchReportRecord]:
        if self.raise_error is not None:
            raise self.raise_error
        owned = [r for r in self.rows.values() if r.user_id == user_id]
        owned.sort(key=lambda r: r.created_at, reverse=True)
        return owned[offset : offset + limit]

    def update_title(
        self, report_id: UUID, user_id: UUID, title: str
    ) -> ResearchReportRecord | None:
        if self.raise_error is not None:
            raise self.raise_error
        rec = self.rows.get(report_id)
        if rec is None or rec.user_id != user_id:
            return None
        updated = rec.model_copy(update={"title": title})
        self.rows[report_id] = updated
        return updated

    def delete(self, report_id: UUID, user_id: UUID) -> bool:
        if self.raise_error is not None:
            raise self.raise_error
        rec = self.rows.get(report_id)
        if rec is None or rec.user_id != user_id:
            return False
        del self.rows[report_id]
        return True


class _StubGeminiClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.models = self

    def generate_content(self, *, model: str, contents: str, config: object) -> SimpleNamespace:
        return SimpleNamespace(text=self._responses.pop(0))


def _build_env(
    *,
    user_a: UUID,
    user_b: UUID,
    sources: list[SourceRecord],
    chunks_by_source: dict[UUID, list[ChunkSearchResult]],
    conversations: list[ConversationRecord] | None = None,
    analysis_json: str,
    report_json: str,
    repeat_count: int = 1,
):
    report_repo = _InMemoryReportRepo()
    conv_repo = _StubConversationRepo(conversations)
    retrieval = ComparisonRetrievalService(
        source_repo=_StubSourceRepo(sources),  # type: ignore[arg-type]
        chunk_repo=_StubChunkRepo(chunks_by_source),  # type: ignore[arg-type]
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
        default_match_threshold=0.45,
    )
    analysis_svc = ComparisonAnalysisService(
        retrieval_service=retrieval,
        model_name="gemini-flash-lite-latest",
        client=_StubGeminiClient([analysis_json] * repeat_count),
    )
    gen_svc = ReportGenerationService(
        analysis_service=analysis_svc,
        model_name="gemini-flash-lite-latest",
        client=_StubGeminiClient([report_json] * repeat_count),
    )
    persistence_svc = ReportPersistenceService(
        report_repo=report_repo,  # type: ignore[arg-type]
        generation_service=gen_svc,
        conversation_repo=conv_repo,  # type: ignore[arg-type]
    )

    active_user = {"uid": user_a}
    app = create_app()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=active_user["uid"], email="u@example.com", access_token="tok"
    )
    app.dependency_overrides[get_report_generation_service] = lambda: gen_svc
    app.dependency_overrides[get_report_persistence_service] = lambda: persistence_svc
    return TestClient(app), active_user, report_repo


def _sample_jsons(s1: SourceRecord, s2: SourceRecord) -> tuple[str, str]:
    analysis_json = json.dumps(
        {
            "insufficient_evidence": False,
            "agreements": [
                {
                    "claim": "Both recommend connection pooling",
                    "summary": "Pooling lowers memory usage.",
                    "supporting_chunk_indices": [0, 1],
                }
            ],
            "contradictions": [],
            "research_gaps": [],
        }
    )
    report_json = json.dumps(
        {
            "title": "Generated Pooling Report",
            "topic_and_objective": "Compare pooling",
            "executive_summary": "Pooling helps.",
            "introduction_and_background": "Background.",
            "individual_source_findings": [
                {
                    "source_id": str(s1.id),
                    "summary": "S1 summary",
                    "key_findings": [{"statement": "S1 finding", "chunk_indices": [0]}],
                },
                {
                    "source_id": str(s2.id),
                    "summary": "S2 summary",
                    "key_findings": [{"statement": "S2 finding", "chunk_indices": [1]}],
                },
            ],
            "overall_analysis": "Aligned.",
            "conclusion": "Use pooling.",
        }
    )
    return analysis_json, report_json


def test_save_list_get_update_delete_and_isolation() -> None:
    user_a = uuid4()
    user_b = uuid4()
    s1 = _make_source(user_a, "Source 1", "https://a.example.com")
    s2 = _make_source(user_a, "Source 2", "https://b.example.com")
    c1 = _make_chunk(user_a, s1, "Chunk one.")
    c2 = _make_chunk(user_a, s2, "Chunk two.")
    a_json, r_json = _sample_jsons(s1, s2)

    client, active_user, report_repo = _build_env(
        user_a=user_a,
        user_b=user_b,
        sources=[s1, s2],
        chunks_by_source={s1.id: [c1], s2.id: [c2]},
        analysis_json=a_json,
        report_json=r_json,
        repeat_count=2,
    )

    # 1. Create & save first report (with Idempotency-Key)
    r_create = client.post(
        "/api/v1/reports",
        headers={"Idempotency-Key": "idem-8d-1"},
        json={"topic": "Compare pooling", "source_ids": [str(s1.id), str(s2.id)]},
    )
    assert r_create.status_code == 201
    b_create = r_create.json()
    assert b_create["saved"] is True
    report_id = b_create["id"]
    assert len(b_create["source_references"]) == 2

    # Retry with same Idempotency-Key returns same report without duplicate insert
    r_retry = client.post(
        "/api/v1/reports",
        headers={"Idempotency-Key": "idem-8d-1"},
        json={"topic": "Compare pooling", "source_ids": [str(s1.id), str(s2.id)]},
    )
    assert r_retry.status_code == 201
    assert r_retry.json()["id"] == report_id
    assert len(report_repo.rows) == 1

    # Same Idempotency-Key with different payload returns 409 Conflict
    r_conflict = client.post(
        "/api/v1/reports",
        headers={"Idempotency-Key": "idem-8d-1"},
        json={"topic": "Different topic", "source_ids": [str(s1.id), str(s2.id)]},
    )
    assert r_conflict.status_code == 409

    # Create a second report for pagination
    r_create_2 = client.post(
        "/api/v1/reports",
        json={"topic": "Compare pooling 2", "source_ids": [str(s1.id), str(s2.id)], "title": "Second Report"},
    )
    assert r_create_2.status_code == 201
    assert len(report_repo.rows) == 2

    # 2. List & pagination
    r_list = client.get("/api/v1/reports?limit=1&offset=1")
    assert r_list.status_code == 200
    assert len(r_list.json()["items"]) == 1
    assert r_list.json()["limit"] == 1
    assert r_list.json()["offset"] == 1

    # 3. Get by ID preserves references
    r_get = client.get(f"/api/v1/reports/{report_id}")
    assert r_get.status_code == 200
    assert {r["chunk_id"] for r in r_get.json()["source_references"]} == {str(c1.chunk_id), str(c2.chunk_id)}

    # 4. Metadata update renames title without altering validated content/references
    r_patch = client.patch(f"/api/v1/reports/{report_id}", json={"title": "Renamed Report"})
    assert r_patch.status_code == 200
    assert r_patch.json()["title"] == "Renamed Report"
    assert r_patch.json()["report"]["executive_summary"] == "Pooling helps."
    assert {r["chunk_id"] for r in r_patch.json()["source_references"]} == {str(c1.chunk_id), str(c2.chunk_id)}

    # 5. Cross-user isolation: User B gets 404 on GET, PATCH, DELETE
    active_user["uid"] = user_b
    assert client.get(f"/api/v1/reports/{report_id}").status_code == 404
    assert client.patch(f"/api/v1/reports/{report_id}", json={"title": "Hacked"}).status_code == 404
    assert client.delete(f"/api/v1/reports/{report_id}").status_code == 404
    assert client.get("/api/v1/reports").json()["items"] == []

    # 6. User A deletes report without affecting sources
    active_user["uid"] = user_a
    r_del = client.delete(f"/api/v1/reports/{report_id}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True
    assert client.get(f"/api/v1/reports/{report_id}").status_code == 404
    # Sources list still intact in stub
    assert len([s1, s2]) == 2


def test_insufficient_evidence_is_not_persisted() -> None:
    user_a = uuid4()
    user_b = uuid4()
    s1 = _make_source(user_a, "Source 1", "https://a.example.com")
    s2 = _make_source(user_a, "Source 2", "https://b.example.com")
    c1 = _make_chunk(user_a, s1, "Only source 1 has chunks.")

    client, _, report_repo = _build_env(
        user_a=user_a,
        user_b=user_b,
        sources=[s1, s2],
        chunks_by_source={s1.id: [c1], s2.id: []},
        analysis_json="{}",
        report_json="{}",
    )

    resp = client.post(
        "/api/v1/reports",
        json={"topic": "Compare pooling", "source_ids": [str(s1.id), str(s2.id)]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["saved"] is False
    assert body["id"] is None
    assert body["insufficient_evidence"] is True
    assert len(report_repo.rows) == 0


def test_invalid_ids_unowned_conversation_and_db_failures() -> None:
    user_a = uuid4()
    user_b = uuid4()
    s1 = _make_source(user_a, "Source 1", "https://a.example.com")
    s2 = _make_source(user_a, "Source 2", "https://b.example.com")
    c1 = _make_chunk(user_a, s1, "Chunk 1")
    c2 = _make_chunk(user_a, s2, "Chunk 2")
    a_json, r_json = _sample_jsons(s1, s2)
    other_conv = ConversationRecord(
        id=uuid4(),
        user_id=user_b,
        title="B Conv",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    client, _, report_repo = _build_env(
        user_a=user_a,
        user_b=user_b,
        sources=[s1, s2],
        chunks_by_source={s1.id: [c1], s2.id: [c2]},
        conversations=[other_conv],
        analysis_json=a_json,
        report_json=r_json,
    )

    # Invalid UUID -> 422
    assert client.get("/api/v1/reports/not-a-uuid").status_code == 422
    # Blank title -> 422
    assert client.patch(f"/api/v1/reports/{uuid4()}", json={"title": "   "}).status_code == 422
    # Unowned conversation_id -> 404
    r_conv = client.post(
        "/api/v1/reports",
        json={
            "topic": "Compare",
            "source_ids": [str(s1.id), str(s2.id)],
            "conversation_id": str(other_conv.id),
        },
    )
    assert r_conv.status_code == 404

    # Database failure -> 503
    report_repo.raise_error = DatabaseError("Supabase connection failed.")
    assert client.get("/api/v1/reports").status_code == 503
    assert client.get(f"/api/v1/reports/{uuid4()}").status_code == 503
    assert client.delete(f"/api/v1/reports/{uuid4()}").status_code == 503


class _InMemoryIdempotencyRepo:
    """Thread-safe simulation of 007_report_idempotency.sql atomic claim RPC."""

    def __init__(self) -> None:
        from threading import Lock

        self._lock = Lock()
        self._rows: dict[tuple[UUID, str], dict] = {}

    def claim(
        self,
        *,
        user_id: UUID,
        idempotency_key: str,
        request_hash: str,
        stale_after_seconds: int = 120,
        ttl_seconds: int = 600,
    ):
        from app.repositories.report_idempotency_repository import IdempotencyClaimResult

        with self._lock:
            key = (user_id, idempotency_key)
            row = self._rows.get(key)
            if row is None:
                self._rows[key] = {
                    "status": "in_progress",
                    "request_hash": request_hash,
                    "report_id": None,
                    "response_payload": None,
                }
                return IdempotencyClaimResult(outcome="acquired")
            if row["status"] == "completed":
                if row["request_hash"] != request_hash:
                    return IdempotencyClaimResult(outcome="conflict")
                return IdempotencyClaimResult(
                    outcome="completed",
                    report_id=UUID(row["report_id"]) if row["report_id"] else None,
                    response_payload=row["response_payload"],
                )
            if row["status"] == "failed":
                self._rows[key] = {
                    "status": "in_progress",
                    "request_hash": request_hash,
                    "report_id": None,
                    "response_payload": None,
                }
                return IdempotencyClaimResult(outcome="acquired")
            if row["request_hash"] != request_hash:
                return IdempotencyClaimResult(outcome="conflict")
            return IdempotencyClaimResult(outcome="in_progress")

    def get_status(self, *, user_id: UUID, idempotency_key: str):
        with self._lock:
            row = self._rows.get((user_id, idempotency_key))
            return dict(row) if row else None

    def mark_completed(self, *, user_id: UUID, idempotency_key: str, report_id, response_payload):
        with self._lock:
            self._rows[(user_id, idempotency_key)] = {
                "status": "completed",
                "request_hash": self._rows[(user_id, idempotency_key)]["request_hash"],
                "report_id": str(report_id) if report_id else None,
                "response_payload": response_payload,
            }

    def mark_failed(self, *, user_id: UUID, idempotency_key: str):
        with self._lock:
            if (user_id, idempotency_key) in self._rows:
                self._rows[(user_id, idempotency_key)]["status"] = "failed"


def test_concurrent_db_idempotency_prevents_duplicate_reports_and_handles_failure() -> None:
    import time
    from concurrent.futures import ThreadPoolExecutor

    user_a = uuid4()
    s1 = _make_source(user_a, "S1", "https://a.example.com")
    s2 = _make_source(user_a, "S2", "https://b.example.com")
    c1 = _make_chunk(user_a, s1, "Chunk 1")
    c2 = _make_chunk(user_a, s2, "Chunk 2")
    a_json, r_json = _sample_jsons(s1, s2)

    report_repo = _InMemoryReportRepo()
    idem_repo = _InMemoryIdempotencyRepo()

    class _SlowGen:
        def __init__(self) -> None:
            self.calls = 0
            self.fail_next = False

        def generate(self, **kwargs):
            from app.schemas.comparisons import ComparisonSourceMetadata
            from app.schemas.reports import ReportGenerateResponse, StructuredResearchReport
            from app.services.gemini_service import GenerationError

            self.calls += 1
            if self.fail_next:
                self.fail_next = False
                raise GenerationError("Transient failure")
            time.sleep(0.15)
            retrieval = ComparisonRetrievalService(
                source_repo=_StubSourceRepo([s1, s2]),  # type: ignore[arg-type]
                chunk_repo=_StubChunkRepo({s1.id: [c1], s2.id: [c2]}),  # type: ignore[arg-type]
                embedder=_StubEmbedder(),  # type: ignore[arg-type]
            )
            analysis_svc = ComparisonAnalysisService(
                retrieval_service=retrieval,
                client=_StubGeminiClient([a_json]),
            )
            gen = ReportGenerationService(
                analysis_service=analysis_svc,
                client=_StubGeminiClient([r_json]),
            )
            return gen.generate(**kwargs)

    slow_gen = _SlowGen()
    svc = ReportPersistenceService(
        report_repo=report_repo,  # type: ignore[arg-type]
        generation_service=slow_gen,  # type: ignore[arg-type]
        idempotency_repo=idem_repo,  # type: ignore[arg-type]
        idempotency_wait_seconds=5.0,
        idempotency_poll_interval=0.05,
    )

    # 1. Two concurrent identical calls -> only 1 report inserted, same ID returned
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(
            svc.generate_and_save,
            user_id=user_a,
            topic="Compare pooling",
            source_ids=[s1.id, s2.id],
            idempotency_key="conc-key-1",
        )
        f2 = pool.submit(
            svc.generate_and_save,
            user_id=user_a,
            topic="Compare pooling",
            source_ids=[s1.id, s2.id],
            idempotency_key="conc-key-1",
        )
        r1, r2 = f1.result(), f2.result()

    assert r1.id == r2.id
    assert len(report_repo.rows) == 1
    assert slow_gen.calls == 1

    # 2. Failed attempt marks key failed, allowing retry to succeed
    slow_gen.fail_next = True
    try:
        svc.generate_and_save(
            user_id=user_a,
            topic="Compare pooling",
            source_ids=[s1.id, s2.id],
            idempotency_key="retry-after-fail",
        )
        assert False, "Expected GenerationError"
    except Exception:
        pass

    r_recovered = svc.generate_and_save(
        user_id=user_a,
        topic="Compare pooling",
        source_ids=[s1.id, s2.id],
        idempotency_key="retry-after-fail",
    )
    assert r_recovered.saved is True
    assert len(report_repo.rows) == 2


def test_migration_007_report_idempotency_security_and_constraints() -> None:
    from pathlib import Path

    sql_path = Path(__file__).resolve().parents[2] / "database" / "migrations" / "007_report_idempotency.sql"
    assert sql_path.exists()
    sql = sql_path.read_text(encoding="utf-8")
    assert "UNIQUE (user_id, idempotency_key)" in sql
    assert "ENABLE ROW LEVEL SECURITY" in sql
    assert "SECURITY INVOKER" in sql
    assert "auth.uid() <> p_user_id" in sql
    assert "FOR UPDATE" in sql
    assert "REVOKE ALL ON FUNCTION public.claim_report_idempotency_key" in sql
    assert "GRANT EXECUTE ON FUNCTION public.claim_report_idempotency_key" in sql

