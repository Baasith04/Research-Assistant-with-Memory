"""Targeted automated tests for Gemini failure, timeout, retry-bound, credential, and report-API edge cases."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors

from app.api.v1.chat import get_rag_service
from app.api.v1.comparisons import get_comparison_analysis_service
from app.api.v1.reports import (
    get_report_generation_service,
    get_report_persistence_service,
)
from app.core.exceptions import ConfigurationError, DatabaseError
from app.core.security import AuthenticatedUser, get_current_user
from app.main import create_app
from app.models.database import ChunkSearchResult, SourceRecord
from app.repositories.report_idempotency_repository import IdempotencyClaimResult
from app.services.comparison_analysis_service import ComparisonAnalysisService
from app.services.comparison_service import ComparisonRetrievalService
from app.services.gemini_service import GeminiAnswerService, GenerationError
from app.services.rag_service import RAGService
from app.services.report_generation_service import ReportGenerationService
from app.services.report_persistence_service import ReportPersistenceService


def _make_source(user_id: UUID, title: str = "Doc", url: str = "https://a.example.com") -> SourceRecord:
    now = datetime.now(timezone.utc)
    return SourceRecord(
        id=uuid4(),
        user_id=user_id,
        url=url,
        title=title,
        domain="example.com",
        content_hash="h",
        status="completed",
        error_message=None,
        created_at=now,
        updated_at=now,
    )


def _make_chunk(user_id: UUID, source: SourceRecord, content: str = "Fact.") -> ChunkSearchResult:
    return ChunkSearchResult(
        chunk_id=uuid4(),
        source_id=source.id,
        user_id=user_id,
        chunk_index=0,
        content=content,
        token_count=5,
        metadata={},
        source_url=source.url,
        source_title=source.title,
        source_domain=source.domain,
        similarity=0.9,
    )


class _StubSourceRepo:
    def __init__(self, sources: list[SourceRecord]) -> None:
        self._sources = sources

    def list_by_user(self, user_id: UUID, limit: int = 50, offset: int = 0) -> list[SourceRecord]:
        return [s for s in self._sources if s.user_id == user_id]

    def get_by_ids(self, source_ids: list[UUID], user_id: UUID) -> list[SourceRecord]:
        wanted = set(source_ids)
        return [s for s in self._sources if s.id in wanted and s.user_id == user_id]


class _StubChunkRepo:
    def __init__(self, chunks_by_source: dict[UUID, list[ChunkSearchResult]]) -> None:
        self._chunks = chunks_by_source

    def search_similar(self, *, user_id: UUID, query_embedding: list[float], match_threshold: float = 0.5, match_count: int = 10, source_ids: list[UUID] | None = None):
        if source_ids:
            out: list[ChunkSearchResult] = []
            for sid in source_ids:
                out.extend(self._chunks.get(sid, []))
            return out[:match_count]
        all_c = [c for lst in self._chunks.values() for c in lst]
        return all_c[:match_count]


class _StubEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.01] * 1536


# ---------------------------------------------------------------------------
# 1. Gemini timeout handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: httpx.TimeoutException("read timed out against upstream"),
        lambda: TimeoutError("deadline exceeded"),
    ],
)
def test_gemini_timeout_across_chat_comparison_and_reports(exc_factory) -> None:
    user_id = uuid4()
    s1 = _make_source(user_id, "S1", "https://a.example.com")
    s2 = _make_source(user_id, "S2", "https://b.example.com")
    c1 = _make_chunk(user_id, s1, "Chunk 1")
    c2 = _make_chunk(user_id, s2, "Chunk 2")

    # Chat endpoint timeout
    chat_client = MagicMock()
    chat_client.models.generate_content.side_effect = exc_factory()
    rag = RAGService(
        source_repo=_StubSourceRepo([s1]),  # type: ignore[arg-type]
        chunk_repo=_StubChunkRepo({s1.id: [c1]}),  # type: ignore[arg-type]
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
        answer_service=GeminiAnswerService(client=chat_client, max_retries=2, retry_base_delay=0.0),
    )

    # Comparison analysis endpoint timeout
    comp_client = MagicMock()
    comp_client.models.generate_content.side_effect = exc_factory()
    retrieval = ComparisonRetrievalService(
        source_repo=_StubSourceRepo([s1, s2]),  # type: ignore[arg-type]
        chunk_repo=_StubChunkRepo({s1.id: [c1], s2.id: [c2]}),  # type: ignore[arg-type]
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
    )
    analysis_svc = ComparisonAnalysisService(
        retrieval_service=retrieval, client=comp_client, max_retries=2, retry_base_delay=0.0
    )

    # Report generation endpoint timeout (analysis succeeds, report call times out)
    ok_analysis = json.dumps({"insufficient_evidence": False, "agreements": [], "contradictions": [], "research_gaps": []})
    ok_analysis_client = MagicMock()
    ok_analysis_client.models.generate_content.return_value = SimpleNamespace(text=ok_analysis)
    rpt_client = MagicMock()
    rpt_client.models.generate_content.side_effect = exc_factory()
    report_svc = ReportGenerationService(
        analysis_service=ComparisonAnalysisService(retrieval_service=retrieval, client=ok_analysis_client),
        client=rpt_client,
        max_retries=2,
        retry_base_delay=0.0,
    )

    app = create_app()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=user_id, email="u@example.com", access_token="tok"
    )
    app.dependency_overrides[get_rag_service] = lambda: rag
    app.dependency_overrides[get_comparison_analysis_service] = lambda: analysis_svc
    app.dependency_overrides[get_report_generation_service] = lambda: report_svc
    tc = TestClient(app)

    r_chat = tc.post("/api/v1/chat/ask", json={"question": "What is Fact?"})
    r_comp = tc.post("/api/v1/comparisons/analyze", json={"topic": "Compare", "source_ids": [str(s1.id), str(s2.id)]})
    r_rpt = tc.post("/api/v1/reports/generate", json={"topic": "Compare", "source_ids": [str(s1.id), str(s2.id)]})

    for resp in (r_chat, r_comp, r_rpt):
        assert resp.status_code == 502
        body = resp.json()
        assert body["error"]["code"] == "generation_error"
        assert "Traceback" not in resp.text
        assert "read timed out" not in resp.text
        assert "deadline exceeded" not in resp.text

    # Timeouts are not in RETRYABLE_STATUS_CODES, so 1 attempt each
    assert chat_client.models.generate_content.call_count == 1
    assert comp_client.models.generate_content.call_count == 1
    assert rpt_client.models.generate_content.call_count == 1


# ---------------------------------------------------------------------------
# 2. GeminiAnswerService retry bounds (429 and 503 with max_retries > 0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status_code,expected_http",
    [
        (429, 429),
        (503, 502),
    ],
)
def test_gemini_answer_service_retry_bounds_429_and_503(status_code: int, expected_http: int) -> None:
    user_id = uuid4()
    s1 = _make_source(user_id)
    c1 = _make_chunk(user_id, s1)
    client = MagicMock()
    client.models.generate_content.side_effect = genai_errors.APIError(
        status_code, {"error": {"message": f"upstream {status_code}"}}
    )

    svc = GeminiAnswerService(client=client, max_retries=2, retry_base_delay=0.0)
    with pytest.raises(GenerationError) as exc_info:
        svc.generate_grounded_answer(question="Test?", chunks=[c1])

    assert exc_info.value.status_code == expected_http
    # 1 initial call + 2 retries = 3 calls
    assert client.models.generate_content.call_count == 3


# ---------------------------------------------------------------------------
# 3. Invalid API credentials (401/403 non-retryable & missing config)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("auth_code", [401, 403])
def test_invalid_api_credentials_not_retried_and_safe_error(auth_code: int) -> None:
    user_id = uuid4()
    s1 = _make_source(user_id, "S1", "https://a.example.com")
    s2 = _make_source(user_id, "S2", "https://b.example.com")
    c1 = _make_chunk(user_id, s1)
    c2 = _make_chunk(user_id, s2)

    err = genai_errors.APIError(auth_code, {"error": {"message": "API key invalid: AIzaSecretDummy"}})

    ans_client = MagicMock()
    ans_client.models.generate_content.side_effect = err
    ans_svc = GeminiAnswerService(client=ans_client, max_retries=2, retry_base_delay=0.0)
    with pytest.raises(GenerationError) as exc_ans:
        ans_svc.generate_grounded_answer(question="Q?", chunks=[c1])
    assert exc_ans.value.status_code == 502
    assert "AIzaSecretDummy" not in exc_ans.value.message
    assert ans_client.models.generate_content.call_count == 1

    retrieval = ComparisonRetrievalService(
        source_repo=_StubSourceRepo([s1, s2]),  # type: ignore[arg-type]
        chunk_repo=_StubChunkRepo({s1.id: [c1], s2.id: [c2]}),  # type: ignore[arg-type]
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
    )
    comp_client = MagicMock()
    comp_client.models.generate_content.side_effect = err
    comp_svc = ComparisonAnalysisService(
        retrieval_service=retrieval, client=comp_client, max_retries=2, retry_base_delay=0.0
    )
    with pytest.raises(GenerationError) as exc_comp:
        comp_svc.analyze(user_id=user_id, topic="Compare", source_ids=[s1.id, s2.id])
    assert exc_comp.value.status_code == 502
    assert "AIzaSecretDummy" not in exc_comp.value.message
    assert comp_client.models.generate_content.call_count == 1

    ok_analysis = MagicMock()
    ok_analysis.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps({"insufficient_evidence": False, "agreements": [], "contradictions": [], "research_gaps": []})
    )
    rpt_client = MagicMock()
    rpt_client.models.generate_content.side_effect = err
    rpt_svc = ReportGenerationService(
        analysis_service=ComparisonAnalysisService(retrieval_service=retrieval, client=ok_analysis),
        client=rpt_client,
        max_retries=2,
        retry_base_delay=0.0,
    )
    with pytest.raises(GenerationError) as exc_rpt:
        rpt_svc.generate(user_id=user_id, topic="Compare", source_ids=[s1.id, s2.id])
    assert exc_rpt.value.status_code == 502
    assert "AIzaSecretDummy" not in exc_rpt.value.message
    assert rpt_client.models.generate_content.call_count == 1


def test_missing_api_key_in_comparison_and_report_services() -> None:
    user_id = uuid4()
    s1 = _make_source(user_id, "S1", "https://a.example.com")
    s2 = _make_source(user_id, "S2", "https://b.example.com")
    c1 = _make_chunk(user_id, s1)
    c2 = _make_chunk(user_id, s2)
    retrieval = ComparisonRetrievalService(
        source_repo=_StubSourceRepo([s1, s2]),  # type: ignore[arg-type]
        chunk_repo=_StubChunkRepo({s1.id: [c1], s2.id: [c2]}),  # type: ignore[arg-type]
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
    )

    comp_svc = ComparisonAnalysisService(retrieval_service=retrieval, api_key="")
    with pytest.raises(ConfigurationError):
        comp_svc.analyze(user_id=user_id, topic="Compare", source_ids=[s1.id, s2.id])

    ok_analysis = MagicMock()
    ok_analysis.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps({"insufficient_evidence": False, "agreements": [], "contradictions": [], "research_gaps": []})
    )
    rpt_svc = ReportGenerationService(
        analysis_service=ComparisonAnalysisService(retrieval_service=retrieval, client=ok_analysis),
        api_key="",
    )
    with pytest.raises(ConfigurationError):
        rpt_svc.generate(user_id=user_id, topic="Compare", source_ids=[s1.id, s2.id])


# ---------------------------------------------------------------------------
# 4. Report API failure handling & mark_failed() failure + stale recovery
# ---------------------------------------------------------------------------


def test_post_reports_api_failure_leaves_no_report_and_recovers_if_mark_failed_errors() -> None:
    user_id = uuid4()
    s1 = _make_source(user_id, "S1", "https://a.example.com")
    s2 = _make_source(user_id, "S2", "https://b.example.com")
    c1 = _make_chunk(user_id, s1, "C1")
    c2 = _make_chunk(user_id, s2, "C2")

    class _MemReportRepo:
        def __init__(self) -> None:
            self.rows: dict = {}

        def create(self, user_id, title, content, **kwargs):
            from app.models.database import ResearchReportRecord

            rec = ResearchReportRecord(
                id=uuid4(),
                user_id=user_id,
                conversation_id=kwargs.get("conversation_id"),
                title=title,
                content=content,
                source_references=kwargs.get("source_references") or [],
                pdf_storage_path=None,
                created_at=datetime.now(timezone.utc),
            )
            self.rows[rec.id] = rec
            return rec

    class _IdemRepoWithMarkFailedError:
        def __init__(self) -> None:
            self.rows: dict[tuple[UUID, str], dict] = {}
            self.fail_mark_failed = True
            self.stale_elapsed = False

        def claim(self, *, user_id: UUID, idempotency_key: str, request_hash: str, stale_after_seconds: int = 120, ttl_seconds: int = 600):
            key = (user_id, idempotency_key)
            row = self.rows.get(key)
            if row is None:
                self.rows[key] = {"status": "in_progress", "request_hash": request_hash, "report_id": None, "response_payload": None}
                return IdempotencyClaimResult(outcome="acquired")
            if row["status"] == "in_progress" and self.stale_elapsed:
                self.rows[key] = {"status": "in_progress", "request_hash": request_hash, "report_id": None, "response_payload": None}
                return IdempotencyClaimResult(outcome="acquired")
            if row["status"] == "completed":
                return IdempotencyClaimResult(outcome="completed", report_id=row["report_id"], response_payload=row["response_payload"])
            return IdempotencyClaimResult(outcome="in_progress")

        def get_status(self, *, user_id: UUID, idempotency_key: str):
            return self.rows.get((user_id, idempotency_key))

        def mark_completed(self, *, user_id: UUID, idempotency_key: str, report_id, response_payload):
            self.rows[(user_id, idempotency_key)] = {
                "status": "completed",
                "request_hash": self.rows[(user_id, idempotency_key)]["request_hash"],
                "report_id": report_id,
                "response_payload": response_payload,
            }

        def mark_failed(self, *, user_id: UUID, idempotency_key: str):
            if self.fail_mark_failed:
                raise DatabaseError("mark_failed DB error")
            self.rows[(user_id, idempotency_key)]["status"] = "failed"

    retrieval = ComparisonRetrievalService(
        source_repo=_StubSourceRepo([s1, s2]),  # type: ignore[arg-type]
        chunk_repo=_StubChunkRepo({s1.id: [c1], s2.id: [c2]}),  # type: ignore[arg-type]
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
    )
    ok_analysis = json.dumps({"insufficient_evidence": False, "agreements": [], "contradictions": [], "research_gaps": []})
    ok_report = json.dumps(
        {
            "title": "Recovered Report",
            "topic_and_objective": "Compare",
            "executive_summary": "Summary",
            "introduction_and_background": "Intro",
            "individual_source_findings": [],
            "overall_analysis": "Overall",
            "conclusion": "Conc",
        }
    )

    gemini_calls = {"n": 0}
    rpt_client = MagicMock()

    def _report_side_effect(**kwargs):
        gemini_calls["n"] += 1
        if gemini_calls["n"] == 1:
            raise genai_errors.APIError(503, {"error": {"message": "unavailable"}})
        return SimpleNamespace(text=ok_report)

    rpt_client.models.generate_content.side_effect = _report_side_effect
    analysis_client = MagicMock()
    analysis_client.models.generate_content.return_value = SimpleNamespace(text=ok_analysis)

    gen_svc = ReportGenerationService(
        analysis_service=ComparisonAnalysisService(retrieval_service=retrieval, client=analysis_client),
        client=rpt_client,
        max_retries=0,
        retry_base_delay=0.0,
    )
    report_repo = _MemReportRepo()
    idem_repo = _IdemRepoWithMarkFailedError()
    persistence_svc = ReportPersistenceService(
        report_repo=report_repo,  # type: ignore[arg-type]
        generation_service=gen_svc,
        idempotency_repo=idem_repo,  # type: ignore[arg-type]
    )

    app = create_app()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=user_id, email="u@example.com", access_token="tok"
    )
    app.dependency_overrides[get_report_persistence_service] = lambda: persistence_svc
    tc = TestClient(app)

    # First attempt: Gemini 503 AND mark_failed() raises DatabaseError
    r_fail = tc.post(
        "/api/v1/reports",
        headers={"Idempotency-Key": "idem-mark-fail-1"},
        json={"topic": "Compare", "source_ids": [str(s1.id), str(s2.id)]},
    )
    assert r_fail.status_code == 502
    assert r_fail.json()["error"]["code"] == "generation_error"
    assert len(report_repo.rows) == 0
    # Key remains in_progress because mark_failed() failed
    assert idem_repo.rows[(user_id, "idem-mark-fail-1")]["status"] == "in_progress"

    # Once stale threshold elapses, stale recovery reclaims the key and retry succeeds
    idem_repo.stale_elapsed = True
    r_ok = tc.post(
        "/api/v1/reports",
        headers={"Idempotency-Key": "idem-mark-fail-1"},
        json={"topic": "Compare", "source_ids": [str(s1.id), str(s2.id)]},
    )
    assert r_ok.status_code == 201
    assert r_ok.json()["saved"] is True
    assert len(report_repo.rows) == 1
    assert idem_repo.rows[(user_id, "idem-mark-fail-1")]["status"] == "completed"


# ---------------------------------------------------------------------------
# 6. Structured JSON parsing, Markdown fences, retries & safe diagnostics
# ---------------------------------------------------------------------------


def test_gemini_valid_json_parsed_attr_and_markdown_fences() -> None:
    from app.services.gemini_service import GroundedAnswerPayload

    user_id = uuid4()
    s1 = _make_source(user_id)
    c1 = _make_chunk(user_id, s1)

    # 1. Standard JSON text
    client_ok = MagicMock()
    client_ok.models.generate_content.return_value = SimpleNamespace(
        text='{"answer": "Grounded.", "insufficient_context": false, "cited_chunk_indices": [0]}'
    )
    svc_ok = GeminiAnswerService(client=client_ok, max_retries=2, retry_base_delay=0.0)
    res_ok = svc_ok.generate_grounded_answer(question="Q?", chunks=[c1])
    assert res_ok.answer == "Grounded."
    assert res_ok.cited_chunk_indices == [0]
    assert client_ok.models.generate_content.call_count == 1

    # 2. SDK response.parsed GroundedAnswerPayload
    client_parsed = MagicMock()
    client_parsed.models.generate_content.return_value = SimpleNamespace(
        text="",
        parsed=GroundedAnswerPayload(
            answer="From parsed.", insufficient_context=False, cited_chunk_indices=[0]
        ),
    )
    svc_parsed = GeminiAnswerService(client=client_parsed, max_retries=1, retry_base_delay=0.0)
    res_parsed = svc_parsed.generate_grounded_answer(question="Q?", chunks=[c1])
    assert res_parsed.answer == "From parsed."
    assert client_parsed.models.generate_content.call_count == 1

    # 3. Markdown ```json ... ``` fenced JSON
    client_fence = MagicMock()
    client_fence.models.generate_content.return_value = SimpleNamespace(
        text='```json\n{"answer": "Fenced.", "insufficient_context": false, "cited_chunk_indices": [0]}\n```'
    )
    svc_fence = GeminiAnswerService(client=client_fence, max_retries=1, retry_base_delay=0.0)
    res_fence = svc_fence.generate_grounded_answer(question="Q?", chunks=[c1])
    assert res_fence.answer == "Fenced."
    assert client_fence.models.generate_content.call_count == 1

    # 4. Arbitrary surrounding prose around fenced JSON is still rejected
    client_prose = MagicMock()
    client_prose.models.generate_content.return_value = SimpleNamespace(
        text='Here is your JSON:\n```json\n{"answer": "Nope.", "insufficient_context": false, "cited_chunk_indices": []}\n```'
    )
    svc_prose = GeminiAnswerService(client=client_prose, max_retries=1, retry_base_delay=0.0)
    with pytest.raises(GenerationError, match="malformed"):
        svc_prose.generate_grounded_answer(question="Q?", chunks=[c1])
    assert client_prose.models.generate_content.call_count == 2


@pytest.mark.parametrize(
    "bad_response_factory,expected_category,expected_msg",
    [
        (
            lambda: SimpleNamespace(
                text='{"answer": "Truncated',
                candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=120,
                    candidates_token_count=1024,
                    thoughts_token_count=0,
                    total_token_count=1144,
                ),
            ),
            "JSONDecodeError",
            "malformed",
        ),
        (
            lambda: SimpleNamespace(
                text='{"insufficient_context": false, "cited_chunk_indices": ["bad"]}',
                candidates=[SimpleNamespace(finish_reason="STOP")],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=100,
                    candidates_token_count=20,
                    thoughts_token_count=None,
                    total_token_count=120,
                ),
            ),
            "ValidationError",
            "malformed",
        ),
        (
            lambda: SimpleNamespace(
                text="   ",
                candidates=[SimpleNamespace(finish_reason="STOP")],
                usage_metadata=None,
            ),
            "empty_response",
            "empty response",
        ),
    ],
)
def test_gemini_malformed_validation_and_empty_responses_retry_and_log_safely(
    caplog,
    bad_response_factory,
    expected_category: str,
    expected_msg: str,
) -> None:
    import logging

    user_id = uuid4()
    s1 = _make_source(user_id)
    secret_chunk = "SECRET_CHUNK_BODY_XYZ"
    secret_question = "SECRET_USER_QUESTION_ABC"
    c1 = _make_chunk(user_id, s1, content=secret_chunk)

    client = MagicMock()
    client.models.generate_content.side_effect = [
        bad_response_factory(),
        bad_response_factory(),
        bad_response_factory(),
    ]
    svc = GeminiAnswerService(client=client, max_retries=2, retry_base_delay=0.0)

    with caplog.at_level(logging.WARNING, logger="app.services.gemini_service"):
        with pytest.raises(GenerationError, match=expected_msg) as exc_info:
            svc.generate_grounded_answer(question=secret_question, chunks=[c1])

    assert exc_info.value.status_code == 502
    assert client.models.generate_content.call_count == 3

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 3
    assert any(f"category={expected_category}" in w for w in warnings)
    joined = "\n".join(warnings)
    assert secret_chunk not in joined
    assert secret_question not in joined
    assert "Truncated" not in joined


def test_gemini_first_attempt_malformed_second_attempt_valid_succeeds() -> None:
    user_id = uuid4()
    s1 = _make_source(user_id)
    c1 = _make_chunk(user_id, s1)

    client = MagicMock()
    client.models.generate_content.side_effect = [
        SimpleNamespace(
            text='{"answer": "Cut off',
            candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
            usage_metadata=SimpleNamespace(
                prompt_token_count=90,
                candidates_token_count=512,
                thoughts_token_count=0,
                total_token_count=602,
            ),
        ),
        SimpleNamespace(
            text='{"answer": "Recovered answer.", "insufficient_context": false, "cited_chunk_indices": [0]}',
            candidates=[SimpleNamespace(finish_reason="STOP")],
        ),
    ]
    svc = GeminiAnswerService(client=client, max_retries=2, retry_base_delay=0.0)

    result = svc.generate_grounded_answer(question="Test?", chunks=[c1])
    assert result.answer == "Recovered answer."
    assert result.cited_chunk_indices == [0]
    assert client.models.generate_content.call_count == 2
