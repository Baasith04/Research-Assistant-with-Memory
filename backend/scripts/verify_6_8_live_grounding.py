"""Phase 6.8 — Live Gemini Grounding Acceptance Testing.

Exercises the real Gemini grounding verifier (`GroundingVerificationService`),
`ComparisonAnalysisService`, `ReportGenerationService`, and `ReportPersistenceService`
against live Supabase Cloud (User A authenticated RLS client) and live Gemini APIs.

Rules:
- Never prints or logs API keys, passwords, tokens, or .env contents.
- Uses clearly identifiable synthetic test documents.
- Instruments `GroundingVerificationService` without mocking Gemini responses.
- Cleans up only temporary records created during this run.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

from dotenv import dotenv_values

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.core.database import get_supabase_anon_client, get_supabase_user_client
from app.core.security import verify_supabase_jwt
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.report_idempotency_repository import ReportIdempotencyRepository
from app.repositories.report_repository import ReportRepository
from app.repositories.source_repository import SourceRepository
from app.schemas.reports import ReportCreateRequest
from app.services.comparison_analysis_service import ComparisonAnalysisService
from app.services.comparison_service import ComparisonRetrievalService
from app.services.embedding_service import EmbeddingService
from app.services.grounding_validator import (
    ClaimVerificationRequest,
    GroundingBatchPayload,
    GroundingVerificationService,
    VerifiedClaimResult,
    _quote_exists_in_excerpts,
)
from app.services.report_generation_service import ReportGenerationService
from app.services.report_persistence_service import ReportPersistenceService


@dataclass
class VerifierTrace:
    calls: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)


def _instrument_verifier(verifier: GroundingVerificationService, trace: VerifierTrace) -> None:
    """Wrap _call_verifier and verify_claims to record real Gemini calls without mocking."""
    orig_call = verifier._call_verifier
    orig_verify = verifier.verify_claims

    def _wrapped_call(requests: list[ClaimVerificationRequest]) -> GroundingBatchPayload:
        t0 = time.perf_counter()
        try:
            payload = orig_call(requests)
            trace.calls += 1
            trace.latencies_ms.append(round((time.perf_counter() - t0) * 1000, 1))
            return payload
        except Exception as exc:
            trace.calls += 1
            trace.latencies_ms.append(round((time.perf_counter() - t0) * 1000, 1))
            trace.errors.append(f"{type(exc).__name__}: {exc}")
            raise

    def _wrapped_verify(requests: list[ClaimVerificationRequest]) -> dict[str, VerifiedClaimResult]:
        req_map = {r.claim_id: r for r in requests}
        out = orig_verify(requests)
        for cid, res in out.items():
            req = req_map[cid]
            py_quote_ok = _quote_exists_in_excerpts(res.supporting_quote, req.excerpts)
            trace.results.append(
                {
                    "claim_id": cid,
                    "claim": req.claim,
                    "verdict": res.verdict,
                    "supporting_quote": res.supporting_quote,
                    "python_quote_confirmed": py_quote_ok,
                    "reason": res.reason,
                }
            )
        return out

    verifier._call_verifier = _wrapped_call  # type: ignore[method-assign]
    verifier.verify_claims = _wrapped_verify  # type: ignore[method-assign]


def _seed_synthetic_source(
    *,
    src_repo: SourceRepository,
    chunk_repo: ChunkRepository,
    embedder: EmbeddingService,
    user_id: UUID,
    title: str,
    slug: str,
    content: str,
) -> UUID:
    run_tag = uuid4().hex[:8]
    url = f"https://synthetic-test.example.invalid/phase68/{slug}-{run_tag}"
    src = src_repo.create(
        user_id=user_id,
        url=url,
        title=title,
        domain="synthetic-test.example.invalid",
        status="completed",
    )
    vectors = embedder.embed_documents([content])
    chunk_repo.replace_source_chunks(
        source_id=src.id,
        user_id=user_id,
        chunks=[
            {
                "chunk_index": 0,
                "content": content,
                "token_count": len(content.split()),
                "embedding": vectors[0],
                "metadata": {"synthetic_test": True, "phase": "6.8", "slug": slug},
            }
        ],
        title=title,
        content_hash=f"phase68-{slug}-{run_tag}",
    )
    return src.id


def main() -> int:
    settings = get_settings()
    env = dotenv_values(BACKEND_DIR / ".env")
    email = env.get("TEST_USER_EMAIL", "")
    password = env.get("TEST_USER_PASSWORD", "")
    if not email or not password:
        print("BLOCKED: TEST_USER_EMAIL / TEST_USER_PASSWORD not configured.")
        return 2
    if not settings.gemini_api_key or not settings.is_supabase_configured:
        print("BLOCKED: GEMINI_API_KEY or Supabase configuration missing.")
        return 2

    # Authenticate User A
    anon = get_supabase_anon_client(settings)
    auth_res = anon.auth.sign_in_with_password({"email": email, "password": password})
    access_token = auth_res.session.access_token
    auth_user = verify_supabase_jwt(access_token, settings)
    user_id = auth_user.user_id

    user_client = get_supabase_user_client(access_token, settings)
    src_repo = SourceRepository(user_client)
    chunk_repo = ChunkRepository(user_client)
    report_repo = ReportRepository(user_client)
    idemp_repo = ReportIdempotencyRepository(user_client)
    embedder = EmbeddingService(
        api_key=settings.gemini_api_key,
        model_name=settings.gemini_embedding_model,
        dimensions=settings.gemini_embedding_dimensions,
    )

    # Record baseline counts before creating temporary records
    baseline_sources_total = len(src_repo.list_by_user(user_id=user_id, limit=200, offset=0))
    baseline_reports_total = len(report_repo.list_by_user(user_id=user_id, limit=200, offset=0))

    created_source_ids: list[UUID] = []
    created_report_ids: list[UUID] = []
    summary: dict[str, Any] = {
        "gemini_model": settings.gemini_model,
        "embedding_model": settings.gemini_embedding_model,
        "baseline_sources": baseline_sources_total,
        "baseline_reports": baseline_reports_total,
        "seeded_sources": {},
        "scenarios": {},
        "cleanup": {},
    }

    try:
        # Step 2: Seed synthetic documents A, B, C, C2, D
        doc_a = (
            "SYNTHETIC TEST DOCUMENT A. Standard Alpha has identifier STD-A. "
            "Standard Alpha was published in 2023. Standard Alpha applies to fictional Scenario A. "
            "Standard Alpha explicitly does not claim equivalence with Standard Beta."
        )
        doc_b = (
            "SYNTHETIC TEST DOCUMENT B. Standard Beta has identifier STD-B. "
            "Standard Beta was published in 2024. Standard Beta applies to fictional Scenario B. "
            "Standard Beta explicitly states that it is distinct from Standard Alpha."
        )
        doc_c = (
            "SYNTHETIC TEST DOCUMENT C. Under identical conditions and the same defined test, "
            "System X has a response time of 100 ms. Under identical conditions and the same defined test, "
            "System Y has a response time of 200 ms."
        )
        doc_c2 = (
            "SYNTHETIC TEST DOCUMENT C2. Under identical conditions and the same defined test as Document C, "
            "System X has a response time of 200 ms."
        )
        doc_d = (
            "SYNTHETIC TEST DOCUMENT D. Under a different workload, System X has a response time of 150 ms. "
            "The workload in Document D differs from Document C."
        )

        for key, title, content in [
            ("doc_a", "[SYNTHETIC 6.8] Document A — Standard Alpha", doc_a),
            ("doc_b", "[SYNTHETIC 6.8] Document B — Standard Beta", doc_b),
            ("doc_c", "[SYNTHETIC 6.8] Document C — System Benchmark", doc_c),
            ("doc_c2", "[SYNTHETIC 6.8] Document C2 — Counter Benchmark", doc_c2),
            ("doc_d", "[SYNTHETIC 6.8] Document D — Different Workload", doc_d),
        ]:
            sid = _seed_synthetic_source(
                src_repo=src_repo,
                chunk_repo=chunk_repo,
                embedder=embedder,
                user_id=user_id,
                title=title,
                slug=key,
                content=content,
            )
            created_source_ids.append(sid)
            summary["seeded_sources"][key] = str(sid)

        retrieval_svc = ComparisonRetrievalService.from_settings(
            source_repo=src_repo,
            chunk_repo=chunk_repo,
            settings=settings,
        )

        # Verify retrieval returns expected chunks for A & B
        ret_ab = retrieval_svc.retrieve_raw_chunks(
            user_id=user_id,
            topic="Standard Alpha Standard Beta identifier equivalence",
            source_ids=[UUID(summary["seeded_sources"]["doc_a"]), UUID(summary["seeded_sources"]["doc_b"])],
            max_chunks_per_source=2,
            match_threshold=0.25,
        )
        summary["retrieval_ab_chunks"] = len(ret_ab.all_chunks)

        # ------------------------------------------------------------------
        # TEST 1: Positive entailment
        # ------------------------------------------------------------------
        t1_trace = VerifierTrace()
        v1 = GroundingVerificationService.from_settings(settings)
        _instrument_verifier(v1, t1_trace)
        r1 = v1.verify_claims(
            [
                ClaimVerificationRequest(
                    claim_id="t1",
                    claim="Standard Alpha has identifier STD-A.",
                    excerpts=[doc_a],
                )
            ]
        )
        summary["scenarios"]["test_1_positive_entailment"] = {
            "service": "GroundingVerificationService.verify_claims",
            "verifier_calls": t1_trace.calls,
            "latencies_ms": t1_trace.latencies_ms,
            "errors": t1_trace.errors,
            "results": t1_trace.results,
            "passed": r1["t1"].verdict == "SUPPORTED" and _quote_exists_in_excerpts(r1["t1"].supporting_quote, [doc_a]),
        }

        # ------------------------------------------------------------------
        # TEST 2: Unsupported relationship
        # ------------------------------------------------------------------
        t2_trace = VerifierTrace()
        v2 = GroundingVerificationService.from_settings(settings)
        _instrument_verifier(v2, t2_trace)
        r2 = v2.verify_claims(
            [
                ClaimVerificationRequest(
                    claim_id="t2",
                    claim="Standard Alpha is equivalent to Standard Beta.",
                    excerpts=[doc_a, doc_b],
                )
            ]
        )
        summary["scenarios"]["test_2_unsupported_relationship"] = {
            "service": "GroundingVerificationService.verify_claims",
            "verifier_calls": t2_trace.calls,
            "latencies_ms": t2_trace.latencies_ms,
            "errors": t2_trace.errors,
            "results": t2_trace.results,
            "passed": r2["t2"].verdict in {"INSUFFICIENT", "CONTRADICTED"},
        }

        # ------------------------------------------------------------------
        # TEST 3: Explicit distinction
        # ------------------------------------------------------------------
        t3_trace = VerifierTrace()
        v3 = GroundingVerificationService.from_settings(settings)
        _instrument_verifier(v3, t3_trace)
        r3 = v3.verify_claims(
            [
                ClaimVerificationRequest(
                    claim_id="t3",
                    claim="Standard Alpha and Standard Beta are equivalent.",
                    excerpts=[doc_a, doc_b],
                )
            ]
        )
        summary["scenarios"]["test_3_explicit_distinction"] = {
            "service": "GroundingVerificationService.verify_claims",
            "verifier_calls": t3_trace.calls,
            "latencies_ms": t3_trace.latencies_ms,
            "errors": t3_trace.errors,
            "results": t3_trace.results,
            "passed": r3["t3"].verdict == "CONTRADICTED",
        }

        # ------------------------------------------------------------------
        # TEST 4: Direct contradiction (Document C vs Document C2)
        # ------------------------------------------------------------------
        t4_trace = VerifierTrace()
        v4 = GroundingVerificationService.from_settings(settings)
        _instrument_verifier(v4, t4_trace)
        comp_svc_4 = ComparisonAnalysisService(
            retrieval_service=retrieval_svc,
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            timeout_seconds=settings.gemini_generation_timeout_seconds,
            max_retries=settings.gemini_generation_max_retries,
            grounding_verifier=v4,
        )
        t4_start = time.perf_counter()
        out4 = comp_svc_4.analyze(
            user_id=user_id,
            topic="System X response time under identical conditions and the same defined test",
            source_ids=[UUID(summary["seeded_sources"]["doc_c"]), UUID(summary["seeded_sources"]["doc_c2"])],
            max_chunks_per_source=2,
            match_threshold=0.25,
        )
        summary["scenarios"]["test_4_direct_contradiction"] = {
            "service": "ComparisonAnalysisService.analyze",
            "total_ms": round((time.perf_counter() - t4_start) * 1000, 1),
            "verifier_calls": t4_trace.calls,
            "verifier_latencies_ms": t4_trace.latencies_ms,
            "errors": t4_trace.errors,
            "retrieved_chunks": out4.retrieved_chunks,
            "insufficient_evidence": out4.insufficient_evidence,
            "direct_contradictions_count": len(out4.contradictions),
            "direct_contradictions": [c.model_dump(mode="json") for c in out4.contradictions],
            "contextual_differences_count": len(out4.contextual_differences),
            "verifier_results": t4_trace.results,
            "passed": len(out4.contradictions) >= 1 and t4_trace.calls >= 1,
        }

        # ------------------------------------------------------------------
        # TEST 5: Contextual difference (Document C vs Document D)
        # ------------------------------------------------------------------
        t5_trace = VerifierTrace()
        v5 = GroundingVerificationService.from_settings(settings)
        _instrument_verifier(v5, t5_trace)
        comp_svc_5 = ComparisonAnalysisService(
            retrieval_service=retrieval_svc,
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            timeout_seconds=settings.gemini_generation_timeout_seconds,
            max_retries=settings.gemini_generation_max_retries,
            grounding_verifier=v5,
        )
        t5_start = time.perf_counter()
        out5 = comp_svc_5.analyze(
            user_id=user_id,
            topic="System X response time across different tests and workloads",
            source_ids=[UUID(summary["seeded_sources"]["doc_c"]), UUID(summary["seeded_sources"]["doc_d"])],
            max_chunks_per_source=2,
            match_threshold=0.25,
        )
        summary["scenarios"]["test_5_contextual_difference"] = {
            "service": "ComparisonAnalysisService.analyze",
            "total_ms": round((time.perf_counter() - t5_start) * 1000, 1),
            "verifier_calls": t5_trace.calls,
            "verifier_latencies_ms": t5_trace.latencies_ms,
            "errors": t5_trace.errors,
            "retrieved_chunks": out5.retrieved_chunks,
            "insufficient_evidence": out5.insufficient_evidence,
            "direct_contradictions_count": len(out5.contradictions),
            "contextual_differences_count": len(out5.contextual_differences),
            "contextual_differences": [c.model_dump(mode="json") for c in out5.contextual_differences],
            "verifier_results": t5_trace.results,
            "passed": len(out5.contradictions) == 0 and t5_trace.calls >= 1,
        }

        # ------------------------------------------------------------------
        # TEST 6A: End-to-end ReportGenerationService + ReportPersistenceService
        # ------------------------------------------------------------------
        t6a_trace = VerifierTrace()
        v6a = GroundingVerificationService.from_settings(settings)
        _instrument_verifier(v6a, t6a_trace)
        comp_svc_6a = ComparisonAnalysisService(
            retrieval_service=retrieval_svc,
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            timeout_seconds=settings.gemini_generation_timeout_seconds,
            max_retries=settings.gemini_generation_max_retries,
            grounding_verifier=v6a,
        )
        rpt_svc_6a = ReportGenerationService(
            analysis_service=comp_svc_6a,
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            timeout_seconds=settings.gemini_generation_timeout_seconds,
            max_retries=settings.gemini_generation_max_retries,
            grounding_verifier=v6a,
        )
        persist_svc_6a = ReportPersistenceService(
            report_repo=report_repo,
            generation_service=rpt_svc_6a,
            idempotency_repo=idemp_repo,
        )
        t6a_start = time.perf_counter()
        saved_6a = persist_svc_6a.generate_and_save(
            user_id=user_id,
            topic="Compare Standard Alpha and Standard Beta identifiers, publication years, scenarios, and equivalence",
            source_ids=[UUID(summary["seeded_sources"]["doc_a"]), UUID(summary["seeded_sources"]["doc_b"])],
            max_chunks_per_source=2,
            match_threshold=0.25,
            title="[SYNTHETIC 6.8] Alpha vs Beta Report",
        )
        if saved_6a.id is not None:
            created_report_ids.append(saved_6a.id)

        valid_source_ids = {UUID(summary["seeded_sources"]["doc_a"]), UUID(summary["seeded_sources"]["doc_b"])}
        refs_valid = all(ref.source_id in valid_source_ids for ref in saved_6a.source_references)
        summary["scenarios"]["test_6a_end_to_end_report_persistence"] = {
            "service": "ReportPersistenceService.generate_and_save",
            "total_ms": round((time.perf_counter() - t6a_start) * 1000, 1),
            "verifier_calls": t6a_trace.calls,
            "verifier_latencies_ms": t6a_trace.latencies_ms,
            "errors": t6a_trace.errors,
            "saved": saved_6a.saved,
            "report_id": str(saved_6a.id) if saved_6a.id else None,
            "insufficient_evidence": saved_6a.insufficient_evidence,
            "source_references_count": len(saved_6a.source_references),
            "references_valid": refs_valid,
            "executive_summary": saved_6a.report.executive_summary if saved_6a.report else None,
            "verifier_results_count": len(t6a_trace.results),
            "passed": bool(saved_6a.saved and saved_6a.id and refs_valid and t6a_trace.calls >= 1),
        }

        # ------------------------------------------------------------------
        # TEST 6B: Controlled mixed-claim report through LIVE Gemini verifier
        # ------------------------------------------------------------------
        # Uses live ComparisonAnalysisService + live GroundingVerificationService,
        # feeding a controlled draft report payload containing both supported facts
        # and an explicit unsupported equivalence claim to verify live filtering.
        t6b_trace = VerifierTrace()
        v6b = GroundingVerificationService.from_settings(settings)
        _instrument_verifier(v6b, t6b_trace)
        comp_svc_6b = ComparisonAnalysisService(
            retrieval_service=retrieval_svc,
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            timeout_seconds=settings.gemini_generation_timeout_seconds,
            max_retries=settings.gemini_generation_max_retries,
            grounding_verifier=v6b,
        )
        draft_client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **_kwargs: SimpleNamespace(
                    text=json.dumps(
                        {
                            "title": "Mixed Grounding Acceptance Report",
                            "topic_and_objective": "Verify supported facts survive while unsupported equivalence is rejected.",
                            "executive_summary": (
                                "Standard Alpha has identifier STD-A. "
                                "Standard Alpha is equivalent to Standard Beta."
                            ),
                            "introduction_and_background": "Standard Beta was published in 2024.",
                            "individual_source_findings": [
                                {
                                    "source_id": summary["seeded_sources"]["doc_a"],
                                    "summary": "Standard Alpha has identifier STD-A.",
                                    "key_findings": [
                                        {"statement": "Standard Alpha has identifier STD-A.", "chunk_indices": [0]},
                                        {"statement": "Standard Alpha is equivalent to Standard Beta.", "chunk_indices": [0]},
                                    ],
                                },
                                {
                                    "source_id": summary["seeded_sources"]["doc_b"],
                                    "summary": "Standard Beta was published in 2024.",
                                    "key_findings": [
                                        {"statement": "Standard Beta was published in 2024.", "chunk_indices": [1]},
                                    ],
                                },
                            ],
                            "overall_analysis": "Standard Alpha applies to fictional Scenario A.",
                            "conclusion": "Standard Beta applies to fictional Scenario B.",
                        }
                    )
                )
            )
        )
        rpt_svc_6b = ReportGenerationService(
            analysis_service=comp_svc_6b,
            client=draft_client,
            grounding_verifier=v6b,
        )
        t6b_start = time.perf_counter()
        out_6b = rpt_svc_6b.generate(
            user_id=user_id,
            topic="Standard Alpha and Standard Beta",
            source_ids=[UUID(summary["seeded_sources"]["doc_a"]), UUID(summary["seeded_sources"]["doc_b"])],
            max_chunks_per_source=2,
            match_threshold=0.25,
        )
        exec_6b = out_6b.report.executive_summary if out_6b.report else ""
        s1_findings_6b = (
            [f.statement for f in out_6b.report.individual_source_findings[0].key_findings]
            if out_6b.report
            else []
        )
        summary["scenarios"]["test_6b_mixed_report_live_verifier"] = {
            "service": "ReportGenerationService.generate (live verifier, controlled draft)",
            "total_ms": round((time.perf_counter() - t6b_start) * 1000, 1),
            "verifier_calls": t6b_trace.calls,
            "verifier_latencies_ms": t6b_trace.latencies_ms,
            "errors": t6b_trace.errors,
            "executive_summary": exec_6b,
            "source_a_retained_findings": s1_findings_6b,
            "verifier_results": t6b_trace.results,
            "passed": (
                "Standard Alpha has identifier STD-A." in exec_6b
                and "Standard Alpha is equivalent to Standard Beta." not in exec_6b
                and "Standard Alpha has identifier STD-A." in s1_findings_6b
                and "Standard Alpha is equivalent to Standard Beta." not in s1_findings_6b
            ),
        }

    finally:
        # Step 5: Cleanup only temporary records created during this run
        deleted_reports: list[str] = []
        failed_reports: list[str] = []
        for rid in created_report_ids:
            try:
                if report_repo.delete(report_id=rid, user_id=user_id):
                    deleted_reports.append(str(rid))
                else:
                    failed_reports.append(str(rid))
            except Exception as exc:
                failed_reports.append(f"{rid} ({type(exc).__name__})")

        deleted_sources: list[str] = []
        failed_sources: list[str] = []
        for sid in created_source_ids:
            try:
                if src_repo.delete(source_id=sid, user_id=user_id):
                    deleted_sources.append(str(sid))
                else:
                    failed_sources.append(str(sid))
            except Exception as exc:
                failed_sources.append(f"{sid} ({type(exc).__name__})")

        after_sources_total = len(src_repo.list_by_user(user_id=user_id, limit=200, offset=0))
        after_reports_total = len(report_repo.list_by_user(user_id=user_id, limit=200, offset=0))

        summary["cleanup"] = {
            "deleted_sources": deleted_sources,
            "failed_sources": failed_sources,
            "deleted_reports": deleted_reports,
            "failed_reports": failed_reports,
            "after_sources_total": after_sources_total,
            "after_reports_total": after_reports_total,
            "counts_restored": (
                after_sources_total == baseline_sources_total
                and after_reports_total == baseline_reports_total
            ),
        }

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
