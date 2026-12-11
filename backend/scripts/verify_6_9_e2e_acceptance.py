"""Phase 6.9 — Full Research Pipeline End-to-End Acceptance.

Validates the complete backend workflow using real public research URLs,
live FastAPI routes (via TestClient), live Supabase Cloud (User A/B RLS),
real Gemini embeddings (`gemini-embedding-001`), real Gemini generation,
and real `GroundingVerificationService` claim-level verification.

Rules:
- Never modifies .env or exposes secrets, tokens, or passwords.
- Never modifies or deletes pre-existing user data or personal memories.
- Cleans up only temporary sources and reports created during this run.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from dotenv import dotenv_values
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.core.database import get_supabase_anon_client, get_supabase_user_client
from app.core.security import verify_supabase_jwt
from app.main import create_app
from app.repositories.memory_repository import MemoryRepository
from app.repositories.report_repository import ReportRepository
from app.repositories.source_repository import SourceRepository
from app.services.grounding_validator import (
    ClaimVerificationRequest,
    GroundingBatchPayload,
    GroundingVerificationService,
    VerifiedClaimResult,
)

PUBLIC_URLS = [
    "https://www.w3.org/WAI/standards-guidelines/wcag/",
    "https://www.w3.org/WAI/fundamentals/accessibility-intro/",
    "https://www.w3.org/WAI/standards-guidelines/aria/",
]


@dataclass
class GeminiCallMetrics:
    verifier_calls: int = 0
    verifier_latencies_ms: list[float] = field(default_factory=list)
    verifier_errors: list[str] = field(default_factory=list)
    verifier_verdicts: dict[str, int] = field(
        default_factory=lambda: {"SUPPORTED": 0, "CONTRADICTED": 0, "INSUFFICIENT": 0}
    )


def _install_verifier_instrumentation(metrics: GeminiCallMetrics) -> None:
    """Instrument GroundingVerificationService globally in-process without mocking."""
    orig_call = GroundingVerificationService._call_verifier
    orig_verify = GroundingVerificationService.verify_claims

    def _wrapped_call(
        self: GroundingVerificationService, requests: list[ClaimVerificationRequest]
    ) -> GroundingBatchPayload:
        t0 = time.perf_counter()
        try:
            res = orig_call(self, requests)
            metrics.verifier_calls += 1
            metrics.verifier_latencies_ms.append(round((time.perf_counter() - t0) * 1000, 1))
            return res
        except Exception as exc:
            metrics.verifier_calls += 1
            metrics.verifier_latencies_ms.append(round((time.perf_counter() - t0) * 1000, 1))
            metrics.verifier_errors.append(f"{type(exc).__name__}: {exc}")
            raise

    def _wrapped_verify(
        self: GroundingVerificationService, requests: list[ClaimVerificationRequest]
    ) -> dict[str, VerifiedClaimResult]:
        out = orig_verify(self, requests)
        for item in out.values():
            metrics.verifier_verdicts[item.verdict] = metrics.verifier_verdicts.get(item.verdict, 0) + 1
        return out

    GroundingVerificationService._call_verifier = _wrapped_call  # type: ignore[method-assign]
    GroundingVerificationService.verify_claims = _wrapped_verify  # type: ignore[method-assign]


def main() -> int:
    settings = get_settings()
    env = dotenv_values(BACKEND_DIR / ".env")
    email_a = env.get("TEST_USER_EMAIL", "")
    pass_a = env.get("TEST_USER_PASSWORD", "")
    email_b = env.get("TEST_USER_B_EMAIL", "")
    pass_b = env.get("TEST_USER_B_PASSWORD", "")

    if not email_a or not pass_a:
        print("BLOCKED: TEST_USER_EMAIL / TEST_USER_PASSWORD not configured.")
        return 2
    if not settings.gemini_api_key or not settings.is_supabase_configured:
        print("BLOCKED: GEMINI_API_KEY or Supabase configuration missing.")
        return 2

    anon = get_supabase_anon_client(settings)
    auth_a = anon.auth.sign_in_with_password({"email": email_a, "password": pass_a})
    token_a = auth_a.session.access_token
    user_a = verify_supabase_jwt(token_a, settings).user_id
    headers_a = {"Authorization": f"Bearer {token_a}"}

    headers_b: dict[str, str] | None = None
    user_b_auth_note = "not_configured"
    if email_b and pass_b:
        try:
            auth_b = anon.auth.sign_in_with_password({"email": email_b, "password": pass_b})
            headers_b = {"Authorization": f"Bearer {auth_b.session.access_token}"}
            user_b_auth_note = "authenticated"
        except Exception as exc:
            user_b_auth_note = f"auth_failed:{type(exc).__name__}"

    user_client_a = get_supabase_user_client(token_a, settings)
    src_repo_a = SourceRepository(user_client_a)
    rpt_repo_a = ReportRepository(user_client_a)
    mem_repo_a = MemoryRepository(user_client_a)

    baseline_sources = len(src_repo_a.list_by_user(user_id=user_a, limit=200, offset=0))
    baseline_reports = len(rpt_repo_a.list_by_user(user_id=user_a, limit=200, offset=0))
    baseline_memories = len(mem_repo_a.list_by_user(user_id=user_a, active_only=False, limit=200, offset=0))

    metrics = GeminiCallMetrics()
    _install_verifier_instrumentation(metrics)

    app = create_app()
    client = TestClient(app)

    created_source_ids: list[str] = []
    created_report_ids: list[str] = []

    report: dict[str, Any] = {
        "gemini_model": settings.gemini_model,
        "embedding_model": settings.gemini_embedding_model,
        "urls_tested": PUBLIC_URLS,
        "baseline_counts": {
            "sources": baseline_sources,
            "reports": baseline_reports,
            "memories": baseline_memories,
        },
        "test_1_ingestion": {},
        "test_2_retrieval": {},
        "test_3_rag": {},
        "test_4_comparison": {},
        "test_5_report": {},
        "test_6_memory_separation": {},
        "test_7_cleanup": {},
        "verifier_metrics": {},
    }

    try:
        # ------------------------------------------------------------------
        # TEST 1: Website Ingestion + Duplicate URL check
        # ------------------------------------------------------------------
        ingested: list[dict[str, Any]] = []
        for url in PUBLIC_URLS:
            t0 = time.perf_counter()
            resp = client.post("/api/v1/sources", headers=headers_a, json={"url": url})
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            if resp.status_code != 201:
                report["test_1_ingestion"]["error"] = {
                    "url": url,
                    "status_code": resp.status_code,
                    "detail": resp.text[:300],
                }
                print(json.dumps(report, indent=2))
                return 1

            data = resp.json()
            sid = data["source"]["id"]
            if sid not in created_source_ids:
                created_source_ids.append(sid)

            detail_resp = client.get(f"/api/v1/sources/{sid}", headers=headers_a)
            detail = detail_resp.json() if detail_resp.status_code == 200 else {}
            chunks = detail.get("chunks", [])
            ingested.append(
                {
                    "url": url,
                    "source_id": sid,
                    "title": data["source"].get("title"),
                    "status": data["source"].get("status"),
                    "chunks_created": data["chunks_created"],
                    "unchanged": data["unchanged"],
                    "chunk_ids": [c["id"] for c in chunks],
                    "sample_excerpt": chunks[0]["content"][:160] if chunks else "",
                    "elapsed_ms": elapsed_ms,
                }
            )

        # Duplicate URL check on PUBLIC_URLS[0] (POST /api/v1/sources returns 409 Conflict)
        dup_resp = client.post("/api/v1/sources", headers=headers_a, json={"url": PUBLIC_URLS[0]})
        report["test_1_ingestion"] = {
            "sources": ingested,
            "duplicate_url_check": {
                "status_code": dup_resp.status_code,
                "detail": dup_resp.json().get("detail") if dup_resp.status_code == 409 else dup_resp.text[:200],
            },
            "passed": (
                len(ingested) == 3
                and all(s["status"] == "completed" and s["chunks_created"] >= 1 for s in ingested)
                and dup_resp.status_code == 409
            ),
        }

        # ------------------------------------------------------------------
        # TEST 2: Retrieval
        # ------------------------------------------------------------------
        ret_queries = [
            (
                "overlapping_wcag",
                "What are the four principles of WCAG web accessibility?",
                0.30,
            ),
            (
                "aria_specific",
                "What is WAI-ARIA and how does it support assistive technologies?",
                0.30,
            ),
            (
                "unrelated_saturn",
                "What are the orbital parameters and geyser plumes of Saturn moon Enceladus?",
                0.55,
            ),
        ]
        ret_results: dict[str, Any] = {}
        for q_key, topic, thresh in ret_queries:
            r_resp = client.post(
                "/api/v1/comparisons/retrieve",
                headers=headers_a,
                json={
                    "topic": topic,
                    "source_ids": created_source_ids,
                    "max_chunks_per_source": 3,
                    "match_threshold": thresh,
                },
            )
            r_json = r_resp.json() if r_resp.status_code == 200 else {"error": r_resp.text[:300]}
            groups = r_json.get("chunk_groups", [])
            ret_results[q_key] = {
                "status_code": r_resp.status_code,
                "total_retrieved_chunks": r_json.get("total_chunks", 0),
                "sources_without_results_count": len(r_json.get("sources_without_results", [])),
                "per_source_counts": {
                    g["source_title"]: len(g["chunks"]) for g in groups
                },
                "top_similarity": max(
                    (c["similarity"] for g in groups for c in g["chunks"]),
                    default=None,
                ),
            }
        report["test_2_retrieval"] = {
            "queries": ret_results,
            "passed": (
                ret_results["overlapping_wcag"]["total_retrieved_chunks"] >= 1
                and ret_results["aria_specific"]["total_retrieved_chunks"] >= 1
                and ret_results["unrelated_saturn"]["total_retrieved_chunks"] == 0
            ),
        }

        # ------------------------------------------------------------------
        # TEST 3: RAG
        # ------------------------------------------------------------------
        rag_grounded = client.post(
            "/api/v1/chat/ask",
            headers=headers_a,
            json={
                "question": "What are the four principles of WCAG according to the ingested W3C sources?",
                "source_ids": created_source_ids,
                "include_memory": False,
            },
        )
        rag_g_json = rag_grounded.json() if rag_grounded.status_code == 200 else {"error": rag_grounded.text[:300]}

        rag_unrelated = client.post(
            "/api/v1/chat/ask",
            headers=headers_a,
            json={
                "question": "What is the exact melting point of tungsten in Kelvin?",
                "source_ids": created_source_ids,
                "include_memory": False,
            },
        )
        rag_u_json = rag_unrelated.json() if rag_unrelated.status_code == 200 else {"error": rag_unrelated.text[:300]}

        valid_sid_set = set(created_source_ids)
        g_citations = rag_g_json.get("citations", [])
        g_citations_valid = bool(g_citations) and all(
            c.get("source_id") in valid_sid_set and bool(c.get("excerpt")) for c in g_citations
        )

        report["test_3_rag"] = {
            "grounded_question": {
                "status_code": rag_grounded.status_code,
                "insufficient_context": rag_g_json.get("insufficient_context"),
                "answer_preview": (rag_g_json.get("answer") or "")[:350],
                "citations_count": len(g_citations),
                "citations_valid": g_citations_valid,
                "memories_used": rag_g_json.get("memories_used"),
                "memory_references": rag_g_json.get("memory_references"),
            },
            "unrelated_question": {
                "status_code": rag_unrelated.status_code,
                "insufficient_context": rag_u_json.get("insufficient_context"),
                "answer_preview": (rag_u_json.get("answer") or "")[:200],
                "citations_count": len(rag_u_json.get("citations", [])),
            },
            "passed": (
                rag_grounded.status_code == 200
                and rag_g_json.get("insufficient_context") is False
                and g_citations_valid
                and rag_unrelated.status_code == 200
                and rag_u_json.get("insufficient_context") is True
                and len(rag_u_json.get("citations", [])) == 0
            ),
        }

        # ------------------------------------------------------------------
        # TEST 4: Multi-source comparison
        # ------------------------------------------------------------------
        calls_before_comp = metrics.verifier_calls
        comp_resp = client.post(
            "/api/v1/comparisons/analyze",
            headers=headers_a,
            json={
                "topic": "Web accessibility for people with disabilities and W3C WCAG standards",
                "source_ids": created_source_ids,
                "max_chunks_per_source": 4,
                "match_threshold": 0.25,
            },
        )
        comp_json = comp_resp.json() if comp_resp.status_code == 200 else {"error": comp_resp.text[:300]}
        calls_during_comp = metrics.verifier_calls - calls_before_comp
        report["test_4_comparison"] = {
            "status_code": comp_resp.status_code,
            "insufficient_evidence": comp_json.get("insufficient_evidence"),
            "retrieved_chunks": comp_json.get("retrieved_chunks"),
            "agreements_count": len(comp_json.get("agreements", [])),
            "contradictions_count": len(comp_json.get("contradictions", [])),
            "contextual_differences_count": len(comp_json.get("contextual_differences", [])),
            "research_gaps_count": len(comp_json.get("research_gaps", [])),
            "research_gaps": [g.get("gap") for g in comp_json.get("research_gaps", [])],
            "verifier_calls": calls_during_comp,
            "sample_agreement": (
                comp_json["agreements"][0]["claim"] if comp_json.get("agreements") else None
            ),
            "passed": (
                comp_resp.status_code == 200
                and comp_json.get("insufficient_evidence") is False
                and calls_during_comp >= 1
            ),
        }

        # ------------------------------------------------------------------
        # TEST 5: Report generation, persistence, retrieval, ownership, idempotency
        # ------------------------------------------------------------------
        calls_before_rpt = metrics.verifier_calls
        idemp_key = f"phase69-e2e-{uuid4().hex[:10]}"
        rpt_payload = {
            "topic": "Web accessibility for people with disabilities and W3C WCAG standards",
            "source_ids": created_source_ids,
            "max_chunks_per_source": 4,
            "match_threshold": 0.25,
            "title": "[SYNTHETIC 6.9] W3C Accessibility E2E Report",
        }
        rpt_resp = client.post(
            "/api/v1/reports",
            headers={**headers_a, "Idempotency-Key": idemp_key},
            json=rpt_payload,
        )
        if rpt_resp.status_code == 502:
            time.sleep(5.0)
            idemp_key = f"phase69-e2e-{uuid4().hex[:10]}"
            rpt_resp = client.post(
                "/api/v1/reports",
                headers={**headers_a, "Idempotency-Key": idemp_key},
                json=rpt_payload,
            )
        rpt_json = rpt_resp.json() if rpt_resp.status_code in (200, 201) else {"error": rpt_resp.text[:300]}
        calls_during_rpt = metrics.verifier_calls - calls_before_rpt
        rid = rpt_json.get("id")
        if rid:
            created_report_ids.append(rid)

        # Idempotent retry
        rpt_retry_resp = client.post(
            "/api/v1/reports",
            headers={**headers_a, "Idempotency-Key": idemp_key},
            json=rpt_payload,
        )
        rpt_retry_json = (
            rpt_retry_resp.json() if rpt_retry_resp.status_code in (200, 201) else {}
        )

        # Retrieval as User A
        get_a_resp = client.get(f"/api/v1/reports/{rid}", headers=headers_a) if rid else None

        # Ownership check as User B
        get_b_status: int | None = None
        if rid and headers_b is not None:
            get_b_status = client.get(f"/api/v1/reports/{rid}", headers=headers_b).status_code

        report_obj = rpt_json.get("report") or {}
        refs = rpt_json.get("source_references") or []
        refs_valid = bool(refs) and all(r.get("source_id") in valid_sid_set for r in refs)

        report["test_5_report"] = {
            "create_status_code": rpt_resp.status_code,
            "saved": rpt_json.get("saved"),
            "report_id": rid,
            "insufficient_evidence": rpt_json.get("insufficient_evidence"),
            "report_sections_present": list(report_obj.keys()),
            "source_references_count": len(refs),
            "references_valid": refs_valid,
            "verifier_calls": calls_during_rpt,
            "idempotency_retry_status": rpt_retry_resp.status_code,
            "idempotency_same_id": rpt_retry_json.get("id") == rid,
            "get_as_user_a_status": get_a_resp.status_code if get_a_resp else None,
            "get_as_user_b_status": get_b_status,
            "user_b_auth_note": user_b_auth_note,
            "passed": (
                rpt_resp.status_code == 201
                and rpt_json.get("saved") is True
                and bool(rid)
                and refs_valid
                and calls_during_rpt >= 1
                and rpt_retry_json.get("id") == rid
                and (get_a_resp is not None and get_a_resp.status_code == 200)
                and (get_b_status is None or get_b_status == 404)
            ),
        }

        # ------------------------------------------------------------------
        # TEST 6: Personal memory separation
        # ------------------------------------------------------------------
        after_memories = len(mem_repo_a.list_by_user(user_id=user_a, active_only=False, limit=200, offset=0))
        report["test_6_memory_separation"] = {
            "rag_memories_used": rag_g_json.get("memories_used"),
            "rag_memory_references": rag_g_json.get("memory_references"),
            "memories_count_before": baseline_memories,
            "memories_count_after": after_memories,
            "memories_untouched": after_memories == baseline_memories,
            "passed": (
                rag_g_json.get("memories_used") == 0
                and rag_g_json.get("memory_references") == []
                and after_memories == baseline_memories
            ),
        }

    finally:
        # ------------------------------------------------------------------
        # TEST 7: Cleanup temporary reports and sources
        # ------------------------------------------------------------------
        deleted_reports: list[str] = []
        failed_reports: list[str] = []
        for rid in created_report_ids:
            d_resp = client.delete(f"/api/v1/reports/{rid}", headers=headers_a)
            if d_resp.status_code in (200, 204):
                deleted_reports.append(rid)
            else:
                failed_reports.append(f"{rid} ({d_resp.status_code})")

        deleted_sources: list[str] = []
        failed_sources: list[str] = []
        for sid in created_source_ids:
            d_resp = client.delete(f"/api/v1/sources/{sid}", headers=headers_a)
            if d_resp.status_code in (200, 204):
                deleted_sources.append(sid)
            else:
                failed_sources.append(f"{sid} ({d_resp.status_code})")

        after_sources = len(src_repo_a.list_by_user(user_id=user_a, limit=200, offset=0))
        after_reports = len(rpt_repo_a.list_by_user(user_id=user_a, limit=200, offset=0))
        after_memories_final = len(
            mem_repo_a.list_by_user(user_id=user_a, active_only=False, limit=200, offset=0)
        )
        report["test_7_cleanup"] = {
            "deleted_reports": deleted_reports,
            "failed_reports": failed_reports,
            "deleted_sources": deleted_sources,
            "failed_sources": failed_sources,
            "after_counts": {
                "sources": after_sources,
                "reports": after_reports,
                "memories": after_memories_final,
            },
            "baseline_restored": (
                after_sources == baseline_sources
                and after_reports == baseline_reports
                and after_memories_final == baseline_memories
            ),
        }
        report["verifier_metrics"] = {
            "total_calls": metrics.verifier_calls,
            "latencies_ms": metrics.verifier_latencies_ms,
            "errors": metrics.verifier_errors,
            "verdicts": metrics.verifier_verdicts,
        }

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
