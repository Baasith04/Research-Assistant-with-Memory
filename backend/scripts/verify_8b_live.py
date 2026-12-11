"""Phase 8B Live Integration & Security Verification.

Exercises:
- Live Uvicorn HTTP server (port 8021)
- Live Supabase Cloud Auth, PostgreSQL, pgvector, and RLS
- Live Gemini Embeddings (gemini-embedding-001) & structured generation (GEMINI_MODEL)
- Controlled/simulated checks for TEST 6 (bad Gemini indices) & TEST 9 (429/503/malformed JSON)

Never prints access tokens, API keys, passwords, or private content.
Never uses service_role credentials.
"""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
from dotenv import dotenv_values
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.api.v1.comparisons import get_comparison_analysis_service
from app.core.config import get_settings
from app.core.database import get_supabase_anon_client, get_supabase_user_client
from app.core.security import AuthenticatedUser, get_current_user, verify_supabase_jwt
from app.main import create_app
from app.models.database import ChunkSearchResult, SourceRecord
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.source_repository import SourceRepository
from app.services.comparison_analysis_service import ComparisonAnalysisService
from app.services.comparison_service import ComparisonRetrievalService
from app.services.embedding_service import EmbeddingService

PORT = 8021
BASE_URL = f"http://127.0.0.1:{PORT}"


async def wait_for_server(client: httpx.AsyncClient, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = await client.get(f"{BASE_URL}/health")
            if r.status_code == 200:
                return True
        except Exception:
            pass
        await asyncio.sleep(0.25)
    return False


async def post_analyze_resilient(
    http: httpx.AsyncClient, headers: dict[str, str], payload: dict, retries: int = 2
) -> httpx.Response:
    """Retry test-driver HTTP call only if upstream Gemini returns transient 502."""
    resp = await http.post(f"{BASE_URL}/api/v1/comparisons/analyze", headers=headers, json=payload)
    for _ in range(retries):
        if resp.status_code != 502:
            return resp
        await asyncio.sleep(3.0)
        resp = await http.post(f"{BASE_URL}/api/v1/comparisons/analyze", headers=headers, json=payload)
    return resp


def _seed_source_with_chunks(
    *,
    src_repo: SourceRepository,
    chunk_repo: ChunkRepository,
    embedder: EmbeddingService,
    user_id: UUID,
    title: str,
    slug: str,
    texts: list[str],
    created_ids: list[str],
) -> tuple[SourceRecord, list[UUID]]:
    embs = embedder.embed_documents(texts)
    src = src_repo.create(
        user_id=user_id,
        url=f"https://example.com/8b-{slug}-{uuid4().hex[:8]}",
        title=title,
        domain="example.com",
        status="completed",
    )
    created_ids.append(str(src.id))
    records = chunk_repo.replace_source_chunks(
        source_id=src.id,
        user_id=user_id,
        chunks=[
            {"chunk_index": i, "content": t, "token_count": len(t.split()), "embedding": e, "metadata": {}}
            for i, (t, e) in enumerate(zip(texts, embs))
        ],
        title=src.title,
        content_hash=uuid4().hex,
    )
    return src, [r.id for r in records]


def _run_controlled_test_6() -> tuple[str, str]:
    """Controlled check: fabricated, negative, out-of-range, duplicated, and single-source refs."""
    user_id = uuid4()
    now = time.time()
    from datetime import datetime, timezone

    dt = datetime.fromtimestamp(now, tz=timezone.utc)
    s1 = SourceRecord(
        id=uuid4(), user_id=user_id, url="https://a.example.com", title="A",
        domain="a.example.com", content_hash="h1", status="completed", created_at=dt, updated_at=dt,
    )
    s2 = SourceRecord(
        id=uuid4(), user_id=user_id, url="https://b.example.com", title="B",
        domain="b.example.com", content_hash="h2", status="completed", created_at=dt, updated_at=dt,
    )
    c1 = ChunkSearchResult(
        chunk_id=uuid4(), source_id=s1.id, user_id=user_id, chunk_index=0, content="Claim A.",
        token_count=2, metadata={}, source_url=s1.url, source_title=s1.title, source_domain=s1.domain, similarity=0.9,
    )
    c2 = ChunkSearchResult(
        chunk_id=uuid4(), source_id=s2.id, user_id=user_id, chunk_index=0, content="Claim B.",
        token_count=2, metadata={}, source_url=s2.url, source_title=s2.title, source_domain=s2.domain, similarity=0.9,
    )

    class _SR:
        def get_by_ids(self, source_ids, user_id):
            return [s1, s2]

    class _CR:
        def search_similar(self, *, user_id, query_embedding, match_threshold=0.5, match_count=10, source_ids=None):
            return [c1] if source_ids == [s1.id] else [c2]

    class _EM:
        def embed_query(self, text):
            return [0.01] * 1536

    malicious_payload = {
        "insufficient_evidence": False,
        "agreements": [
            {"claim": "Single source", "summary": "Only A", "supporting_chunk_indices": [0, -1, 999]},
            {"claim": "Valid dupes", "summary": "Both with dupes", "supporting_chunk_indices": [0, 0, 1, 999, -5]},
        ],
        "contradictions": [
            {
                "topic": "Same-source fake conflict",
                "classification": "direct_contradiction",
                "summary": "Only source A",
                "distinction_reason": "None",
                "side_a_position": "A1",
                "side_a_chunk_indices": [0],
                "side_b_position": "A2",
                "side_b_chunk_indices": [0],
            }
        ],
        "research_gaps": [
            {"gap": "Gap X", "reason": "Missing", "related_chunk_indices": [-1, 0, 0, 42]}
        ],
    }

    class _GC:
        class models:
            @staticmethod
            def generate_content(**kwargs):
                return SimpleNamespace(text=json.dumps(malicious_payload))

    svc = ComparisonAnalysisService(
        retrieval_service=ComparisonRetrievalService(
            source_repo=_SR(), chunk_repo=_CR(), embedder=_EM(), default_match_threshold=0.45  # type: ignore[arg-type]
        ),
        client=_GC(),
    )
    res = svc.analyze(user_id=user_id, topic="Test", source_ids=[s1.id, s2.id])
    valid_chunk_ids = {c1.chunk_id, c2.chunk_id}
    valid_source_ids = {s1.id, s2.id}
    refs_ok = (
        len(res.agreements) == 1
        and len(res.agreements[0].supporting_references) == 2
        and res.contradictions == []
        and len(res.research_gaps) == 1
        and len(res.research_gaps[0].related_references) == 1
        and all(
            r.chunk_id in valid_chunk_ids and r.source_id in valid_source_ids
            for r in res.agreements[0].supporting_references + res.research_gaps[0].related_references
        )
    )
    return (
        "PASS" if refs_ok else "FAIL",
        f"[CONTROLLED] agreements={len(res.agreements)}, contradictions={len(res.contradictions)}, gap_refs={len(res.research_gaps[0].related_references)}",
    )


def _run_controlled_test_9(secret_api_key: str) -> tuple[str, str]:
    """Controlled check: malformed JSON, 429, and 503 handling without leaking secrets/prompts."""
    user_id = uuid4()
    from datetime import datetime, timezone

    dt = datetime.now(timezone.utc)
    s1 = SourceRecord(
        id=uuid4(), user_id=user_id, url="https://a.example.com", title="A",
        domain="a.example.com", content_hash="h1", status="completed", created_at=dt, updated_at=dt,
    )
    s2 = SourceRecord(
        id=uuid4(), user_id=user_id, url="https://b.example.com", title="B",
        domain="b.example.com", content_hash="h2", status="completed", created_at=dt, updated_at=dt,
    )
    c1 = ChunkSearchResult(
        chunk_id=uuid4(), source_id=s1.id, user_id=user_id, chunk_index=0, content="Private chunk alpha",
        token_count=3, metadata={}, source_url=s1.url, source_title=s1.title, source_domain=s1.domain, similarity=0.9,
    )
    c2 = ChunkSearchResult(
        chunk_id=uuid4(), source_id=s2.id, user_id=user_id, chunk_index=0, content="Private chunk beta",
        token_count=3, metadata={}, source_url=s2.url, source_title=s2.title, source_domain=s2.domain, similarity=0.9,
    )

    class _SR:
        def get_by_ids(self, source_ids, user_id):
            return [s1, s2]

    class _CR:
        def search_similar(self, *, user_id, query_embedding, match_threshold=0.5, match_count=10, source_ids=None):
            return [c1] if source_ids == [s1.id] else [c2]

    class _EM:
        def embed_query(self, text):
            return [0.01] * 1536

    failures = [
        "{bad json",
        genai_errors.APIError(code=429, response_json={"error": {"message": "quota exceeded"}}),
        genai_errors.APIError(code=503, response_json={"error": {"message": "unavailable"}}),
    ]
    statuses: list[int] = []
    leaked = False
    for err in failures:
        class _GC:
            class models:
                @staticmethod
                def generate_content(**kwargs):
                    if isinstance(err, Exception):
                        raise err
                    return SimpleNamespace(text=err)

        app = create_app()
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            user_id=user_id, email="u@example.com", access_token="tok"
        )
        svc = ComparisonAnalysisService(
            retrieval_service=ComparisonRetrievalService(
                source_repo=_SR(), chunk_repo=_CR(), embedder=_EM(), default_match_threshold=0.45  # type: ignore[arg-type]
            ),
            max_retries=0,
            retry_base_delay=0.0,
            client=_GC(),
        )
        app.dependency_overrides[get_comparison_analysis_service] = lambda s=svc: s
        tc = TestClient(app)
        resp = tc.post(
            "/api/v1/comparisons/analyze",
            json={"topic": "Test", "source_ids": [str(s1.id), str(s2.id)]},
        )
        statuses.append(resp.status_code)
        body_text = resp.text
        if (
            (secret_api_key and secret_api_key in body_text)
            or "<retrieved_sources>" in body_text
            or "Private chunk" in body_text
        ):
            leaked = True

    ok = statuses == [502, 502, 502] and not leaked
    return (
        "PASS" if ok else "FAIL",
        f"[CONTROLLED] statuses={statuses}, leaked_secret_or_prompt={leaked}",
    )


async def run_verification() -> dict[str, tuple[str, str]]:
    get_settings.cache_clear()
    settings = get_settings()
    raw_env = dotenv_values(BACKEND_DIR / ".env")

    anon = get_supabase_anon_client(settings)
    tok_a = anon.auth.sign_in_with_password(
        {
            "email": raw_env["TEST_USER_EMAIL"].strip(),
            "password": raw_env["TEST_USER_PASSWORD"].strip(),
        }
    ).session.access_token
    tok_b = anon.auth.sign_in_with_password(
        {
            "email": raw_env["TEST_USER_B_EMAIL"].strip(),
            "password": raw_env["TEST_USER_B_PASSWORD"].strip(),
        }
    ).session.access_token

    user_a = verify_supabase_jwt(tok_a, settings)
    verify_supabase_jwt(tok_b, settings)
    client_a = get_supabase_user_client(tok_a, settings)
    src_repo_a = SourceRepository(client_a)
    chunk_repo_a = ChunkRepository(client_a)
    embedder = EmbeddingService(
        api_key=settings.gemini_api_key,
        model_name=settings.gemini_embedding_model,
        dimensions=settings.gemini_embedding_dimensions,
    )

    headers_a = {"Authorization": f"Bearer {tok_a}"}
    headers_b = {"Authorization": f"Bearer {tok_b}"}
    results: dict[str, tuple[str, str]] = {}
    created_source_ids: list[str] = []

    log_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
        ],
        cwd=str(BACKEND_DIR),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=os.environ.copy(),
    )

    try:
        async with httpx.AsyncClient(timeout=60.0, trust_env=False) as http:
            if not await wait_for_server(http):
                results["SERVER_STARTUP"] = ("FAIL", f"Uvicorn not ready on {BASE_URL}")
                return results

            # TEST 1 & TEST 4 sources: Agreement + Partial coverage for Gaps
            s_agree_1, c_agree_1 = _seed_source_with_chunks(
                src_repo=src_repo_a, chunk_repo=chunk_repo_a, embedder=embedder, user_id=user_a.user_id,
                title="8B PostgreSQL Indexing Whitepaper", slug="pg-1",
                texts=[
                    "B-tree indexes in PostgreSQL speed up equality and range queries on high-cardinality columns.",
                    "Connection pooling with PgBouncer reduces memory overhead under high concurrent client counts.",
                ],
                created_ids=created_source_ids,
            )
            s_agree_2, c_agree_2 = _seed_source_with_chunks(
                src_repo=src_repo_a, chunk_repo=chunk_repo_a, embedder=embedder, user_id=user_a.user_id,
                title="8B Production Postgres Operations Guide", slug="pg-2",
                texts=[
                    "Creating B-tree indexes on frequently filtered columns significantly accelerates PostgreSQL range and equality lookups.",
                    "Using PgBouncer connection pooling prevents connection exhaustion and lowers per-connection RAM overhead.",
                ],
                created_ids=created_source_ids,
            )
            valid_pg_chunks = {str(cid) for cid in c_agree_1 + c_agree_2}
            valid_pg_sources = {str(s_agree_1.id), str(s_agree_2.id)}

            r1 = await post_analyze_resilient(
                http,
                headers_a,
                {
                    "topic": "Compare PostgreSQL B-tree indexing and PgBouncer connection pooling benefits",
                    "source_ids": [str(s_agree_1.id), str(s_agree_2.id)],
                },
            )
            b1 = r1.json()
            agreements = b1.get("agreements", [])
            t1_refs_valid = all(
                ref["chunk_id"] in valid_pg_chunks and ref["source_id"] in valid_pg_sources
                for ag in agreements
                for ref in ag.get("supporting_references", [])
            )
            t1_distinct = all(
                len({ref["source_id"] for ref in ag.get("supporting_references", [])}) >= 2
                for ag in agreements
            )
            results["TEST_1_MULTI_SOURCE_AGREEMENT"] = (
                "PASS" if (r1.status_code == 200 and len(agreements) >= 1 and t1_refs_valid and t1_distinct) else "FAIL",
                f"status={r1.status_code}, agreements={len(agreements)}, refs_valid={t1_refs_valid}, distinct_sources={t1_distinct}",
            )

            # TEST 2: Genuine contradiction under comparable conditions
            s_contra_1, c_contra_1 = _seed_source_with_chunks(
                src_repo=src_repo_a, chunk_repo=chunk_repo_a, embedder=embedder, user_id=user_a.user_id,
                title="8B Benchmark Report Alpha", slug="contra-1",
                texts=[
                    "In Benchmark Suite v2 at 1000 req/s in 2025, Framework Alpha achieved 12ms p99 latency and supports zero-downtime hot reloads."
                ],
                created_ids=created_source_ids,
            )
            s_contra_2, c_contra_2 = _seed_source_with_chunks(
                src_repo=src_repo_a, chunk_repo=chunk_repo_a, embedder=embedder, user_id=user_a.user_id,
                title="8B Independent Audit Beta", slug="contra-2",
                texts=[
                    "In Benchmark Suite v2 at 1000 req/s in 2025, Framework Alpha had 145ms p99 latency and cannot perform hot reloads without full process restarts."
                ],
                created_ids=created_source_ids,
            )
            valid_c_chunks = {str(cid) for cid in c_contra_1 + c_contra_2}
            r2 = await http.post(
                f"{BASE_URL}/api/v1/comparisons/analyze",
                headers=headers_a,
                json={
                    "topic": "Compare Framework Alpha p99 latency and hot reload support in Benchmark Suite v2 (2025)",
                    "source_ids": [str(s_contra_1.id), str(s_contra_2.id)],
                },
            )
            b2 = r2.json()
            contras = b2.get("contradictions", [])
            t2_ok = (
                r2.status_code == 200
                and len(contras) >= 1
                and all(
                    c.get("classification") == "direct_contradiction"
                    and len(c.get("side_a_references", [])) >= 1
                    and len(c.get("side_b_references", [])) >= 1
                    and len(
                        {r["source_id"] for r in c["side_a_references"]}
                        | {r["source_id"] for r in c["side_b_references"]}
                    ) >= 2
                    and all(
                        r["chunk_id"] in valid_c_chunks
                        for r in c["side_a_references"] + c["side_b_references"]
                    )
                    for c in contras
                )
            )
            results["TEST_2_GENUINE_CONTRADICTION"] = (
                "PASS" if t2_ok else "FAIL",
                f"status={r2.status_code}, direct_contradictions={len(contras)}, contextual_diffs={len(b2.get('contextual_differences', []))}",
            )

            # TEST 3: Contextual differences (different timeframe, sample, scope)
            s_ctx_1, c_ctx_1 = _seed_source_with_chunks(
                src_repo=src_repo_a, chunk_repo=chunk_repo_a, embedder=embedder, user_id=user_a.user_id,
                title="8B Rural Clinic Survey 2020", slug="ctx-1",
                texts=[
                    "In a 2020 survey of 50 rural primary-care clinics, 35% of clinics used telehealth appointments weekly due to limited broadband."
                ],
                created_ids=created_source_ids,
            )
            s_ctx_2, c_ctx_2 = _seed_source_with_chunks(
                src_repo=src_repo_a, chunk_repo=chunk_repo_a, embedder=embedder, user_id=user_a.user_id,
                title="8B Urban Hospital Study 2025", slug="ctx-2",
                texts=[
                    "In a 2025 study of 200 urban teaching hospitals, 82% of outpatient departments conducted telehealth consultations daily."
                ],
                created_ids=created_source_ids,
            )
            r3 = await post_analyze_resilient(
                http,
                headers_a,
                {
                    "topic": "Compare telehealth adoption rates across the sources",
                    "source_ids": [str(s_ctx_1.id), str(s_ctx_2.id)],
                },
            )
            b3 = r3.json()
            ctx_diffs = b3.get("contextual_differences", [])
            t3_ok = (
                r3.status_code == 200
                and len(ctx_diffs) >= 1
                and len(b3.get("contradictions", [])) == 0
                and all(d.get("classification") == "contextual_difference" and bool(d.get("distinction_reason")) for d in ctx_diffs)
            )
            results["TEST_3_CONTEXTUAL_DIFFERENCES"] = (
                "PASS" if t3_ok else "FAIL",
                f"status={r3.status_code}, contextual_differences={len(ctx_diffs)}, direct_contradictions={len(b3.get('contradictions', []))}",
            )

            # TEST 4: Research gaps on partially covered topic
            r4 = await http.post(
                f"{BASE_URL}/api/v1/comparisons/analyze",
                headers=headers_a,
                json={
                    "topic": "Compare PostgreSQL indexing, PgBouncer pooling, multi-region disaster recovery failover SLA, and licensing costs",
                    "source_ids": [str(s_agree_1.id), str(s_agree_2.id)],
                },
            )
            b4 = r4.json()
            gaps = b4.get("research_gaps", [])
            t4_refs_valid = all(
                ref["chunk_id"] in valid_pg_chunks and ref["source_id"] in valid_pg_sources
                for g in gaps
                for ref in g.get("related_references", [])
            )
            results["TEST_4_RESEARCH_GAPS"] = (
                "PASS" if (r4.status_code == 200 and len(gaps) >= 1 and t4_refs_valid) else "FAIL",
                f"status={r4.status_code}, research_gaps={len(gaps)}, related_refs_valid={t4_refs_valid}",
            )

            # TEST 5: Insufficient evidence (5A: zero chunks; 5B: only 1 source has chunks)
            r5a = await http.post(
                f"{BASE_URL}/api/v1/comparisons/analyze",
                headers=headers_a,
                json={
                    "topic": "Compare PostgreSQL B-tree indexing",
                    "source_ids": [str(s_agree_1.id), str(s_agree_2.id)],
                    "match_threshold": 0.99,
                },
            )
            b5a = r5a.json()

            s_empty, _ = _seed_source_with_chunks(
                src_repo=src_repo_a, chunk_repo=chunk_repo_a, embedder=embedder, user_id=user_a.user_id,
                title="8B Botany Notes", slug="empty-1",
                texts=["Photosynthesis in monocot leaves relies on chlorophyll-a absorption peaks."],
                created_ids=created_source_ids,
            )
            r5b = await http.post(
                f"{BASE_URL}/api/v1/comparisons/analyze",
                headers=headers_a,
                json={
                    "topic": "Compare PostgreSQL B-tree indexing",
                    "source_ids": [str(s_agree_1.id), str(s_empty.id)],
                    "match_threshold": 0.65,
                },
            )
            b5b = r5b.json()
            t5_ok = (
                r5a.status_code == 200
                and b5a.get("insufficient_evidence") is True
                and b5a.get("retrieved_chunks") == 0
                and r5b.status_code == 200
                and b5b.get("insufficient_evidence") is True
                and str(s_empty.id) in b5b.get("sources_without_results", [])
            )
            results["TEST_5_INSUFFICIENT_EVIDENCE"] = (
                "PASS" if t5_ok else "FAIL",
                f"5a_insuff={b5a.get('insufficient_evidence')}(chunks={b5a.get('retrieved_chunks')}), 5b_insuff={b5b.get('insufficient_evidence')}(missing={len(b5b.get('sources_without_results', []))})",
            )

            # TEST 6: Reference integrity (controlled)
            results["TEST_6_REFERENCE_INTEGRITY"] = _run_controlled_test_6()

            # TEST 7: Cross-user isolation (User B vs User A sources)
            r7 = await http.post(
                f"{BASE_URL}/api/v1/comparisons/analyze",
                headers=headers_b,
                json={
                    "topic": "Compare PostgreSQL",
                    "source_ids": [str(s_agree_1.id), str(s_agree_2.id)],
                },
            )
            t7_ok = (
                r7.status_code == 404
                and str(s_agree_1.id) not in r7.text
                and str(s_agree_2.id) not in r7.text
                and "PgBouncer" not in r7.text
            )
            results["TEST_7_CROSS_USER_ISOLATION"] = (
                "PASS" if t7_ok else "FAIL",
                f"status={r7.status_code}, leaked={str(s_agree_1.id) in r7.text}",
            )

            # TEST 8: Input validation
            val_cases = {
                "lt_two": await http.post(
                    f"{BASE_URL}/api/v1/comparisons/analyze",
                    headers=headers_a,
                    json={"topic": "Compare", "source_ids": [str(s_agree_1.id)]},
                ),
                "duplicate": await http.post(
                    f"{BASE_URL}/api/v1/comparisons/analyze",
                    headers=headers_a,
                    json={"topic": "Compare", "source_ids": [str(s_agree_1.id), str(s_agree_1.id)]},
                ),
                "gt_ten": await http.post(
                    f"{BASE_URL}/api/v1/comparisons/analyze",
                    headers=headers_a,
                    json={"topic": "Compare", "source_ids": [str(uuid4()) for _ in range(11)]},
                ),
                "bad_uuid": await http.post(
                    f"{BASE_URL}/api/v1/comparisons/analyze",
                    headers=headers_a,
                    json={"topic": "Compare", "source_ids": ["bad-uuid", str(s_agree_1.id)]},
                ),
                "bad_limit": await http.post(
                    f"{BASE_URL}/api/v1/comparisons/analyze",
                    headers=headers_a,
                    json={"topic": "Compare", "source_ids": [str(s_agree_1.id), str(s_agree_2.id)], "max_chunks_per_source": 0},
                ),
                "bad_threshold": await http.post(
                    f"{BASE_URL}/api/v1/comparisons/analyze",
                    headers=headers_a,
                    json={"topic": "Compare", "source_ids": [str(s_agree_1.id), str(s_agree_2.id)], "match_threshold": -0.2},
                ),
            }
            val_statuses = {k: v.status_code for k, v in val_cases.items()}
            results["TEST_8_INPUT_VALIDATION"] = (
                "PASS" if all(c == 422 for c in val_statuses.values()) else "FAIL",
                f"statuses={val_statuses}",
            )

            # TEST 9: Gemini failure handling (controlled)
            results["TEST_9_GEMINI_FAILURES"] = _run_controlled_test_9(settings.gemini_api_key.strip())

            # TEST 10: Cleanup
            del_codes = []
            gone_codes = []
            for sid in created_source_ids:
                dr = await http.delete(f"{BASE_URL}/api/v1/sources/{sid}", headers=headers_a)
                del_codes.append(dr.status_code)
                gr = await http.get(f"{BASE_URL}/api/v1/sources/{sid}", headers=headers_a)
                gone_codes.append(gr.status_code)
            results["TEST_10_CLEANUP"] = (
                "PASS" if all(c == 200 for c in del_codes) and all(c == 404 for c in gone_codes) else "FAIL",
                f"deleted={len(del_codes)}, delete_ok={all(c == 200 for c in del_codes)}, post_get_404={all(c == 404 for c in gone_codes)}",
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.seek(0)
        logs = log_file.read()
        log_file.close()

        secrets = [
            tok_a,
            tok_b,
            settings.gemini_api_key.strip(),
            settings.supabase_anon_key.strip(),
            raw_env.get("TEST_USER_PASSWORD", "").strip(),
            raw_env.get("TEST_USER_B_PASSWORD", "").strip(),
        ]
        leaked_logs = any(s and s in logs for s in secrets)
        results["LOG_SECRET_HYGIENE"] = (
            "PASS" if not leaked_logs else "FAIL",
            f"log_lines={len(logs.splitlines())}, leaked={leaked_logs}",
        )
        warn_lines = [
            ln for ln in logs.splitlines() if "comparison_analysis_service" in ln
        ]
        if warn_lines:
            results["SERVER_ANALYSIS_WARNINGS"] = ("INFO", " | ".join(warn_lines[-10:]))

    return results


def main() -> None:
    results = asyncio.run(run_verification())
    print(json.dumps(results, indent=2))
    if any(status != "PASS" for status, _ in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
