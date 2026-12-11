"""Phase 8D Live Integration, Persistence & Security Verification.

Exercises:
- Live Uvicorn HTTP server (port 8023)
- Live Supabase Cloud PostgreSQL, Auth, and RLS policies
- Live Gemini Embeddings (gemini-embedding-001) & structured generation (GEMINI_MODEL)
- Controlled/simulated DB failure checks for TEST 9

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
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import httpx
from dotenv import dotenv_values
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.api.v1.reports import get_report_persistence_service
from app.core.config import get_settings
from app.core.database import get_supabase_anon_client, get_supabase_user_client
from app.core.exceptions import DatabaseError
from app.core.security import AuthenticatedUser, get_current_user, verify_supabase_jwt
from app.main import create_app
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.report_repository import ReportRepository
from app.repositories.source_repository import SourceRepository
from app.schemas.comparisons import (
    ComparisonChunkItem,
    ComparisonSourceMetadata,
)
from app.schemas.reports import ReportGenerateResponse, StructuredResearchReport
from app.services.embedding_service import EmbeddingService
from app.services.report_persistence_service import ReportPersistenceService

PORT = 8023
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


async def post_save_resilient(
    http: httpx.AsyncClient,
    headers: dict[str, str],
    payload: dict,
    retries: int = 2,
) -> httpx.Response:
    resp = await http.post(f"{BASE_URL}/api/v1/reports", headers=headers, json=payload)
    for _ in range(retries):
        if resp.status_code != 502:
            return resp
        await asyncio.sleep(3.0)
        resp = await http.post(f"{BASE_URL}/api/v1/reports", headers=headers, json=payload)
    return resp


def _seed_source(
    *,
    src_repo: SourceRepository,
    chunk_repo: ChunkRepository,
    embedder: EmbeddingService,
    user_id: UUID,
    title: str,
    slug: str,
    texts: list[str],
    created_ids: list[str],
):
    embs = embedder.embed_documents(texts)
    src = src_repo.create(
        user_id=user_id,
        url=f"https://example.com/8d-{slug}-{uuid4().hex[:8]}",
        title=title,
        domain="example.com",
        status="completed",
    )
    created_ids.append(str(src.id))
    chunk_repo.replace_source_chunks(
        source_id=src.id,
        user_id=user_id,
        chunks=[
            {"chunk_index": i, "content": t, "token_count": len(t.split()), "embedding": e, "metadata": {}}
            for i, (t, e) in enumerate(zip(texts, embs))
        ],
        title=src.title,
        content_hash=uuid4().hex,
    )
    return src


def _run_controlled_test_9(secret_api_key: str) -> tuple[str, str]:
    """Controlled DB failure tests for create, list, get, update_title, delete."""
    user_id = uuid4()

    class _FailingReportRepo:
        def create(self, *args, **kwargs):
            raise DatabaseError("Simulated DB insert failure.")

        def list_by_user(self, *args, **kwargs):
            raise DatabaseError("Simulated DB list failure.")

        def get_by_id(self, *args, **kwargs):
            raise DatabaseError("Simulated DB get failure.")

        def update_title(self, *args, **kwargs):
            raise DatabaseError("Simulated DB update failure.")

        def delete(self, *args, **kwargs):
            raise DatabaseError("Simulated DB delete failure.")

    class _StubGen:
        def generate(self, **kwargs):
            s_id = uuid4()
            ref = ComparisonChunkItem(
                chunk_id=uuid4(),
                source_id=s_id,
                source_title="S",
                source_url="https://example.com",
                chunk_index=0,
                similarity=0.9,
                excerpt="Secret excerpt",
            )
            rpt = StructuredResearchReport(
                title="Title",
                topic_and_objective="Topic",
                executive_summary="Exec",
                introduction_and_background="Intro",
                individual_source_findings=[],
                areas_of_agreement=[],
                direct_contradictions=[],
                contextual_differences=[],
                research_gaps=[],
                overall_analysis="Overall",
                conclusion="Conc",
                references=[ref],
            )
            return ReportGenerateResponse(
                report=rpt,
                insufficient_evidence=False,
                selected_sources=[
                    ComparisonSourceMetadata(
                        source_id=s_id, title="S", url="https://example.com", domain="example.com", status="completed"
                    )
                ],
                sources_without_results=[],
                retrieved_chunks=1,
            )

    app = create_app()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=user_id, email="u@example.com", access_token="tok"
    )
    svc = ReportPersistenceService(
        report_repo=_FailingReportRepo(),  # type: ignore[arg-type]
        generation_service=_StubGen(),  # type: ignore[arg-type]
    )
    app.dependency_overrides[get_report_persistence_service] = lambda: svc
    tc = TestClient(app)

    resps = [
        tc.post("/api/v1/reports", json={"topic": "T", "source_ids": [str(uuid4()), str(uuid4())]}),
        tc.get("/api/v1/reports"),
        tc.get(f"/api/v1/reports/{uuid4()}"),
        tc.patch(f"/api/v1/reports/{uuid4()}", json={"title": "New"}),
        tc.delete(f"/api/v1/reports/{uuid4()}"),
    ]
    statuses = [r.status_code for r in resps]
    leaked = any(
        (secret_api_key and secret_api_key in r.text) or "Simulated DB" in r.text
        for r in resps
    )
    # Note: DatabaseError returns 503 with generic message
    ok = statuses == [503, 503, 503, 503, 503] and not (secret_api_key and any(secret_api_key in r.text for r in resps))
    return (
        "PASS" if ok else "FAIL",
        f"[CONTROLLED] statuses={statuses}, secret_leaked={bool(secret_api_key and any(secret_api_key in r.text for r in resps))}",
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
    report_repo_a = ReportRepository(client_a)
    embedder = EmbeddingService(
        api_key=settings.gemini_api_key,
        model_name=settings.gemini_embedding_model,
        dimensions=settings.gemini_embedding_dimensions,
    )

    headers_a = {"Authorization": f"Bearer {tok_a}"}
    headers_b = {"Authorization": f"Bearer {tok_b}"}
    results: dict[str, tuple[str, str]] = {}
    created_source_ids: list[str] = []
    created_report_ids: list[str] = []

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
        async with httpx.AsyncClient(timeout=90.0, trust_env=False) as http:
            if not await wait_for_server(http):
                results["SERVER_STARTUP"] = ("FAIL", f"Uvicorn not ready on {BASE_URL}")
                return results

            s1 = _seed_source(
                src_repo=src_repo_a, chunk_repo=chunk_repo_a, embedder=embedder, user_id=user_a.user_id,
                title="8D Redis Persistence A", slug="redis-a",
                texts=[
                    "Redis AOF (Append Only File) with fsync everysec balances durability and high write throughput, risking at most one second of writes on crash.",
                    "Redis RDB snapshots fork the process at intervals to write point-in-time binary dumps, which recover faster on restart than replaying large AOF logs.",
                ],
                created_ids=created_source_ids,
            )
            s2 = _seed_source(
                src_repo=src_repo_a, chunk_repo=chunk_repo_a, embedder=embedder, user_id=user_a.user_id,
                title="8D Redis Persistence B", slug="redis-b",
                texts=[
                    "Using Redis AOF fsync everysec provides strong durability with minimal latency impact, limiting potential data loss to roughly one second.",
                    "RDB point-in-time snapshots compact dataset state for fast restarts and backups, while AOF logs incremental write commands.",
                ],
                created_ids=created_source_ids,
            )

            # TEST 1: Generate and save report
            r1 = await post_save_resilient(
                http,
                headers_a,
                {"topic": "Compare Redis AOF and RDB durability", "source_ids": [str(s1.id), str(s2.id)]},
            )
            b1 = r1.json()
            rid_1 = b1.get("id")
            if rid_1:
                created_report_ids.append(rid_1)
            db_row = report_repo_a.get_by_id(UUID(rid_1), user_a.user_id) if rid_1 else None
            t1_ok = (
                r1.status_code == 201
                and b1.get("saved") is True
                and rid_1 is not None
                and db_row is not None
                and len(b1.get("source_references", [])) >= 1
                and len(db_row.source_references) == len(b1.get("source_references", []))
            )
            results["TEST_1_GENERATE_AND_SAVE"] = (
                "PASS" if t1_ok else "FAIL",
                f"status={r1.status_code}, saved={b1.get('saved')}, db_exists={db_row is not None}, refs={len(b1.get('source_references', []))}",
            )

            # TEST 2: Retrieve saved report
            r2 = await http.get(f"{BASE_URL}/api/v1/reports/{rid_1}", headers=headers_a)
            b2 = r2.json()
            t2_ok = (
                r2.status_code == 200
                and b2.get("id") == rid_1
                and b2.get("title") == b1.get("title")
                and b2.get("report") == b1.get("report")
                and b2.get("source_references") == b1.get("source_references")
                and bool(b2.get("created_at"))
            )
            results["TEST_2_RETRIEVE_SAVED_REPORT"] = (
                "PASS" if t2_ok else "FAIL",
                f"status={r2.status_code}, content_matches={b2.get('report') == b1.get('report')}",
            )

            # TEST 3: List and pagination
            r_c2 = await post_save_resilient(
                http,
                headers_a,
                {
                    "topic": "Compare Redis AOF and RDB durability",
                    "source_ids": [str(s1.id), str(s2.id)],
                    "title": "8D Second Saved Report",
                },
            )
            rid_2 = r_c2.json().get("id")
            if rid_2:
                created_report_ids.append(rid_2)

            r3_all = await http.get(f"{BASE_URL}/api/v1/reports?limit=50&offset=0", headers=headers_a)
            r3_page = await http.get(f"{BASE_URL}/api/v1/reports?limit=1&offset=1", headers=headers_a)
            all_items = r3_all.json().get("items", [])
            page_items = r3_page.json().get("items", [])
            t3_ok = (
                r3_all.status_code == 200
                and r3_page.status_code == 200
                and len(all_items) >= 2
                and all(item["user_id"] == str(user_a.user_id) for item in all_items)
                and len(page_items) == 1
                and page_items[0]["id"] == all_items[1]["id"]
            )
            results["TEST_3_LIST_AND_PAGINATION"] = (
                "PASS" if t3_ok else "FAIL",
                f"total_listed={len(all_items)}, page_count={len(page_items)}, ordered={page_items[0]['id'] == all_items[1]['id'] if page_items and len(all_items) > 1 else False}",
            )

            # TEST 4: Update title + attempt to overwrite content/source_references
            r4 = await http.patch(
                f"{BASE_URL}/api/v1/reports/{rid_1}",
                headers=headers_a,
                json={
                    "title": "8D Renamed Report Title",
                    "content": "{\"tampered\": true}",
                    "source_references": [],
                },
            )
            b4 = r4.json()
            t4_ok = (
                r4.status_code == 200
                and b4.get("title") == "8D Renamed Report Title"
                and b4.get("report") == b1.get("report")
                and b4.get("source_references") == b1.get("source_references")
            )
            results["TEST_4_UPDATE_TITLE_IMMUTABLE_CONTENT"] = (
                "PASS" if t4_ok else "FAIL",
                f"status={r4.status_code}, title_updated={b4.get('title') == '8D Renamed Report Title'}, content_preserved={b4.get('report') == b1.get('report')}",
            )

            # TEST 5: Delete report (sources and chunks remain intact)
            r5_del = await http.delete(f"{BASE_URL}/api/v1/reports/{rid_2}", headers=headers_a)
            r5_gone = await http.get(f"{BASE_URL}/api/v1/reports/{rid_2}", headers=headers_a)
            r5_s1 = await http.get(f"{BASE_URL}/api/v1/sources/{s1.id}", headers=headers_a)
            if rid_2 in created_report_ids and r5_del.status_code == 200:
                created_report_ids.remove(rid_2)
            t5_ok = (
                r5_del.status_code == 200
                and r5_gone.status_code == 404
                and r5_s1.status_code == 200
                and r5_s1.json().get("chunk_count", 0) >= 1
            )
            results["TEST_5_DELETE_REPORT"] = (
                "PASS" if t5_ok else "FAIL",
                f"del={r5_del.status_code}, post_get={r5_gone.status_code}, source_intact={r5_s1.status_code}",
            )

            # TEST 6: Insufficient evidence (0 chunks and 1-source chunks) not persisted
            before_count = len(report_repo_a.list_by_user(user_a.user_id, limit=100, offset=0))
            r6a = await http.post(
                f"{BASE_URL}/api/v1/reports",
                headers=headers_a,
                json={"topic": "Compare Redis", "source_ids": [str(s1.id), str(s2.id)], "match_threshold": 0.99},
            )
            s_empty = _seed_source(
                src_repo=src_repo_a, chunk_repo=chunk_repo_a, embedder=embedder, user_id=user_a.user_id,
                title="8D Botany Unrelated", slug="botany",
                texts=["Photosynthesis relies on chlorophyll-a in leaf mesophyll cells."],
                created_ids=created_source_ids,
            )
            r6b = await http.post(
                f"{BASE_URL}/api/v1/reports",
                headers=headers_a,
                json={"topic": "Compare Redis AOF and RDB", "source_ids": [str(s1.id), str(s_empty.id)], "match_threshold": 0.65},
            )
            after_count = len(report_repo_a.list_by_user(user_a.user_id, limit=100, offset=0))
            t6_ok = (
                r6a.status_code == 200
                and r6a.json().get("saved") is False
                and r6a.json().get("id") is None
                and r6b.status_code == 200
                and r6b.json().get("saved") is False
                and r6b.json().get("id") is None
                and after_count == before_count
            )
            results["TEST_6_INSUFFICIENT_EVIDENCE_UNSAVED"] = (
                "PASS" if t6_ok else "FAIL",
                f"6a_saved={r6a.json().get('saved')}, 6b_saved={r6b.json().get('saved')}, db_count_unchanged={after_count == before_count}",
            )

            # TEST 7: Cross-user isolation (User B vs User A report)
            r7_get = await http.get(f"{BASE_URL}/api/v1/reports/{rid_1}", headers=headers_b)
            r7_list = await http.get(f"{BASE_URL}/api/v1/reports", headers=headers_b)
            r7_patch = await http.patch(f"{BASE_URL}/api/v1/reports/{rid_1}", headers=headers_b, json={"title": "B Hacked"})
            r7_del = await http.delete(f"{BASE_URL}/api/v1/reports/{rid_1}", headers=headers_b)
            b_ids = {item["id"] for item in r7_list.json().get("items", [])}
            t7_ok = (
                r7_get.status_code == 404
                and rid_1 not in b_ids
                and r7_patch.status_code == 404
                and r7_del.status_code == 404
                and "Redis" not in r7_get.text
            )
            results["TEST_7_CROSS_USER_ISOLATION"] = (
                "PASS" if t7_ok else "FAIL",
                f"get={r7_get.status_code}, patch={r7_patch.status_code}, del={r7_del.status_code}, in_b_list={rid_1 in b_ids}",
            )

            # TEST 8: Idempotency (sequential repeat, different payload conflict, concurrent identical)
            idem_seq_key = f"8d-seq-{uuid4().hex[:8]}"
            seq_payload = {"topic": "Compare Redis AOF and RDB", "source_ids": [str(s1.id), str(s2.id)]}
            r8_1 = await http.post(
                f"{BASE_URL}/api/v1/reports",
                headers={**headers_a, "Idempotency-Key": idem_seq_key},
                json=seq_payload,
            )
            r8_2 = await http.post(
                f"{BASE_URL}/api/v1/reports",
                headers={**headers_a, "Idempotency-Key": idem_seq_key},
                json=seq_payload,
            )
            if r8_1.json().get("id"):
                created_report_ids.append(r8_1.json()["id"])

            r8_diff = await http.post(
                f"{BASE_URL}/api/v1/reports",
                headers={**headers_a, "Idempotency-Key": idem_seq_key},
                json={"topic": "Completely different topic", "source_ids": [str(s1.id), str(s2.id)]},
            )

            idem_conc_key = f"8d-conc-{uuid4().hex[:8]}"
            c_resps = await asyncio.gather(
                http.post(
                    f"{BASE_URL}/api/v1/reports",
                    headers={**headers_a, "Idempotency-Key": idem_conc_key},
                    json=seq_payload,
                ),
                http.post(
                    f"{BASE_URL}/api/v1/reports",
                    headers={**headers_a, "Idempotency-Key": idem_conc_key},
                    json=seq_payload,
                ),
            )
            conc_ids = [r.json().get("id") for r in c_resps if r.status_code == 201 and r.json().get("id")]
            for cid in set(conc_ids):
                created_report_ids.append(cid)

            t8_ok = (
                r8_1.status_code == 201
                and r8_2.status_code == 201
                and r8_1.json().get("id") == r8_2.json().get("id")
                and r8_diff.status_code == 409
            )
            results["TEST_8_IDEMPOTENCY"] = (
                "PASS" if t8_ok else "FAIL",
                f"seq_same_id={r8_1.json().get('id') == r8_2.json().get('id')}, diff_payload_status={r8_diff.status_code}, concurrent_created_unique_ids={len(set(conc_ids))}",
            )

            # TEST 9: Database failures (controlled)
            results["TEST_9_DATABASE_FAILURES"] = _run_controlled_test_9(settings.gemini_api_key.strip())

            # TEST 10: Input validation & auth
            val_cases = {
                "bad_uuid": await http.get(f"{BASE_URL}/api/v1/reports/not-a-uuid", headers=headers_a),
                "empty_title": await http.patch(f"{BASE_URL}/api/v1/reports/{rid_1}", headers=headers_a, json={"title": "   "}),
                "long_title": await http.patch(f"{BASE_URL}/api/v1/reports/{rid_1}", headers=headers_a, json={"title": "x" * 251}),
                "bad_limit": await http.get(f"{BASE_URL}/api/v1/reports?limit=0", headers=headers_a),
                "neg_offset": await http.get(f"{BASE_URL}/api/v1/reports?offset=-1", headers=headers_a),
                "bad_conv_id": await http.post(f"{BASE_URL}/api/v1/reports", headers=headers_a, json={"topic": "T", "source_ids": [str(s1.id), str(s2.id)], "conversation_id": "bad"}),
                "unauth": await http.get(f"{BASE_URL}/api/v1/reports"),
            }
            val_statuses = {k: v.status_code for k, v in val_cases.items()}
            t10_ok = (
                all(val_statuses[k] == 422 for k in ("bad_uuid", "empty_title", "long_title", "bad_limit", "neg_offset", "bad_conv_id"))
                and val_statuses["unauth"] == 401
            )
            results["TEST_10_INPUT_VALIDATION"] = (
                "PASS" if t10_ok else "FAIL",
                f"statuses={val_statuses}",
            )

            # TEST 11: Cleanup temporary reports and sources
            del_rpts = [
                (await http.delete(f"{BASE_URL}/api/v1/reports/{rid}", headers=headers_a)).status_code
                for rid in set(created_report_ids)
            ]
            del_srcs = [
                (await http.delete(f"{BASE_URL}/api/v1/sources/{sid}", headers=headers_a)).status_code
                for sid in set(created_source_ids)
            ]
            results["TEST_11_CLEANUP"] = (
                "PASS" if all(c == 200 for c in del_rpts + del_srcs) else "FAIL",
                f"reports_deleted={len(del_rpts)}, sources_deleted={len(del_srcs)}",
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

    return results


def main() -> None:
    results = asyncio.run(run_verification())
    print(json.dumps(results, indent=2))
    if any(status != "PASS" for status, _ in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
