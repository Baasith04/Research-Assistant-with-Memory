"""Phase 8A Live Integration Verification against Uvicorn, Supabase Cloud, and Gemini API.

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
from uuid import uuid4

import httpx
from dotenv import dotenv_values

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.core.database import get_supabase_anon_client, get_supabase_user_client
from app.core.security import verify_supabase_jwt
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.source_repository import SourceRepository
from app.services.embedding_service import EmbeddingService

PORT = 8020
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

            # Seed 2 completed sources (3 chunks each), 1 unselected completed source, 1 pending source
            s1_texts = [
                "Redis write-through caching keeps database and cache synchronized on writes.",
                "Redis TTL eviction prevents stale entries from accumulating indefinitely.",
                "Redis cluster sharding distributes cache keys across multiple nodes.",
            ]
            s2_texts = [
                "CDN edge caching reduces origin latency by serving static assets near users.",
                "Cache-Control stale-while-revalidate serves cached responses during background refresh.",
                "Surrogate-Key purging invalidates grouped CDN cache entries atomically.",
            ]
            s3_texts = [
                "PostgreSQL vacuuming reclaims dead tuples from MVCC updates.",
            ]

            all_embs = embedder.embed_documents(s1_texts + s2_texts + s3_texts)
            s1_embs, s2_embs, s3_embs = all_embs[:3], all_embs[3:6], all_embs[6:]

            src_1 = src_repo_a.create(
                user_id=user_a.user_id,
                url=f"https://example.com/8a-redis-{uuid4().hex[:8]}",
                title="8A Redis Caching Guide",
                domain="example.com",
                status="completed",
            )
            created_source_ids.append(str(src_1.id))
            chunk_repo_a.replace_source_chunks(
                source_id=src_1.id,
                user_id=user_a.user_id,
                chunks=[
                    {"chunk_index": i, "content": t, "token_count": 15, "embedding": e, "metadata": {}}
                    for i, (t, e) in enumerate(zip(s1_texts, s1_embs))
                ],
                title=src_1.title,
                content_hash=uuid4().hex,
            )

            src_2 = src_repo_a.create(
                user_id=user_a.user_id,
                url=f"https://example.com/8a-cdn-{uuid4().hex[:8]}",
                title="8A CDN Caching Guide",
                domain="example.com",
                status="completed",
            )
            created_source_ids.append(str(src_2.id))
            chunk_repo_a.replace_source_chunks(
                source_id=src_2.id,
                user_id=user_a.user_id,
                chunks=[
                    {"chunk_index": i, "content": t, "token_count": 15, "embedding": e, "metadata": {}}
                    for i, (t, e) in enumerate(zip(s2_texts, s2_embs))
                ],
                title=src_2.title,
                content_hash=uuid4().hex,
            )

            src_unselected = src_repo_a.create(
                user_id=user_a.user_id,
                url=f"https://example.com/8a-pg-{uuid4().hex[:8]}",
                title="8A Postgres Maintenance",
                domain="example.com",
                status="completed",
            )
            created_source_ids.append(str(src_unselected.id))
            chunk_repo_a.replace_source_chunks(
                source_id=src_unselected.id,
                user_id=user_a.user_id,
                chunks=[
                    {"chunk_index": 0, "content": s3_texts[0], "token_count": 12, "embedding": s3_embs[0], "metadata": {}}
                ],
                title=src_unselected.title,
                content_hash=uuid4().hex,
            )

            src_pending = src_repo_a.create(
                user_id=user_a.user_id,
                url=f"https://example.com/8a-pending-{uuid4().hex[:8]}",
                title="8A Pending Source",
                domain="example.com",
                status="pending",
            )
            created_source_ids.append(str(src_pending.id))

            # TEST 1: Multiple owned sources
            r1 = await http.post(
                f"{BASE_URL}/api/v1/comparisons/retrieve",
                headers=headers_a,
                json={
                    "topic": "Compare caching strategies and cache invalidation",
                    "source_ids": [str(src_1.id), str(src_2.id)],
                },
            )
            b1 = r1.json()
            selected_ids = {s["source_id"] for s in b1.get("selected_sources", [])}
            returned_chunk_sources = {
                c["source_id"]
                for g in b1.get("chunk_groups", [])
                for c in g.get("chunks", [])
            }
            t1_ok = (
                r1.status_code == 200
                and selected_ids == {str(src_1.id), str(src_2.id)}
                and returned_chunk_sources.issubset({str(src_1.id), str(src_2.id)})
                and str(src_unselected.id) not in returned_chunk_sources
                and b1.get("total_chunks", 0) >= 2
            )
            results["TEST_1_MULTIPLE_OWNED_SOURCES"] = (
                "PASS" if t1_ok else "FAIL",
                f"status={r1.status_code}, selected={len(selected_ids)}, total_chunks={b1.get('total_chunks')}",
            )

            # TEST 2: Per-source retrieval limits (max_chunks_per_source=2)
            r2 = await http.post(
                f"{BASE_URL}/api/v1/comparisons/retrieve",
                headers=headers_a,
                json={
                    "topic": "Compare caching strategies and cache invalidation",
                    "source_ids": [str(src_1.id), str(src_2.id)],
                    "max_chunks_per_source": 2,
                },
            )
            b2 = r2.json()
            groups = b2.get("chunk_groups", [])
            t2_ok = (
                r2.status_code == 200
                and len(groups) == 2
                and all(
                    g.get("chunk_count", 99) <= 2 and len(g.get("chunks", [])) <= 2
                    for g in groups
                )
                and all(
                    all(
                        k in c
                        for k in ("chunk_id", "source_id", "source_title", "source_url", "chunk_index", "similarity", "excerpt")
                    )
                    for g in groups
                    for c in g.get("chunks", [])
                )
            )
            results["TEST_2_PER_SOURCE_LIMITS"] = (
                "PASS" if t2_ok else "FAIL",
                f"status={r2.status_code}, group_counts={[g.get('chunk_count') for g in groups]}",
            )

            # TEST 3: No relevant results (high similarity threshold on unrelated topic)
            r3 = await http.post(
                f"{BASE_URL}/api/v1/comparisons/retrieve",
                headers=headers_a,
                json={
                    "topic": "Ancient Roman aqueduct masonry mortar composition",
                    "source_ids": [str(src_1.id), str(src_2.id)],
                    "match_threshold": 0.8,
                },
            )
            b3 = r3.json()
            t3_ok = (
                r3.status_code == 200
                and b3.get("total_chunks") == 0
                and set(b3.get("sources_without_results", [])) == {str(src_1.id), str(src_2.id)}
                and all(g.get("chunk_count") == 0 and g.get("chunks") == [] for g in b3.get("chunk_groups", []))
            )
            results["TEST_3_NO_RELEVANT_RESULTS"] = (
                "PASS" if t3_ok else "FAIL",
                f"status={r3.status_code}, total_chunks={b3.get('total_chunks')}, empty_sources={len(b3.get('sources_without_results', []))}",
            )

            # TEST 4: Cross-user isolation (User B submits User A's source IDs)
            r4 = await http.post(
                f"{BASE_URL}/api/v1/comparisons/retrieve",
                headers=headers_b,
                json={
                    "topic": "Compare caching strategies",
                    "source_ids": [str(src_1.id), str(src_2.id)],
                },
            )
            t4_ok = (
                r4.status_code == 404
                and str(src_1.id) not in r4.text
                and str(src_2.id) not in r4.text
                and "Redis" not in r4.text
            )
            results["TEST_4_CROSS_USER_ISOLATION"] = (
                "PASS" if t4_ok else "FAIL",
                f"status={r4.status_code}, leaked_details={str(src_1.id) in r4.text or str(src_2.id) in r4.text}",
            )

            # TEST 5: Incomplete source -> 400
            r5 = await http.post(
                f"{BASE_URL}/api/v1/comparisons/retrieve",
                headers=headers_a,
                json={
                    "topic": "Compare caching strategies",
                    "source_ids": [str(src_1.id), str(src_pending.id)],
                },
            )
            results["TEST_5_INCOMPLETE_SOURCE"] = (
                "PASS" if r5.status_code == 400 else "FAIL",
                f"status={r5.status_code}",
            )

            # TEST 6: Input validation
            val_cases = {
                "lt_two": await http.post(
                    f"{BASE_URL}/api/v1/comparisons/retrieve",
                    headers=headers_a,
                    json={"topic": "Compare", "source_ids": [str(src_1.id)]},
                ),
                "duplicate": await http.post(
                    f"{BASE_URL}/api/v1/comparisons/retrieve",
                    headers=headers_a,
                    json={"topic": "Compare", "source_ids": [str(src_1.id), str(src_1.id)]},
                ),
                "gt_ten": await http.post(
                    f"{BASE_URL}/api/v1/comparisons/retrieve",
                    headers=headers_a,
                    json={"topic": "Compare", "source_ids": [str(uuid4()) for _ in range(11)]},
                ),
                "bad_uuid": await http.post(
                    f"{BASE_URL}/api/v1/comparisons/retrieve",
                    headers=headers_a,
                    json={"topic": "Compare", "source_ids": ["not-a-uuid", str(src_1.id)]},
                ),
                "bad_limit": await http.post(
                    f"{BASE_URL}/api/v1/comparisons/retrieve",
                    headers=headers_a,
                    json={"topic": "Compare", "source_ids": [str(src_1.id), str(src_2.id)], "max_chunks_per_source": 25},
                ),
                "bad_threshold": await http.post(
                    f"{BASE_URL}/api/v1/comparisons/retrieve",
                    headers=headers_a,
                    json={"topic": "Compare", "source_ids": [str(src_1.id), str(src_2.id)], "match_threshold": 1.5},
                ),
            }
            val_statuses = {k: v.status_code for k, v in val_cases.items()}
            t6_ok = all(code == 422 for code in val_statuses.values())
            results["TEST_6_INPUT_VALIDATION"] = (
                "PASS" if t6_ok else "FAIL",
                f"statuses={val_statuses}",
            )

            # TEST 7: Cleanup
            del_statuses = []
            verify_gone_statuses = []
            for sid in created_source_ids:
                dr = await http.delete(f"{BASE_URL}/api/v1/sources/{sid}", headers=headers_a)
                del_statuses.append(dr.status_code)
                gr = await http.get(f"{BASE_URL}/api/v1/sources/{sid}", headers=headers_a)
                verify_gone_statuses.append(gr.status_code)
            t7_ok = (
                all(s == 200 for s in del_statuses)
                and all(s == 404 for s in verify_gone_statuses)
            )
            results["TEST_7_CLEANUP"] = (
                "PASS" if t7_ok else "FAIL",
                f"delete_statuses={del_statuses}, post_delete_get_statuses={verify_gone_statuses}",
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()

    return results


def main() -> None:
    results = asyncio.run(run_verification())
    print(json.dumps(results, indent=2))
    if any(status != "PASS" for status, _ in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
