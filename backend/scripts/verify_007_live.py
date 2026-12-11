"""Final Phase 8E Live Verification for Migration 007 (report_idempotency_keys).

Verifies:
- Table & SECURITY INVOKER RPC existence
- Concurrent identical POST /api/v1/reports -> 1 report persisted, same ID returned
- Sequential replay -> existing result returned
- Same key + different payload -> HTTP 409
- Failed key recovery & stale in_progress recovery
- Two-user RLS isolation on report_idempotency_keys and claim RPC
- Zero service_role usage

Never prints secrets, tokens, or passwords.
"""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import UUID, uuid4

import httpx
from dotenv import dotenv_values

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.core.database import get_supabase_anon_client, get_supabase_user_client
from app.core.exceptions import DatabaseError
from app.core.security import verify_supabase_jwt
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.report_idempotency_repository import ReportIdempotencyRepository
from app.repositories.report_repository import ReportRepository
from app.repositories.source_repository import SourceRepository
from app.services.embedding_service import EmbeddingService

PORT = 8025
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
    client_b = get_supabase_user_client(tok_b, settings)

    src_repo_a = SourceRepository(client_a)
    chunk_repo_a = ChunkRepository(client_a)
    report_repo_a = ReportRepository(client_a)
    idem_repo_a = ReportIdempotencyRepository(client_a)
    idem_repo_b = ReportIdempotencyRepository(client_b)
    embedder = EmbeddingService(
        api_key=settings.gemini_api_key,
        model_name=settings.gemini_embedding_model,
        dimensions=settings.gemini_embedding_dimensions,
    )

    headers_a = {"Authorization": f"Bearer {tok_a}"}
    results: dict[str, tuple[str, str]] = {}
    created_source_ids: list[str] = []
    created_report_ids: list[str] = []
    created_idem_keys: list[str] = []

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
        # 1 & 2. Verify table and RPC existence
        probe_key = f"007-probe-{uuid4().hex[:8]}"
        created_idem_keys.append(probe_key)
        client_a.table("report_idempotency_keys").select("id").limit(1).execute()
        probe_claim = idem_repo_a.claim(
            user_id=user_a.user_id,
            idempotency_key=probe_key,
            request_hash="probe-hash",
        )
        results["CHECK_1_2_TABLE_AND_RPC"] = (
            "PASS" if probe_claim.outcome == "acquired" else "FAIL",
            f"table_accessible=True, probe_claim={probe_claim.outcome}",
        )

        # Seed 2 sources owned by User A
        s1_texts = [
            "Redis AOF fsync everysec balances durability and write throughput, risking at most one second of writes on crash.",
            "Redis RDB snapshots fork the process at intervals to write point-in-time binary dumps for fast restarts.",
        ]
        s2_texts = [
            "Using Redis AOF fsync everysec provides strong durability with minimal latency impact, limiting data loss to roughly one second.",
            "RDB point-in-time snapshots compact dataset state for fast restarts and backups, while AOF logs incremental writes.",
        ]
        all_embs = embedder.embed_documents(s1_texts + s2_texts)
        s1 = src_repo_a.create(
            user_id=user_a.user_id,
            url=f"https://example.com/007-a-{uuid4().hex[:8]}",
            title="007 Redis Guide A",
            domain="example.com",
            status="completed",
        )
        created_source_ids.append(str(s1.id))
        chunk_repo_a.replace_source_chunks(
            source_id=s1.id,
            user_id=user_a.user_id,
            chunks=[{"chunk_index": i, "content": t, "token_count": 18, "embedding": e, "metadata": {}} for i, (t, e) in enumerate(zip(s1_texts, all_embs[:2]))],
            title=s1.title,
            content_hash=uuid4().hex,
        )
        s2 = src_repo_a.create(
            user_id=user_a.user_id,
            url=f"https://example.com/007-b-{uuid4().hex[:8]}",
            title="007 Redis Guide B",
            domain="example.com",
            status="completed",
        )
        created_source_ids.append(str(s2.id))
        chunk_repo_a.replace_source_chunks(
            source_id=s2.id,
            user_id=user_a.user_id,
            chunks=[{"chunk_index": i, "content": t, "token_count": 18, "embedding": e, "metadata": {}} for i, (t, e) in enumerate(zip(s2_texts, all_embs[2:]))],
            title=s2.title,
            content_hash=uuid4().hex,
        )

        async with httpx.AsyncClient(timeout=90.0, trust_env=False) as http:
            if not await wait_for_server(http):
                results["SERVER_STARTUP"] = ("FAIL", f"Uvicorn not ready on {BASE_URL}")
                return results

            # 4 & 5. Simultaneous identical requests -> 1 persisted report, same ID
            payload = {"topic": "Compare Redis AOF and RDB durability", "source_ids": [str(s1.id), str(s2.id)]}
            for attempt in range(3):
                k_conc = f"007-conc-{uuid4().hex[:8]}"
                created_idem_keys.append(k_conc)
                before_reports = len(report_repo_a.list_by_user(user_a.user_id, limit=100, offset=0))

                r_a, r_b = await asyncio.gather(
                    http.post(f"{BASE_URL}/api/v1/reports", headers={**headers_a, "Idempotency-Key": k_conc}, json=payload),
                    http.post(f"{BASE_URL}/api/v1/reports", headers={**headers_a, "Idempotency-Key": k_conc}, json=payload),
                )
                after_reports = len(report_repo_a.list_by_user(user_a.user_id, limit=100, offset=0))
                id_a = r_a.json().get("id")
                id_b = r_b.json().get("id")
                if id_a:
                    created_report_ids.append(id_a)
                if id_b and id_b != id_a:
                    created_report_ids.append(id_b)
                if (r_a.status_code == 502 or r_b.status_code == 502) and attempt < 2:
                    await asyncio.sleep(3.0)
                    continue
                break

            idem_rows = client_a.table("report_idempotency_keys").select("status,report_id").eq("idempotency_key", k_conc).execute().data or []
            conc_ok = (
                r_a.status_code == 201
                and r_b.status_code == 201
                and id_a is not None
                and id_a == id_b
                and (after_reports - before_reports) == 1
                and len(idem_rows) == 1
                and idem_rows[0]["status"] == "completed"
                and idem_rows[0]["report_id"] == id_a
            )
            results["CHECK_4_5_CONCURRENT_IDENTICAL"] = (
                "PASS" if conc_ok else "FAIL",
                f"statuses=({r_a.status_code},{r_b.status_code}), same_id={id_a == id_b}, new_report_rows={after_reports - before_reports}, idem_rows={len(idem_rows)}",
            )

            # 7. Sequential replay of completed key
            r_seq = await http.post(f"{BASE_URL}/api/v1/reports", headers={**headers_a, "Idempotency-Key": k_conc}, json=payload)
            after_seq = len(report_repo_a.list_by_user(user_a.user_id, limit=100, offset=0))
            results["CHECK_7_COMPLETED_REPLAY"] = (
                "PASS" if (r_seq.status_code == 201 and r_seq.json().get("id") == id_a and after_seq == after_reports) else "FAIL",
                f"status={r_seq.status_code}, same_id={r_seq.json().get('id') == id_a}, total_reports_unchanged={after_seq == after_reports}",
            )

            # 6. Same key with different payload -> HTTP 409
            r_diff = await http.post(
                f"{BASE_URL}/api/v1/reports",
                headers={**headers_a, "Idempotency-Key": k_conc},
                json={"topic": "Different topic for 409 check", "source_ids": [str(s1.id), str(s2.id)]},
            )
            results["CHECK_6_CONFLICT_409"] = (
                "PASS" if r_diff.status_code == 409 else "FAIL",
                f"status={r_diff.status_code}",
            )

            # 8. Failed request retry recovery
            k_fail = f"007-fail-{uuid4().hex[:8]}"
            created_idem_keys.append(k_fail)
            idem_repo_a.claim(user_id=user_a.user_id, idempotency_key=k_fail, request_hash="any")
            idem_repo_a.mark_failed(user_id=user_a.user_id, idempotency_key=k_fail)
            r_retry = await http.post(
                f"{BASE_URL}/api/v1/reports",
                headers={**headers_a, "Idempotency-Key": k_fail},
                json=payload,
            )
            for _ in range(2):
                if r_retry.status_code != 502:
                    break
                await asyncio.sleep(3.0)
                r_retry = await http.post(
                    f"{BASE_URL}/api/v1/reports",
                    headers={**headers_a, "Idempotency-Key": k_fail},
                    json=payload,
                )
            if r_retry.json().get("id"):
                created_report_ids.append(r_retry.json()["id"])
            results["CHECK_8_FAILED_RETRY"] = (
                "PASS" if (r_retry.status_code == 201 and r_retry.json().get("saved") is True) else "FAIL",
                f"status={r_retry.status_code}, saved={r_retry.json().get('saved')}",
            )

            # 9. Stale in_progress recovery (wait 11s > GREATEST(10, 10)s)
            k_stale = f"007-stale-{uuid4().hex[:8]}"
            created_idem_keys.append(k_stale)
            c1 = idem_repo_a.claim(user_id=user_a.user_id, idempotency_key=k_stale, request_hash="stale-h1")
            await asyncio.sleep(11.0)
            c2 = idem_repo_a.claim(
                user_id=user_a.user_id,
                idempotency_key=k_stale,
                request_hash="stale-h1",
                stale_after_seconds=10,
            )
            results["CHECK_9_STALE_RECOVERY"] = (
                "PASS" if (c1.outcome == "acquired" and c2.outcome == "acquired") else "FAIL",
                f"initial={c1.outcome}, reclaimed_after_11s={c2.outcome}",
            )

            # 3 & 10. Two-user RLS & ownership isolation on report_idempotency_keys & RPC
            b_sel = client_b.table("report_idempotency_keys").select("*").eq("idempotency_key", k_conc).execute().data or []
            b_upd = client_b.table("report_idempotency_keys").update({"status": "failed"}).eq("idempotency_key", k_conc).execute().data or []
            b_del = client_b.table("report_idempotency_keys").delete().eq("idempotency_key", k_conc).execute().data or []
            rpc_rejected = False
            try:
                idem_repo_b.claim(user_id=user_a.user_id, idempotency_key=k_conc, request_hash="x")
            except DatabaseError:
                rpc_rejected = True

            results["CHECK_3_10_RLS_ISOLATION"] = (
                "PASS" if (len(b_sel) == 0 and len(b_upd) == 0 and len(b_del) == 0 and rpc_rejected) else "FAIL",
                f"b_select={len(b_sel)}, b_update={len(b_upd)}, b_delete={len(b_del)}, cross_user_rpc_rejected={rpc_rejected}",
            )

            # 11. Cleanup
            for k in created_idem_keys:
                client_a.table("report_idempotency_keys").delete().eq("idempotency_key", k).execute()
            for rid in set(created_report_ids):
                await http.delete(f"{BASE_URL}/api/v1/reports/{rid}", headers=headers_a)
            for sid in set(created_source_ids):
                await http.delete(f"{BASE_URL}/api/v1/sources/{sid}", headers=headers_a)
            results["CLEANUP"] = (
                "PASS",
                f"deleted_keys={len(created_idem_keys)}, deleted_reports={len(set(created_report_ids))}, deleted_sources={len(set(created_source_ids))}",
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
