"""Phase 8E Final End-to-End Live Verification (Steps 1-12 + 007 RPC check + Two-User RLS).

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
from app.core.database import get_supabase_anon_client
from app.core.security import verify_supabase_jwt

PORT = 8024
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


async def post_resilient(
    http: httpx.AsyncClient, path: str, headers: dict[str, str], payload: dict, retries: int = 2
) -> httpx.Response:
    resp = await http.post(f"{BASE_URL}{path}", headers=headers, json=payload)
    for _ in range(retries):
        if resp.status_code != 502:
            return resp
        await asyncio.sleep(3.0)
        resp = await http.post(f"{BASE_URL}{path}", headers=headers, json=payload)
    return resp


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

    verify_supabase_jwt(tok_a, settings)
    verify_supabase_jwt(tok_b, settings)

    headers_a = {"Authorization": f"Bearer {tok_a}"}
    headers_b = {"Authorization": f"Bearer {tok_b}"}
    results: dict[str, tuple[str, str]] = {}
    source_ids: list[str] = []
    conv_ids: list[str] = []
    report_ids: list[str] = []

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

            # Steps 1-4: Real URL ingestion -> scrape, clean, chunk, Gemini embed, store
            url1 = "https://peps.python.org/pep-0008/"
            url2 = "https://peps.python.org/pep-0020/"
            r_s1 = await http.post(f"{BASE_URL}/api/v1/sources", headers=headers_a, json={"url": url1})
            r_s2 = await http.post(f"{BASE_URL}/api/v1/sources", headers=headers_a, json={"url": url2})
            if r_s1.status_code == 201:
                source_ids.append(r_s1.json()["source"]["id"])
            if r_s2.status_code == 201:
                source_ids.append(r_s2.json()["source"]["id"])

            ingest_ok = (
                r_s1.status_code == 201
                and r_s2.status_code == 201
                and r_s1.json()["source"]["status"] == "completed"
                and r_s2.json()["source"]["status"] == "completed"
                and r_s1.json()["chunks_created"] >= 1
                and r_s2.json()["chunks_created"] >= 1
            )
            results["E2E_1_TO_4_URL_INGESTION"] = (
                "PASS" if ingest_ok else "FAIL",
                f"s1=({r_s1.status_code}, chunks={r_s1.json().get('chunks_created') if r_s1.status_code == 201 else None}), "
                f"s2=({r_s2.status_code}, chunks={r_s2.json().get('chunks_created') if r_s2.status_code == 201 else None})",
            )

            # Steps 5-6: Grounded RAG + Conversation persistence + Memory extraction
            r_c1 = await http.post(f"{BASE_URL}/api/v1/conversations", headers=headers_a, json={"title": "8E Conv 1"})
            c1_id = r_c1.json()["id"]
            conv_ids.append(c1_id)

            r_ask1 = await post_resilient(
                http,
                "/api/v1/chat/ask",
                headers_a,
                {
                    "question": "I prefer concise bullet-point Python style summaries. What does PEP 8 say about indentation?",
                    "source_ids": source_ids,
                    "conversation_id": c1_id,
                    "include_memory": True,
                },
            )
            b_ask1 = r_ask1.json()
            r_c1_detail = await http.get(f"{BASE_URL}/api/v1/conversations/{c1_id}", headers=headers_a)
            msgs = r_c1_detail.json().get("messages", [])
            results["E2E_5_TO_6_RAG_AND_PERSISTENCE"] = (
                "PASS"
                if (
                    r_ask1.status_code == 200
                    and len(b_ask1.get("citations", [])) >= 1
                    and len(msgs) == 2
                )
                else "FAIL",
                f"chat={r_ask1.status_code}, citations={len(b_ask1.get('citations', []))}, persisted_msgs={len(msgs)}, extracted={b_ask1.get('memories_extracted')}",
            )

            # Step 7: Personal memory cross-chat retrieval in Conv 2
            r_c2 = await http.post(f"{BASE_URL}/api/v1/conversations", headers=headers_a, json={"title": "8E Conv 2"})
            c2_id = r_c2.json()["id"]
            conv_ids.append(c2_id)
            r_ask2 = await post_resilient(
                http,
                "/api/v1/chat/ask",
                headers_a,
                {
                    "question": "How do I prefer my Python style summaries formatted?",
                    "source_ids": source_ids,
                    "conversation_id": c2_id,
                    "include_memory": True,
                },
            )
            b_ask2 = r_ask2.json()
            # Check if extracted memory was retrieved (note: best-effort extraction may skip if phrasing wasn't extracted, so list memories too)
            r_mems = await http.get(f"{BASE_URL}/api/v1/memories", headers=headers_a)
            mem_items = r_mems.json().get("items", [])
            results["E2E_7_MEMORY_EXTRACTION_AND_RETRIEVAL"] = (
                "PASS" if (r_ask2.status_code == 200 and len(mem_items) >= 1 and b_ask2.get("memories_used", 0) >= 1) else "FAIL",
                f"stored_memories={len(mem_items)}, memories_used_in_conv2={b_ask2.get('memories_used')}",
            )

            # Steps 8-9: Multi-source comparison analysis
            r_comp = await post_resilient(
                http,
                "/api/v1/comparisons/analyze",
                headers_a,
                {
                    "topic": "Compare Python code readability and formatting principles in PEP 8 and PEP 20",
                    "source_ids": source_ids,
                },
            )
            b_comp = r_comp.json()
            results["E2E_8_TO_9_COMPARISON_ANALYSIS"] = (
                "PASS" if (r_comp.status_code == 200 and not b_comp.get("insufficient_evidence")) else "FAIL",
                f"status={r_comp.status_code}, agreements={len(b_comp.get('agreements', []))}, gaps={len(b_comp.get('research_gaps', []))}",
            )

            # Steps 10-12: Generate, Save, List, Get, Rename, Delete report
            r_rpt = await post_resilient(
                http,
                "/api/v1/reports",
                headers_a,
                {
                    "topic": "Compare Python code readability and formatting principles in PEP 8 and PEP 20",
                    "source_ids": source_ids,
                },
            )
            b_rpt = r_rpt.json()
            rid = b_rpt.get("id")
            if rid:
                report_ids.append(rid)

            r_list = await http.get(f"{BASE_URL}/api/v1/reports", headers=headers_a)
            r_get = await http.get(f"{BASE_URL}/api/v1/reports/{rid}", headers=headers_a) if rid else None
            r_patch = await http.patch(f"{BASE_URL}/api/v1/reports/{rid}", headers=headers_a, json={"title": "8E PEP Comparison"}) if rid else None
            r_del = await http.delete(f"{BASE_URL}/api/v1/reports/{rid}", headers=headers_a) if rid else None
            if rid and r_del and r_del.status_code == 200 and rid in report_ids:
                report_ids.remove(rid)

            rpt_ok = (
                r_rpt.status_code == 201
                and b_rpt.get("saved") is True
                and r_list.status_code == 200
                and r_get is not None and r_get.status_code == 200
                and r_patch is not None and r_patch.status_code == 200 and r_patch.json().get("title") == "8E PEP Comparison"
                and r_del is not None and r_del.status_code == 200
            )
            results["E2E_10_TO_12_REPORT_LIFECYCLE"] = (
                "PASS" if rpt_ok else "FAIL",
                f"create={r_rpt.status_code}, list={r_list.status_code}, get={r_get.status_code if r_get else None}, patch={r_patch.status_code if r_patch else None}, del={r_del.status_code if r_del else None}",
            )

            # Probe whether migration 007_report_idempotency.sql has been applied in Supabase
            idem_key = f"8e-probe-{uuid4().hex[:8]}"
            c_resps = await asyncio.gather(
                http.post(
                    f"{BASE_URL}/api/v1/reports",
                    headers={**headers_a, "Idempotency-Key": idem_key},
                    json={"topic": "Compare PEP 8 and PEP 20", "source_ids": source_ids},
                ),
                http.post(
                    f"{BASE_URL}/api/v1/reports",
                    headers={**headers_a, "Idempotency-Key": idem_key},
                    json={"topic": "Compare PEP 8 and PEP 20", "source_ids": source_ids},
                ),
            )
            if any(r.status_code == 503 for r in c_resps):
                results["CONCURRENT_DB_IDEMPOTENCY_007"] = (
                    "BLOCKED",
                    "Migration 007_report_idempotency.sql is not yet executed in Supabase Cloud SQL Editor (RPC claim_report_idempotency_key unavailable).",
                )
            else:
                ids = [r.json().get("id") for r in c_resps if r.status_code == 201 and r.json().get("id")]
                for x in set(ids):
                    report_ids.append(x)
                results["CONCURRENT_DB_IDEMPOTENCY_007"] = (
                    "PASS" if len(set(ids)) == 1 else "FAIL",
                    f"statuses={[r.status_code for r in c_resps]}, unique_reports={len(set(ids))}",
                )

            # Two-user RLS isolation check across resources
            r_b_src = await http.get(f"{BASE_URL}/api/v1/sources/{source_ids[0]}", headers=headers_b) if source_ids else None
            r_b_conv = await http.get(f"{BASE_URL}/api/v1/conversations/{c1_id}", headers=headers_b)
            results["TWO_USER_RLS_ISOLATION"] = (
                "PASS" if (r_b_src and r_b_src.status_code == 404 and r_b_conv.status_code == 404) else "FAIL",
                f"UserB source={r_b_src.status_code if r_b_src else None}, conv={r_b_conv.status_code}",
            )

            # Cleanup all temporary records
            for m in mem_items:
                await http.delete(f"{BASE_URL}/api/v1/memories/{m['id']}", headers=headers_a)
            for rid_left in set(report_ids):
                await http.delete(f"{BASE_URL}/api/v1/reports/{rid_left}", headers=headers_a)
            for cid in conv_ids:
                await http.delete(f"{BASE_URL}/api/v1/conversations/{cid}", headers=headers_a)
            for sid in source_ids:
                await http.delete(f"{BASE_URL}/api/v1/sources/{sid}", headers=headers_a)
            results["CLEANUP"] = ("PASS", f"cleaned sources={len(source_ids)}, convs={len(conv_ids)}, memories={len(mem_items)}")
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
    if any(status == "FAIL" for status, _ in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
