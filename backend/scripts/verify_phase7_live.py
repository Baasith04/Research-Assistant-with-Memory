"""Phase 7 Final Live Verification against a real Uvicorn HTTP server, Supabase, and Gemini.

Never prints access tokens, API keys, passwords, or private memory content.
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
from uuid import UUID, uuid4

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

PORT = 8019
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
    user_b = verify_supabase_jwt(tok_b, settings)
    client_a = get_supabase_user_client(tok_a, settings)
    src_repo_a = SourceRepository(client_a)
    chunk_repo_a = ChunkRepository(client_a)
    embedder = EmbeddingService(
        api_key=settings.gemini_api_key,
        model_name=settings.gemini_embedding_model,
        dimensions=settings.gemini_embedding_dimensions,
    )

    results: dict[str, tuple[str, str]] = {}
    headers_a = {"Authorization": f"Bearer {tok_a}"}
    headers_b = {"Authorization": f"Bearer {tok_b}"}

    conv1_id: str | None = None
    conv2_id: str | None = None
    mem_id: str | None = None
    src_id: str | None = None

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
            ready = await wait_for_server(http)
            if not ready:
                rc = proc.poll()
                results["SERVER_STARTUP"] = ("FAIL", f"Uvicorn did not become ready on port {PORT} (rc={rc})")
                return results
            results["SERVER_STARTUP"] = ("PASS", f"Uvicorn live on {BASE_URL}")

            # 1. Health endpoints & Security headers
            r_h1 = await http.get(f"{BASE_URL}/health")
            r_h2 = await http.get(f"{BASE_URL}/api/v1/health")
            health_ok = (
                r_h1.status_code == 200
                and r_h2.status_code == 200
                and r_h1.json().get("status") == "ok"
                and r_h2.json().get("status") == "ok"
            )
            results["HEALTH_ENDPOINTS"] = (
                "PASS" if health_ok else "FAIL",
                f"/health={r_h1.status_code}, /api/v1/health={r_h2.status_code}",
            )

            sec_headers_ok = (
                r_h1.headers.get("x-content-type-options") == "nosniff"
                and r_h1.headers.get("x-frame-options") == "DENY"
                and r_h1.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
                and "camera=()" in (r_h1.headers.get("permissions-policy") or "")
                and r_h2.headers.get("cache-control") == "no-store"
            )
            results["SECURITY_HEADERS"] = (
                "PASS" if sec_headers_ok else "FAIL",
                "nosniff, DENY, referrer-policy, permissions-policy, api cache-control=no-store",
            )

            # 2. CORS check (configured vs unconfigured origin)
            r_cors_ok = await http.options(
                f"{BASE_URL}/api/v1/sources",
                headers={
                    "Origin": "http://localhost:3000",
                    "Access-Control-Request-Method": "GET",
                },
            )
            r_cors_bad = await http.options(
                f"{BASE_URL}/api/v1/sources",
                headers={
                    "Origin": "https://unconfigured.evil.example",
                    "Access-Control-Request-Method": "GET",
                },
            )
            cors_passed = (
                r_cors_ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
                and "access-control-allow-origin" not in r_cors_bad.headers
            )
            results["CORS_POLICY"] = (
                "PASS" if cors_passed else "FAIL",
                f"allowed_origin={r_cors_ok.headers.get('access-control-allow-origin')}, "
                f"rejected_has_header={'access-control-allow-origin' in r_cors_bad.headers}",
            )

            # 3. Authenticated Conversations, Memories, Sources & Cross-Chat Memory (6D)
            r_c1 = await http.post(
                f"{BASE_URL}/api/v1/conversations",
                headers=headers_a,
                json={"title": "Phase 7 Live Conv 1"},
            )
            if r_c1.status_code == 201:
                conv1_id = r_c1.json()["id"]

            r_mem = await http.post(
                f"{BASE_URL}/api/v1/memories",
                headers=headers_a,
                json={
                    "memory_type": "preference",
                    "content": "I prefer Java for backend development.",
                    "importance": 5,
                    "source_conversation_id": conv1_id,
                },
            )
            if r_mem.status_code == 201:
                mem_id = r_mem.json()["id"]

            r_c2 = await http.post(
                f"{BASE_URL}/api/v1/conversations",
                headers=headers_a,
                json={"title": "Phase 7 Live Conv 2"},
            )
            if r_c2.status_code == 201:
                conv2_id = r_c2.json()["id"]

            r_list_mem = await http.get(f"{BASE_URL}/api/v1/memories", headers=headers_a)
            r_list_conv = await http.get(f"{BASE_URL}/api/v1/conversations", headers=headers_a)

            results["AUTH_CRUD_ENDPOINTS"] = (
                "PASS"
                if (
                    r_c1.status_code == 201
                    and r_mem.status_code == 201
                    and r_c2.status_code == 201
                    and r_list_mem.status_code == 200
                    and r_list_conv.status_code == 200
                )
                else "FAIL",
                f"conv1={r_c1.status_code}, mem={r_mem.status_code}, conv2={r_c2.status_code}",
            )

            # Cross-chat memory retrieval
            r_chat_mem = await http.post(
                f"{BASE_URL}/api/v1/chat/ask",
                headers=headers_a,
                json={
                    "question": "Which programming language do I prefer for backend development?",
                    "conversation_id": conv2_id,
                    "include_memory": True,
                },
            )
            b_mem = r_chat_mem.json()
            mem_refs = b_mem.get("memory_references", [])
            cross_chat_ok = (
                r_chat_mem.status_code == 200
                and "java" in b_mem.get("answer", "").lower()
                and b_mem.get("memories_used", 0) >= 1
                and all("content" not in ref for ref in mem_refs)
                and b_mem.get("citations") == []
            )
            results["CROSS_CHAT_MEMORY_6D"] = (
                "PASS" if cross_chat_ok else "FAIL",
                f"status={r_chat_mem.status_code}, memories_used={b_mem.get('memories_used')}, citations={len(b_mem.get('citations', []))}",
            )

            # Seed a temporary source owned by User A for Research-only & Combined RAG
            test_url = f"https://example.com/phase7-live-{uuid4().hex[:8]}"
            src_a = src_repo_a.create(
                user_id=user_a.user_id,
                url=test_url,
                title="Phase 7 Microservice Architecture Guide",
                domain="example.com",
                status="completed",
            )
            src_id = str(src_a.id)
            chunk_text = (
                "For high-throughput microservices, use stateless REST endpoints, "
                "connection pooling, and exponential backoff with jitter on upstream retries."
            )
            chunk_emb = embedder.embed_documents([chunk_text])[0]
            chunk_repo_a.replace_source_chunks(
                source_id=src_a.id,
                user_id=user_a.user_id,
                chunks=[
                    {
                        "chunk_index": 0,
                        "content": chunk_text,
                        "token_count": 26,
                        "embedding": chunk_emb,
                        "metadata": {"title": src_a.title},
                    }
                ],
                title=src_a.title,
                content_hash=uuid4().hex,
            )

            r_src_get = await http.get(f"{BASE_URL}/api/v1/sources/{src_id}", headers=headers_a)
            r_res_only = await http.post(
                f"{BASE_URL}/api/v1/chat/ask",
                headers=headers_a,
                json={
                    "question": "What retry strategy is recommended for microservices?",
                    "source_ids": [src_id],
                    "include_memory": False,
                },
            )
            b_res = r_res_only.json()
            research_ok = (
                r_src_get.status_code == 200
                and r_res_only.status_code == 200
                and len(b_res.get("citations", [])) >= 1
                and b_res.get("memories_used") == 0
            )
            results["RESEARCH_ONLY_RAG"] = (
                "PASS" if research_ok else "FAIL",
                f"source_get={r_src_get.status_code}, chat={r_res_only.status_code}, citations={len(b_res.get('citations', []))}, memories_used={b_res.get('memories_used')}",
            )

            r_combined = await http.post(
                f"{BASE_URL}/api/v1/chat/ask",
                headers=headers_a,
                json={
                    "question": "Considering my backend language preference, what retry strategy should my microservices use?",
                    "source_ids": [src_id],
                    "include_memory": True,
                },
            )
            b_comb = r_combined.json()
            comb_cits = b_comb.get("citations", [])
            combined_ok = (
                r_combined.status_code == 200
                and len(comb_cits) >= 1
                and b_comb.get("memories_used", 0) >= 1
                and all(c.get("source_id") == src_id for c in comb_cits)
            )
            results["COMBINED_RAG"] = (
                "PASS" if combined_ok else "FAIL",
                f"status={r_combined.status_code}, citations={len(comb_cits)}, memories_used={b_comb.get('memories_used')}",
            )

            # 4. User B isolation checks
            r_b_src = await http.get(f"{BASE_URL}/api/v1/sources/{src_id}", headers=headers_b)
            r_b_conv = await http.get(f"{BASE_URL}/api/v1/conversations/{conv1_id}", headers=headers_b)
            r_b_mem = await http.get(f"{BASE_URL}/api/v1/memories/{mem_id}", headers=headers_b)
            iso_ok = (
                r_b_src.status_code == 404
                and r_b_conv.status_code == 404
                and r_b_mem.status_code == 404
            )
            results["TWO_USER_ISOLATION"] = (
                "PASS" if iso_ok else "FAIL",
                f"UserB source={r_b_src.status_code}, conv={r_b_conv.status_code}, mem={r_b_mem.status_code}",
            )

            # 5. Concurrency verification (concurrent chat + DB reads + health probe)
            t0 = time.monotonic()
            conc_tasks = [
                http.post(
                    f"{BASE_URL}/api/v1/chat/ask",
                    headers=headers_a,
                    json={
                        "question": "Summarize the microservice retry guidance.",
                        "source_ids": [src_id],
                        "include_memory": False,
                    },
                ),
                http.get(f"{BASE_URL}/api/v1/sources", headers=headers_a),
                http.get(f"{BASE_URL}/api/v1/conversations", headers=headers_a),
                http.get(f"{BASE_URL}/api/v1/memories", headers=headers_a),
                http.get(f"{BASE_URL}/api/v1/sources", headers=headers_b),
                http.get(f"{BASE_URL}/api/v1/memories", headers=headers_b),
                http.get(f"{BASE_URL}/health"),
            ]
            conc_resps = await asyncio.gather(*conc_tasks)
            elapsed = time.monotonic() - t0
            b_sources = [item["id"] for item in conc_resps[4].json().get("items", [])]
            b_memories = [item["id"] for item in conc_resps[5].json().get("items", [])]
            conc_ok = (
                all(r.status_code == 200 for r in conc_resps)
                and src_id not in b_sources
                and mem_id not in b_memories
            )
            results["CONCURRENCY_NON_BLOCKING"] = (
                "PASS" if conc_ok else "FAIL",
                f"7 concurrent requests statuses={[r.status_code for r in conc_resps]}, total_s={elapsed:.2f}, zero_leakage={src_id not in b_sources and mem_id not in b_memories}",
            )

            # 6. Rate limiting (60 req/min default) & health exemption using isolated X-Forwarded-For
            rl_headers = {"X-Forwarded-For": "198.51.100.77"}
            statuses = []
            last_resp = None
            for _ in range(settings.rate_limit_requests_per_minute + 1):
                resp = await http.get(f"{BASE_URL}/api/v1/sources", headers=rl_headers)
                statuses.append(resp.status_code)
                last_resp = resp
            r_exempt_h1 = await http.get(f"{BASE_URL}/health", headers=rl_headers)
            r_exempt_h2 = await http.get(f"{BASE_URL}/api/v1/health", headers=rl_headers)
            rl_ok = (
                all(s == 401 for s in statuses[:-1])
                and statuses[-1] == 429
                and int(last_resp.headers.get("retry-after", "0")) >= 1
                and last_resp.json().get("error", {}).get("code") == "rate_limit_exceeded"
                and r_exempt_h1.status_code == 200
                and r_exempt_h2.status_code == 200
            )
            results["RATE_LIMIT_AND_HEALTH_EXEMPT"] = (
                "PASS" if rl_ok else "FAIL",
                f"61st_status={statuses[-1]}, retry_after={last_resp.headers.get('retry-after')}, health_exempt=({r_exempt_h1.status_code},{r_exempt_h2.status_code})",
            )

            # 7. Cleanup via authenticated HTTP endpoints
            del_mem = await http.delete(f"{BASE_URL}/api/v1/memories/{mem_id}", headers=headers_a) if mem_id else None
            del_c1 = await http.delete(f"{BASE_URL}/api/v1/conversations/{conv1_id}", headers=headers_a) if conv1_id else None
            del_c2 = await http.delete(f"{BASE_URL}/api/v1/conversations/{conv2_id}", headers=headers_a) if conv2_id else None
            del_src = await http.delete(f"{BASE_URL}/api/v1/sources/{src_id}", headers=headers_a) if src_id else None
            cleanup_ok = all(
                r is not None and r.status_code == 200
                for r in (del_mem, del_c1, del_c2, del_src)
            )
            results["CLEANUP"] = (
                "PASS" if cleanup_ok else "FAIL",
                f"mem={del_mem.status_code if del_mem else None}, conv1={del_c1.status_code if del_c1 else None}, conv2={del_c2.status_code if del_c2 else None}, src={del_src.status_code if del_src else None}",
            )
    except Exception as exc:
        results["UNHANDLED_ERROR"] = ("FAIL", f"{type(exc).__name__}: {exc}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

        log_file.seek(0)
        stdout_logs = log_file.read()
        log_file.close()

        # Check logs for accidental secret/token/private memory leakage
        sensitive_values = [
            tok_a,
            tok_b,
            settings.gemini_api_key.strip(),
            settings.supabase_anon_key.strip(),
            raw_env.get("TEST_USER_PASSWORD", "").strip(),
            raw_env.get("TEST_USER_B_PASSWORD", "").strip(),
            "I prefer Java for backend development.",
        ]
        leaked = [
            idx
            for idx, val in enumerate(sensitive_values)
            if val and val in (stdout_logs or "")
        ]
        results["LOG_SECRET_HYGIENE"] = (
            "PASS" if not leaked else "FAIL",
            f"server_log_lines={len((stdout_logs or '').splitlines())}, leaked_items={len(leaked)}",
        )
        if "UNHANDLED_ERROR" in results and not leaked:
            tail = "\n".join((stdout_logs or "").splitlines()[-15:])
            results["SERVER_LOG_TAIL"] = ("INFO", tail)

    return results


def main() -> None:
    results = asyncio.run(run_verification())
    print(json.dumps(results, indent=2))
    if any(status != "PASS" for status, _ in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
