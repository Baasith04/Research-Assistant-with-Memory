"""Live Supabase + FastAPI verification for Checkpoint 6B: Personal Memory Foundation.

Never prints JWTs, passwords, API keys, or .env contents.
Never uses service_role credentials.
"""

import logging
import sys
from pathlib import Path
from uuid import UUID, uuid4

from dotenv import dotenv_values
from fastapi.testclient import TestClient

logging.disable(logging.INFO)

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.core.database import get_supabase_anon_client, get_supabase_user_client
from app.core.exceptions import DatabaseError
from app.core.security import verify_supabase_jwt
from app.main import app
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.memory_repository import MemoryRepository
from app.repositories.source_repository import SourceRepository
from app.services.embedding_service import EmbeddingService


def main() -> None:
    get_settings.cache_clear()
    settings = get_settings()
    raw_env = dotenv_values(BACKEND_DIR / ".env")

    email_a = (raw_env.get("TEST_USER_EMAIL") or "").strip()
    pass_a = (raw_env.get("TEST_USER_PASSWORD") or "").strip()
    email_b = (raw_env.get("TEST_USER_B_EMAIL") or "").strip()
    pass_b = (raw_env.get("TEST_USER_B_PASSWORD") or "").strip()

    anon = get_supabase_anon_client(settings)

    # 1. Authenticate User A and User B independently
    tok_a = anon.auth.sign_in_with_password({"email": email_a, "password": pass_a}).session.access_token
    tok_b = anon.auth.sign_in_with_password({"email": email_b, "password": pass_b}).session.access_token
    user_a = verify_supabase_jwt(tok_a, settings)
    user_b = verify_supabase_jwt(tok_b, settings)
    print("CHECK_1_AUTH_A_AND_B:", "PASS" if (user_a.user_id != user_b.user_id) else "FAIL")

    client_a = get_supabase_user_client(tok_a, settings)
    client_b = get_supabase_user_client(tok_b, settings)
    mem_repo_a = MemoryRepository(client_a)
    mem_repo_b = MemoryRepository(client_b)
    src_repo_a = SourceRepository(client_a)
    chunk_repo_a = ChunkRepository(client_a)

    embedder = EmbeddingService(
        api_key=settings.gemini_api_key,
        model_name=settings.gemini_embedding_model,
        dimensions=settings.gemini_embedding_dimensions,
    )

    api = TestClient(app)
    headers_a = {"Authorization": f"Bearer {tok_a}"}
    headers_b = {"Authorization": f"Bearer {tok_b}"}

    mem_id: UUID | None = None
    src_a = None

    try:
        # 16. Unauthenticated requests return 401
        unauth_codes = [
            api.get("/api/v1/memories").status_code,
            api.post("/api/v1/memories", json={"memory_type": "preference", "content": "x"}).status_code,
        ]
        print("CHECK_16_UNAUTH_401:", "PASS" if unauth_codes == [401, 401] else f"FAIL ({unauth_codes})")

        # 15. Invalid memory types, empty content, and invalid importance -> 422
        inv_codes = [
            api.post("/api/v1/memories", headers=headers_a, json={"memory_type": "bad_type", "content": "ok"}).status_code,
            api.post("/api/v1/memories", headers=headers_a, json={"memory_type": "preference", "content": "   "}).status_code,
            api.post("/api/v1/memories", headers=headers_a, json={"memory_type": "preference", "content": "ok", "importance": 9}).status_code,
        ]
        print("CHECK_15_INVALID_INPUTS_422:", "PASS" if inv_codes == [422, 422, 422] else f"FAIL ({inv_codes})")

        # Create a temporary source + chunk for User A to verify Check 14 later
        src_url = f"https://example.org/6b-isolation-{uuid4()}"
        src_a = src_repo_a.create(
            user_id=user_a.user_id,
            url=src_url,
            domain="example.org",
            title="6B Chunk Preservation Test",
            status="pending",
        )
        chunk_vec = embedder.embed_documents(["Research chunk about pgvector indexing."])[0]
        chunk_repo_a.replace_source_chunks(
            source_id=src_a.id,
            user_id=user_a.user_id,
            chunks=[
                {
                    "chunk_index": 0,
                    "content": "Research chunk about pgvector indexing.",
                    "token_count": 7,
                    "embedding": chunk_vec,
                    "metadata": {"source_url": src_url},
                }
            ],
            title="6B Chunk Preservation Test",
            content_hash="6b-chunk-hash",
        )

        # 2. User A creates a memory via POST /api/v1/memories
        r_create = api.post(
            "/api/v1/memories",
            headers=headers_a,
            json={
                "memory_type": "preference",
                "content": "Always format research summaries as concise bullet points.",
                "importance": 4,
            },
        )
        created = r_create.json()
        mem_id = UUID(created["id"]) if r_create.status_code == 201 else None
        print("CHECK_2_CREATE_MEMORY:", "PASS" if (r_create.status_code == 201 and mem_id) else f"FAIL ({r_create.status_code}:{created})")

        # 3. Verify persisted in Supabase with valid 1536-dim embedding
        rec_a = mem_repo_a.get_by_id(memory_id=mem_id, user_id=user_a.user_id)
        emb_before = rec_a.embedding if rec_a else None
        print(
            "CHECK_3_PERSISTED_1536_DIM:",
            "PASS" if (rec_a and emb_before and len(emb_before) == 1536) else f"FAIL (dim={len(emb_before) if emb_before else 0})",
        )

        # 4. User A retrieves memory via GET /api/v1/memories/{id}
        r_get = api.get(f"/api/v1/memories/{mem_id}", headers=headers_a)
        print("CHECK_4_GET_MEMORY:", "PASS" if (r_get.status_code == 200 and r_get.json()["id"] == str(mem_id)) else f"FAIL ({r_get.status_code})")

        # 5. User A lists active memories
        r_list = api.get("/api/v1/memories?active_only=true", headers=headers_a)
        listed_ids = [item["id"] for item in r_list.json().get("items", [])]
        print("CHECK_5_LIST_ACTIVE:", "PASS" if (r_list.status_code == 200 and str(mem_id) in listed_ids) else f"FAIL ({r_list.status_code})")

        # 6. User A updates memory content -> new embedding generated
        r_patch = api.patch(
            f"/api/v1/memories/{mem_id}",
            headers=headers_a,
            json={"content": "I am a robotics researcher focusing on battery thermal management."},
        )
        rec_after_patch = mem_repo_a.get_by_id(memory_id=mem_id, user_id=user_a.user_id)
        emb_after = rec_after_patch.embedding if rec_after_patch else None
        emb_changed = bool(emb_before and emb_after and len(emb_after) == 1536 and emb_before != emb_after)
        print("CHECK_6_UPDATE_NEW_EMBEDDING:", "PASS" if (r_patch.status_code == 200 and emb_changed) else f"FAIL (status={r_patch.status_code}, changed={emb_changed})")

        # 7. User A changes is_active to false
        r_deact = api.patch(f"/api/v1/memories/{mem_id}", headers=headers_a, json={"is_active": False})
        print("CHECK_7_DEACTIVATE:", "PASS" if (r_deact.status_code == 200 and r_deact.json()["is_active"] is False) else f"FAIL ({r_deact.status_code})")

        # 8. Inactive memory excluded from match_user_memories
        q_vec = embedder.embed_query("What is my research focus in robotics and battery thermal management?")
        inactive_matches = mem_repo_a.search_similar(
            user_id=user_a.user_id,
            query_embedding=q_vec,
            match_threshold=0.2,
            match_count=10,
        )
        excluded = all(m.memory_id != mem_id for m in inactive_matches)
        print("CHECK_8_INACTIVE_EXCLUDED_FROM_RPC:", "PASS" if excluded else f"FAIL (found inactive memory in {len(inactive_matches)} matches)")

        # 9. User B cannot GET, PATCH, or DELETE User A's memory (404)
        b_api_codes = [
            api.get(f"/api/v1/memories/{mem_id}", headers=headers_b).status_code,
            api.patch(f"/api/v1/memories/{mem_id}", headers=headers_b, json={"importance": 1}).status_code,
            api.delete(f"/api/v1/memories/{mem_id}", headers=headers_b).status_code,
        ]
        print("CHECK_9_USER_B_API_404:", "PASS" if b_api_codes == [404, 404, 404] else f"FAIL ({b_api_codes})")

        # 10. User B's direct table query cannot retrieve User A's memory
        b_raw = client_b.table("user_memories").select("*").eq("id", str(mem_id)).execute().data
        print("CHECK_10_USER_B_DIRECT_TABLE_EMPTY:", "PASS" if not b_raw else f"FAIL (rows={len(b_raw)})")

        # Reactivate temporarily to prove Checks 11 & 12 against an ACTIVE memory
        api.patch(f"/api/v1/memories/{mem_id}", headers=headers_a, json={"is_active": True})

        # 11. User B's match_user_memories RPC cannot retrieve User A's active memory
        b_matches = mem_repo_b.search_similar(
            user_id=user_b.user_id,
            query_embedding=q_vec,
            match_threshold=0.1,
            match_count=10,
        )
        print("CHECK_11_USER_B_RPC_NO_LEAK:", "PASS" if all(m.memory_id != mem_id for m in b_matches) else "FAIL")

        # 12. Passing User A's ID as filter_user_id from User B is rejected
        cross_user_rejected = False
        try:
            mem_repo_b.search_similar(
                user_id=user_a.user_id,
                query_embedding=q_vec,
                match_threshold=0.1,
                match_count=5,
            )
        except DatabaseError as exc:
            if "Access denied" in str(exc.details) or "cannot query another user" in str(exc.details):
                cross_user_rejected = True
        print("CHECK_12_CROSS_USER_FILTER_REJECTED:", "PASS" if cross_user_rejected else "FAIL")

        # 13. User A reactivated and deletes own memory
        r_del = api.delete(f"/api/v1/memories/{mem_id}", headers=headers_a)
        after_del = mem_repo_a.get_by_id(memory_id=mem_id, user_id=user_a.user_id)
        del_ok = r_del.status_code == 200 and r_del.json().get("deleted") is True and after_del is None
        print("CHECK_13_REACTIVATE_AND_DELETE:", "PASS" if del_ok else "FAIL")
        if del_ok:
            mem_id = None

        # 14. Deleting a memory does not affect document_chunks
        chunks_after = chunk_repo_a.list_by_source(source_id=src_a.id, user_id=user_a.user_id)
        print("CHECK_14_CHUNKS_UNAFFECTED:", "PASS" if len(chunks_after) == 1 else f"FAIL (chunks={len(chunks_after)})")

    finally:
        # 17. Clean up all temporary records using owning authenticated user
        if mem_id is not None:
            mem_repo_a.delete(memory_id=mem_id, user_id=user_a.user_id)
        if src_a is not None:
            src_repo_a.delete(source_id=src_a.id, user_id=user_a.user_id)
        rem_chunks = chunk_repo_a.list_by_source(source_id=src_a.id, user_id=user_a.user_id) if src_a else []
        print("CHECK_17_CLEANUP:", "PASS" if len(rem_chunks) == 0 else f"FAIL (rem_chunks={len(rem_chunks)})")


if __name__ == "__main__":
    main()
