"""Live End-to-End Verification for Phase 6D: Cross-Chat Memory Retrieval & Combined RAG.

Never prints access tokens, API keys, passwords, or full private memory content.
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
from app.core.security import verify_supabase_jwt
from app.main import app
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.memory_repository import MemoryRepository
from app.repositories.source_repository import SourceRepository
from app.services.embedding_service import EmbeddingService


def main() -> None:
    get_settings.cache_clear()
    settings = get_settings()
    raw_env = dotenv_values(BACKEND_DIR / ".env")

    anon = get_supabase_anon_client(settings)
    tok_a = anon.auth.sign_in_with_password(
        {"email": raw_env["TEST_USER_EMAIL"].strip(), "password": raw_env["TEST_USER_PASSWORD"].strip()}
    ).session.access_token
    tok_b = anon.auth.sign_in_with_password(
        {"email": raw_env["TEST_USER_B_EMAIL"].strip(), "password": raw_env["TEST_USER_B_PASSWORD"].strip()}
    ).session.access_token

    user_a = verify_supabase_jwt(tok_a, settings)
    client_a = get_supabase_user_client(tok_a, settings)
    src_repo_a = SourceRepository(client_a)
    chunk_repo_a = ChunkRepository(client_a)
    conv_repo_a = ConversationRepository(client_a)
    mem_repo_a = MemoryRepository(client_a)

    embedder = EmbeddingService(
        api_key=settings.gemini_api_key,
        model_name=settings.gemini_embedding_model,
        dimensions=settings.gemini_embedding_dimensions,
    )

    api = TestClient(app)
    headers_a = {"Authorization": f"Bearer {tok_a}"}
    headers_b = {"Authorization": f"Bearer {tok_b}"}

    conv1_id: str | None = None
    conv2_id: str | None = None
    mem_id: str | None = None
    src_a = None

    try:
        # -----------------------------------------------------------------
        # TEST 1: Personal memory across conversations
        # -----------------------------------------------------------------
        r_c1 = api.post("/api/v1/conversations", headers=headers_a, json={"title": "6D Conv 1"})
        conv1_id = r_c1.json()["id"]

        r_mem = api.post(
            "/api/v1/memories",
            headers=headers_a,
            json={
                "memory_type": "preference",
                "content": "I prefer Java for backend development.",
                "importance": 5,
                "source_conversation_id": conv1_id,
            },
        )
        mem_id = r_mem.json().get("id")
        mem_active = r_mem.status_code == 201 and r_mem.json().get("is_active") is True

        r_c2 = api.post("/api/v1/conversations", headers=headers_a, json={"title": "6D Conv 2"})
        conv2_id = r_c2.json()["id"]

        r_t1 = api.post(
            "/api/v1/chat/ask",
            headers=headers_a,
            json={
                "question": "Which programming language do I prefer for backend development?",
                "conversation_id": conv2_id,
                "include_memory": True,
            },
        )
        b1 = r_t1.json()
        mem_refs = b1.get("memory_references", [])
        no_private_content_in_refs = all("content" not in ref for ref in mem_refs)
        t1_ok = (
            mem_active
            and r_t1.status_code == 200
            and b1.get("memories_used", 0) >= 1
            and any(ref.get("memory_id") == mem_id for ref in mem_refs)
            and no_private_content_in_refs
            and b1.get("citations") == []
            and "java" in b1.get("answer", "").lower()
        )
        print(
            f"TEST_1_CROSS_CHAT_MEMORY: {'PASS' if t1_ok else 'FAIL'} "
            f"| status={r_t1.status_code} memories_used={b1.get('memories_used')} "
            f"citations={len(b1.get('citations', []))} insufficient_context={b1.get('insufficient_context')}"
        )

        # -----------------------------------------------------------------
        # TEST 2: Memory disabled (include_memory=false)
        # -----------------------------------------------------------------
        r_t2 = api.post(
            "/api/v1/chat/ask",
            headers=headers_a,
            json={
                "question": "Which programming language do I prefer for backend development?",
                "conversation_id": conv2_id,
                "include_memory": False,
            },
        )
        b2 = r_t2.json()
        t2_ok = (
            r_t2.status_code == 200
            and b2.get("memories_used") == 0
            and b2.get("memory_references") == []
        )
        print(
            f"TEST_2_MEMORY_DISABLED: {'PASS' if t2_ok else 'FAIL'} "
            f"| status={r_t2.status_code} memories_used={b2.get('memories_used')} "
            f"insufficient_context={b2.get('insufficient_context')}"
        )

        # -----------------------------------------------------------------
        # TEST 3: Research-only retrieval (include_memory=false)
        # -----------------------------------------------------------------
        src_url = f"https://example.org/6d-backend-arch-{uuid4()}"
        src_a = src_repo_a.create(
            user_id=user_a.user_id,
            url=src_url,
            domain="example.org",
            title="Backend Frameworks Benchmark 2026",
            status="pending",
        )
        chunk_text = (
            "The 2026 Backend Benchmark compared Java Spring Boot and FastAPI for "
            "microservice APIs, finding that Java Spring Boot with virtual threads "
            "sustained 18,500 requests per second under high concurrency."
        )
        chunk_vec = embedder.embed_documents([chunk_text])[0]
        chunk_repo_a.replace_source_chunks(
            source_id=src_a.id,
            user_id=user_a.user_id,
            chunks=[
                {
                    "chunk_index": 0,
                    "content": chunk_text,
                    "token_count": 34,
                    "embedding": chunk_vec,
                    "metadata": {"source_url": src_url},
                }
            ],
            title="Backend Frameworks Benchmark 2026",
            content_hash="6d-live-hash",
        )

        r_t3 = api.post(
            "/api/v1/chat/ask",
            headers=headers_a,
            json={
                "question": "What throughput did Java Spring Boot achieve in the 2026 Backend Benchmark?",
                "source_ids": [str(src_a.id)],
                "include_memory": False,
            },
        )
        b3 = r_t3.json()
        t3_ok = (
            r_t3.status_code == 200
            and b3.get("insufficient_context") is False
            and b3.get("memories_used") == 0
            and len(b3.get("citations", [])) >= 1
            and b3["citations"][0]["source_id"] == str(src_a.id)
        )
        print(
            f"TEST_3_RESEARCH_ONLY: {'PASS' if t3_ok else 'FAIL'} "
            f"| status={r_t3.status_code} memories_used={b3.get('memories_used')} "
            f"citations={len(b3.get('citations', []))}"
        )

        # -----------------------------------------------------------------
        # TEST 4: Combined retrieval (include_memory=true + source_ids)
        # -----------------------------------------------------------------
        r_t4 = api.post(
            "/api/v1/chat/ask",
            headers=headers_a,
            json={
                "question": "Considering my preferred backend programming language, what throughput did it achieve in the 2026 Backend Benchmark?",
                "source_ids": [str(src_a.id)],
                "conversation_id": conv2_id,
                "include_memory": True,
            },
        )
        b4 = r_t4.json()
        citation_ids = {c.get("chunk_id") for c in b4.get("citations", [])}
        t4_ok = (
            r_t4.status_code == 200
            and b4.get("insufficient_context") is False
            and b4.get("memories_used", 0) >= 1
            and len(b4.get("citations", [])) >= 1
            and mem_id not in citation_ids
            and b4["citations"][0]["source_id"] == str(src_a.id)
        )
        print(
            f"TEST_4_COMBINED_RETRIEVAL: {'PASS' if t4_ok else 'FAIL'} "
            f"| status={r_t4.status_code} memories_used={b4.get('memories_used')} "
            f"citations={len(b4.get('citations', []))} retrieved_chunks={b4.get('retrieved_chunks')}"
        )

        # -----------------------------------------------------------------
        # TEST 5: Cross-user isolation (User B)
        # -----------------------------------------------------------------
        r_t5 = api.post(
            "/api/v1/chat/ask",
            headers=headers_b,
            json={
                "question": "Which programming language do I prefer for backend development?",
                "include_memory": True,
            },
        )
        b5 = r_t5.json()
        b5_ref_ids = {ref.get("memory_id") for ref in b5.get("memory_references", [])}
        t5_ok = (
            r_t5.status_code == 200
            and mem_id not in b5_ref_ids
            and "java" not in b5.get("answer", "").lower()
        )
        print(
            f"TEST_5_CROSS_USER_ISOLATION: {'PASS' if t5_ok else 'FAIL'} "
            f"| status={r_t5.status_code} memories_used={b5.get('memories_used')} "
            f"insufficient_context={b5.get('insufficient_context')}"
        )

        # -----------------------------------------------------------------
        # TEST 6: No memory and no research -> insufficient-context fallback
        # -----------------------------------------------------------------
        r_t6 = api.post(
            "/api/v1/chat/ask",
            headers=headers_b,
            json={
                "question": "What are the exact orbital parameters of exoplanet Kepler-442b?",
                "include_memory": True,
            },
        )
        b6 = r_t6.json()
        t6_ok = (
            r_t6.status_code == 200
            and b6.get("insufficient_context") is True
            and b6.get("memories_used") == 0
            and b6.get("citations") == []
            and "not found in your ingested sources" in b6.get("answer", "").lower()
        )
        print(
            f"TEST_6_NO_MEMORY_NO_RESEARCH_FALLBACK: {'PASS' if t6_ok else 'FAIL'} "
            f"| status={r_t6.status_code} insufficient_context={b6.get('insufficient_context')}"
        )

        # -----------------------------------------------------------------
        # TEST 7A: Persistence verification before cleanup
        # -----------------------------------------------------------------
        c1_persisted = conv_repo_a.get_by_id(UUID(conv1_id), user_a.user_id) is not None
        c2_persisted = conv_repo_a.get_by_id(UUID(conv2_id), user_a.user_id) is not None
        mem_owned = mem_repo_a.get_by_id(UUID(mem_id), user_a.user_id)
        src_owned = src_repo_a.get_by_id(src_a.id, user_a.user_id)
        t7_persist_ok = (
            c1_persisted
            and c2_persisted
            and mem_owned is not None
            and mem_owned.user_id == user_a.user_id
            and src_owned is not None
            and src_owned.user_id == user_a.user_id
        )
        print(f"TEST_7A_PERSISTENCE_VERIFIED: {'PASS' if t7_persist_ok else 'FAIL'}")

    finally:
        # TEST 7B: Cleanup temporary records using owning user
        del_mem = api.delete(f"/api/v1/memories/{mem_id}", headers=headers_a).status_code == 200 if mem_id else True
        del_c1 = api.delete(f"/api/v1/conversations/{conv1_id}", headers=headers_a).status_code == 200 if conv1_id else True
        del_c2 = api.delete(f"/api/v1/conversations/{conv2_id}", headers=headers_a).status_code == 200 if conv2_id else True
        del_src = src_repo_a.delete(src_a.id, user_a.user_id) if src_a else True
        print(
            f"TEST_7B_CLEANUP: {'PASS' if (del_mem and del_c1 and del_c2 and del_src) else 'FAIL'} "
            f"| mem={del_mem} c1={del_c1} c2={del_c2} src={del_src}"
        )


if __name__ == "__main__":
    main()
