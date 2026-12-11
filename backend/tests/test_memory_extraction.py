"""Tests for Phase 6C: Automatic Personal Memory Extraction & Reconciliation."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4

from google.genai import errors as genai_errors

from app.core.config import Settings
from app.core.exceptions import DatabaseError
from app.models.database import (
    ChunkSearchResult,
    ConversationRecord,
    MemorySearchResult,
    MessageRecord,
    SourceRecord,
)
from app.services.gemini_service import GeminiAnswerService
from app.services.memory_extraction_service import (
    EXTRACTION_SYSTEM_INSTRUCTION,
    MemoryExtractionService,
    contains_sensitive_secret,
)
from app.services.rag_service import RAGService, _idempotency_cache


def _make_memory_match(
    user_id: UUID,
    content: str,
    *,
    memory_type: str = "profile_fact",
    similarity: float = 0.82,
) -> MemorySearchResult:
    now = datetime.now(timezone.utc)
    return MemorySearchResult(
        memory_id=uuid4(),
        user_id=user_id,
        memory_type=memory_type,
        content=content,
        importance=4,
        source_conversation_id=None,
        is_active=True,
        created_at=now,
        updated_at=now,
        similarity=similarity,
    )


def test_durable_preferences_and_project_facts_extracted() -> None:
    user_id = uuid4()
    conv_id = uuid4()

    embedder = MagicMock()
    embedder.embed_documents.side_effect = lambda texts: [[0.01] * 1536 for _ in texts]

    memory_repo = MagicMock()
    memory_repo.search_similar.return_value = []

    genai_client = MagicMock()
    genai_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "memories": [
                    {
                        "memory_type": "preference",
                        "content": "User prefers concise bullet-point summaries.",
                        "importance": 4,
                    },
                    {
                        "memory_type": "research_goal",
                        "content": "User is building a healthcare RAG capstone project.",
                        "importance": 5,
                    },
                ]
            }
        )
    )

    svc = MemoryExtractionService(
        embedder=embedder,
        memory_repo=memory_repo,
        client=genai_client,
    )
    count = svc.extract_and_store(
        user_id=user_id,
        user_message="I am building a healthcare RAG capstone project and always prefer concise bullet-point summaries. What does this paper say?",
        conversation_id=conv_id,
    )
    assert count == 2
    assert memory_repo.create.call_count == 2
    embedder.embed_documents.assert_called_once()
    assert memory_repo.create.call_args_list[0].kwargs["source_conversation_id"] == conv_id


def test_temporary_questions_quoted_content_and_secrets_rejected() -> None:
    user_id = uuid4()
    embedder = MagicMock()
    memory_repo = MagicMock()
    genai_client = MagicMock()

    svc = MemoryExtractionService(
        embedder=embedder,
        memory_repo=memory_repo,
        client=genai_client,
    )

    # 1. Pure quoted webpage block rejected pre-Gemini
    assert (
        svc.extract_and_store(
            user_id=user_id,
            user_message="> According to the article, pgvector uses HNSW indexes.\n> Cosine distance is supported.",
        )
        == 0
    )
    genai_client.models.generate_content.assert_not_called()

    # 2. Secrets rejected pre-Gemini
    assert contains_sensitive_secret("My key is sk-proj-abcdefghijklmnopqrstuvwxyz123456")
    assert (
        svc.extract_and_store(
            user_id=user_id,
            user_message="Remember my GEMINI_API_KEY=AIzaSyDummySecretValue1234567890",
        )
        == 0
    )
    genai_client.models.generate_content.assert_not_called()

    # 3. Temporary question returns empty list from Gemini
    genai_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps({"memories": []})
    )
    assert (
        svc.extract_and_store(
            user_id=user_id,
            user_message="What is the main finding in section 2?",
        )
        == 0
    )
    memory_repo.create.assert_not_called()


def test_duplicate_memories_skipped_and_contradictions_superseded() -> None:
    user_id = uuid4()
    embedder = MagicMock()
    embedder.embed_documents.side_effect = lambda texts: [[0.01] * 1536 for _ in texts]

    # Case A: Duplicate (>= 0.92 similarity) -> skipped without calling reconciliation or create
    memory_repo_dup = MagicMock()
    memory_repo_dup.search_similar.return_value = [
        _make_memory_match(user_id, "User prefers bullet points.", similarity=0.95)
    ]
    genai_dup = MagicMock()
    genai_dup.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "memories": [
                    {
                        "memory_type": "preference",
                        "content": "User prefers concise bullet points.",
                        "importance": 4,
                    }
                ]
            }
        )
    )
    svc_dup = MemoryExtractionService(
        embedder=embedder, memory_repo=memory_repo_dup, client=genai_dup
    )
    assert svc_dup.extract_and_store(user_id=user_id, user_message="Always use bullet points.") == 0
    assert genai_dup.models.generate_content.call_count == 1  # No reconciliation call
    memory_repo_dup.create.assert_not_called()

    # Case B: Contradiction (0.72 <= sim < 0.92) -> reconciliation SUPERSEDE deactivates old & stores new
    old_match = _make_memory_match(user_id, "User is an undergraduate student.", similarity=0.83)
    memory_repo_contra = MagicMock()
    memory_repo_contra.search_similar.return_value = [old_match]
    genai_contra = MagicMock()
    genai_contra.models.generate_content.side_effect = [
        SimpleNamespace(
            text=json.dumps(
                {
                    "memories": [
                        {
                            "memory_type": "profile_fact",
                            "content": "User is now a PhD researcher.",
                            "importance": 5,
                        }
                    ]
                }
            )
        ),
        SimpleNamespace(
            text=json.dumps(
                {
                    "action": "SUPERSEDE",
                    "superseded_ids": [str(old_match.memory_id)],
                }
            )
        ),
    ]
    svc_contra = MemoryExtractionService(
        embedder=embedder, memory_repo=memory_repo_contra, client=genai_contra
    )
    stored = svc_contra.extract_and_store(
        user_id=user_id, user_message="I just started as a PhD researcher."
    )
    assert stored == 1
    memory_repo_contra.update.assert_called_once_with(
        memory_id=old_match.memory_id,
        user_id=user_id,
        is_active=False,
    )
    memory_repo_contra.create.assert_called_once()


def test_extraction_failure_does_not_break_chat_or_lose_messages() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    now = datetime.now(timezone.utc)

    source = SourceRecord(
        id=uuid4(),
        user_id=user_id,
        url="https://example.org/doc",
        title="Example",
        domain="example.org",
        content_hash="h",
        status="completed",
        error_message=None,
        created_at=now,
        updated_at=now,
    )
    chunk = ChunkSearchResult(
        chunk_id=uuid4(),
        source_id=source.id,
        user_id=user_id,
        chunk_index=0,
        content="Grounded evidence.",
        token_count=4,
        metadata={},
        source_url="https://example.org/doc",
        source_title="Example",
        source_domain="example.org",
        similarity=0.9,
    )

    source_repo = MagicMock()
    source_repo.list_by_user.return_value = [source]
    chunk_repo = MagicMock()
    chunk_repo.search_similar.return_value = [chunk]

    conv_repo = MagicMock()
    conv_repo.get_by_id.return_value = ConversationRecord(
        id=conv_id, user_id=user_id, title="Session", created_at=now, updated_at=now
    )
    msg_repo = MagicMock()
    msg_repo.list_recent_by_conversation.return_value = []
    msg_repo.create.side_effect = [
        MessageRecord(
            id=uuid4(),
            conversation_id=conv_id,
            user_id=user_id,
            role="user",
            content="I am a PhD student. What does the doc say?",
            citations=[],
            created_at=now,
        ),
        MessageRecord(
            id=uuid4(),
            conversation_id=conv_id,
            user_id=user_id,
            role="assistant",
            content="Grounded answer.",
            citations=[],
            created_at=now,
        ),
    ]

    embedder = MagicMock()
    embedder.embed_query.return_value = [0.01] * 1536

    rag_genai = MagicMock()
    rag_genai.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "answer": "Grounded answer.",
                "insufficient_context": False,
                "cited_chunk_indices": [0],
            }
        )
    )
    answer_svc = GeminiAnswerService(client=rag_genai, max_retries=0, retry_base_delay=0.0)

    # Failing extraction Gemini client (429 rate limit)
    failing_extract_client = MagicMock()
    failing_extract_client.models.generate_content.side_effect = genai_errors.APIError(
        429, {"error": {"message": "Rate limit"}}
    )
    extractor = MemoryExtractionService(
        embedder=embedder,
        memory_repo=MagicMock(),
        client=failing_extract_client,
    )

    rag = RAGService(
        source_repo=source_repo,
        chunk_repo=chunk_repo,
        embedder=embedder,
        answer_service=answer_svc,
        conversation_repo=conv_repo,
        message_repo=msg_repo,
        memory_extractor=extractor,
    )

    # Conversational ask succeeds and persists both messages despite extraction 429
    resp = rag.ask(
        user_id=user_id,
        question="I am a PhD student. What does the doc say?",
        conversation_id=conv_id,
    )
    assert resp.answer == "Grounded answer."
    assert resp.memories_extracted == 0
    assert msg_repo.create.call_count == 2

    # Stateless ask (conversation_id=None) does NOT invoke extraction
    failing_extract_client.models.generate_content.reset_mock()
    stateless_resp = rag.ask(user_id=user_id, question="I am a PhD student. What does the doc say?")
    assert stateless_resp.memories_extracted == 0
    failing_extract_client.models.generate_content.assert_not_called()


def test_audit_disabled_flag_sensitive_pii_invalid_superseded_and_insert_failure() -> None:
    user_id = uuid4()
    embedder = MagicMock()
    embedder.embed_documents.side_effect = lambda texts: [[0.01] * 1536 for _ in texts]
    memory_repo = MagicMock()
    genai_client = MagicMock()

    # 1. MEMORY_EXTRACTION_ENABLED=false disables Gemini and embedding calls
    disabled_svc = MemoryExtractionService(
        embedder=embedder,
        memory_repo=memory_repo,
        enabled=False,
        client=genai_client,
    )
    assert disabled_svc.extract_and_store(user_id=user_id, user_message="I prefer bullet points.") == 0
    genai_client.models.generate_content.assert_not_called()
    embedder.embed_documents.assert_not_called()

    rag_disabled = RAGService.from_settings(
        source_repo=MagicMock(),
        chunk_repo=MagicMock(),
        settings=Settings(memory_extraction_enabled=False),
        memory_repo=memory_repo,
    )
    assert rag_disabled._memory_extractor is None

    # 2. Sensitive PII (SSN, card, health/religion/politics prompt rules) rejected
    assert contains_sensitive_secret("My SSN is 123-45-6789")
    assert contains_sensitive_secret("Card 4111-2222-3333-4444")
    assert "health/medical" in EXTRACTION_SYSTEM_INSTRUCTION.lower()
    assert "religion" in EXTRACTION_SYSTEM_INSTRUCTION.lower()
    assert "political beliefs" in EXTRACTION_SYSTEM_INSTRUCTION.lower()
    assert disabled_svc._enabled is False

    # 3. Invalid/unowned superseded_ids from reconciliation are ignored
    valid_old = _make_memory_match(user_id, "Old fact", similarity=0.81)
    unowned_random_id = uuid4()
    memory_repo.search_similar.return_value = [valid_old]
    genai_client.models.generate_content.side_effect = [
        SimpleNamespace(
            text=json.dumps(
                {
                    "memories": [
                        {
                            "memory_type": "profile_fact",
                            "content": "Updated fact",
                            "importance": 4,
                        }
                    ]
                }
            )
        ),
        SimpleNamespace(
            text=json.dumps(
                {
                    "action": "SUPERSEDE",
                    "superseded_ids": [str(unowned_random_id)],
                }
            )
        ),
    ]
    svc = MemoryExtractionService(
        embedder=embedder, memory_repo=memory_repo, client=genai_client
    )
    assert svc.extract_and_store(user_id=user_id, user_message="Updated fact.") == 1
    memory_repo.update.assert_not_called()  # unowned_random_id was NOT deactivated

    # 4. If create() fails after SUPERSEDE, old memory is NOT deactivated
    memory_repo.reset_mock()
    memory_repo.search_similar.return_value = [valid_old]
    memory_repo.create.side_effect = DatabaseError("insert failed")
    genai_client.models.generate_content.side_effect = [
        SimpleNamespace(
            text=json.dumps(
                {
                    "memories": [
                        {
                            "memory_type": "profile_fact",
                            "content": "New fact",
                            "importance": 4,
                        }
                    ]
                }
            )
        ),
        SimpleNamespace(
            text=json.dumps(
                {
                    "action": "SUPERSEDE",
                    "superseded_ids": [str(valid_old.memory_id)],
                }
            )
        ),
    ]
    assert svc.extract_and_store(user_id=user_id, user_message="New fact.") == 0
    memory_repo.update.assert_not_called()

    # 5. Reconciliation API failure returns 0 cleanly without propagating
    memory_repo.reset_mock()
    memory_repo.create.side_effect = None
    memory_repo.search_similar.return_value = [valid_old]
    genai_client.models.generate_content.side_effect = [
        SimpleNamespace(
            text=json.dumps(
                {
                    "memories": [
                        {
                            "memory_type": "profile_fact",
                            "content": "Another fact",
                            "importance": 3,
                        }
                    ]
                }
            )
        ),
        genai_errors.APIError(503, {"error": {"message": "Unavailable"}}),
    ]
    assert svc.extract_and_store(user_id=user_id, user_message="Another fact.") == 0


def test_audit_idempotency_replay_does_not_reextract_memories() -> None:
    _idempotency_cache.clear()
    user_id = uuid4()
    conv_id = uuid4()
    now = datetime.now(timezone.utc)

    source = SourceRecord(
        id=uuid4(),
        user_id=user_id,
        url="https://example.org/doc",
        title="Doc",
        domain="example.org",
        content_hash="h",
        status="completed",
        error_message=None,
        created_at=now,
        updated_at=now,
    )
    chunk = ChunkSearchResult(
        chunk_id=uuid4(),
        source_id=source.id,
        user_id=user_id,
        chunk_index=0,
        content="Evidence.",
        token_count=2,
        metadata={},
        source_url="https://example.org/doc",
        source_title="Doc",
        source_domain="example.org",
        similarity=0.9,
    )
    source_repo = MagicMock()
    source_repo.list_by_user.return_value = [source]
    chunk_repo = MagicMock()
    chunk_repo.search_similar.return_value = [chunk]
    conv_repo = MagicMock()
    conv_repo.get_by_id.return_value = ConversationRecord(
        id=conv_id, user_id=user_id, title="S", created_at=now, updated_at=now
    )
    msg_repo = MagicMock()
    msg_repo.list_recent_by_conversation.return_value = []
    msg_repo.create.side_effect = [
        MessageRecord(
            id=uuid4(),
            conversation_id=conv_id,
            user_id=user_id,
            role="user",
            content="I prefer bullet points.",
            citations=[],
            created_at=now,
        ),
        MessageRecord(
            id=uuid4(),
            conversation_id=conv_id,
            user_id=user_id,
            role="assistant",
            content="Answer.",
            citations=[],
            created_at=now,
        ),
    ]

    embedder = MagicMock()
    embedder.embed_query.return_value = [0.01] * 1536
    rag_genai = MagicMock()
    rag_genai.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {"answer": "Answer.", "insufficient_context": False, "cited_chunk_indices": [0]}
        )
    )
    extractor = MagicMock()
    extractor.extract_and_store.return_value = 1

    rag = RAGService(
        source_repo=source_repo,
        chunk_repo=chunk_repo,
        embedder=embedder,
        answer_service=GeminiAnswerService(client=rag_genai, max_retries=0, retry_base_delay=0.0),
        conversation_repo=conv_repo,
        message_repo=msg_repo,
        memory_extractor=extractor,
    )
    r1 = rag.ask(
        user_id=user_id,
        question="I prefer bullet points.",
        conversation_id=conv_id,
        idempotency_key="idem-6c-1",
    )
    r2 = rag.ask(
        user_id=user_id,
        question="I prefer bullet points.",
        conversation_id=conv_id,
        idempotency_key="idem-6c-1",
    )
    assert r1.memories_extracted == 1
    assert r2.memories_extracted == 1
    extractor.extract_and_store.assert_called_once()
    _idempotency_cache.clear()
