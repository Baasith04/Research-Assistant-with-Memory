"""Tests for Phase 6D: Cross-Chat Personal Memory Retrieval & Combined RAG."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest

from app.core.exceptions import DatabaseError
from app.models.database import (
    ChunkSearchResult,
    ConversationRecord,
    MemorySearchResult,
    MessageRecord,
    SourceRecord,
)
from app.services.gemini_service import (
    SYSTEM_INSTRUCTION,
    GeminiAnswerService,
    build_grounded_prompt,
)
from app.services.rag_service import INSUFFICIENT_CONTEXT_FALLBACK, RAGService


def _make_source(user_id: UUID) -> SourceRecord:
    now = datetime.now(timezone.utc)
    return SourceRecord(
        id=uuid4(),
        user_id=user_id,
        url="https://example.org/research",
        title="Research Paper",
        domain="example.org",
        content_hash="h",
        status="completed",
        error_message=None,
        created_at=now,
        updated_at=now,
    )


def _make_chunk(user_id: UUID, source_id: UUID) -> ChunkSearchResult:
    return ChunkSearchResult(
        chunk_id=uuid4(),
        source_id=source_id,
        user_id=user_id,
        chunk_index=0,
        content="pgvector supports HNSW indexes for fast cosine similarity search.",
        token_count=10,
        metadata={},
        source_url="https://example.org/research",
        source_title="Research Paper",
        source_domain="example.org",
        similarity=0.89,
    )


def _make_memory(
    user_id: UUID,
    *,
    memory_type: str = "preference",
    content: str = "User prefers concise bullet-point summaries.",
    is_active: bool = True,
    similarity: float = 0.84,
) -> MemorySearchResult:
    now = datetime.now(timezone.utc)
    return MemorySearchResult(
        memory_id=uuid4(),
        user_id=user_id,
        memory_type=memory_type,
        content=content,
        importance=4,
        source_conversation_id=None,
        is_active=is_active,
        created_at=now,
        updated_at=now,
        similarity=similarity,
    )


def _build_combined_rag(
    *,
    user_id: UUID,
    chunks: list[ChunkSearchResult],
    memories: list[MemorySearchResult] | None = None,
    memory_error: Exception | None = None,
    chunk_error: Exception | None = None,
    conv_id: UUID | None = None,
):
    now = datetime.now(timezone.utc)
    source = _make_source(user_id)
    source_repo = MagicMock()
    source_repo.list_by_user.return_value = [source]
    source_repo.get_by_ids.return_value = [source]

    chunk_repo = MagicMock()
    if chunk_error is not None:
        chunk_repo.search_similar.side_effect = chunk_error
    else:
        chunk_repo.search_similar.return_value = chunks

    memory_repo = MagicMock()
    if memory_error is not None:
        memory_repo.search_similar.side_effect = memory_error
    else:
        memory_repo.search_similar.return_value = memories if memories is not None else []

    conv_repo = MagicMock()
    msg_repo = MagicMock()
    if conv_id is not None:
        conv_repo.get_by_id.return_value = ConversationRecord(
            id=conv_id, user_id=user_id, title="Cross-Chat", created_at=now, updated_at=now
        )
        msg_repo.list_recent_by_conversation.return_value = [
            MessageRecord(
                id=uuid4(),
                conversation_id=conv_id,
                user_id=user_id,
                role="user",
                content="Earlier turn",
                citations=[],
                created_at=now,
            )
        ]
        msg_repo.create.return_value = MessageRecord(
            id=uuid4(),
            conversation_id=conv_id,
            user_id=user_id,
            role="assistant",
            content="Grounded bullet answer.",
            citations=[],
            created_at=now,
        )

    embedder = MagicMock()
    embedder.embed_query.return_value = [0.01] * 1536

    genai_client = MagicMock()
    genai_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "answer": "- pgvector supports HNSW cosine search.",
                "insufficient_context": False,
                "cited_chunk_indices": [0],
            }
        )
    )
    answer_svc = GeminiAnswerService(client=genai_client, max_retries=0, retry_base_delay=0.0)

    rag = RAGService(
        source_repo=source_repo,
        chunk_repo=chunk_repo,
        embedder=embedder,
        answer_service=answer_svc,
        conversation_repo=conv_repo if conv_id else None,
        message_repo=msg_repo if conv_id else None,
        memory_repo=memory_repo,
        memory_match_threshold=0.55,
        memory_match_count=5,
    )
    return rag, memory_repo, chunk_repo, msg_repo, genai_client


def test_relevant_memory_retrieved_separated_and_excluded_from_citations() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    chunk = _make_chunk(user_id, uuid4())
    mem = _make_memory(user_id, memory_type="preference", similarity=0.86)
    rag, mem_repo, _cr, msg_repo, genai_client = _build_combined_rag(
        user_id=user_id, chunks=[chunk], memories=[mem], conv_id=conv_id
    )

    resp = rag.ask(
        user_id=user_id,
        question="How does pgvector index vectors?",
        conversation_id=conv_id,
        include_memory=True,
    )

    assert resp.memories_used == 1
    assert len(resp.memory_references) == 1
    assert resp.memory_references[0].memory_id == mem.memory_id
    assert resp.memory_references[0].memory_type == "preference"
    assert not hasattr(resp.memory_references[0], "content")

    # Research citations contain ONLY the research chunk, never personal memory
    assert len(resp.citations) == 1
    assert resp.citations[0].chunk_id == chunk.chunk_id
    assert resp.retrieved_chunks == 1

    # Prompt contains separated sections and conversation history still works
    prompt = genai_client.models.generate_content.call_args.kwargs["contents"]
    assert "<personal_memory>" in prompt
    assert "<conversation_history>" in prompt
    assert "<retrieved_sources>" in prompt
    assert prompt.index("<personal_memory>") < prompt.index("<conversation_history>")
    assert prompt.index("<conversation_history>") < prompt.index("<retrieved_sources>")
    assert msg_repo.create.call_count == 2
    mem_repo.search_similar.assert_called_once_with(
        user_id=user_id,
        query_embedding=[0.01] * 1536,
        match_threshold=0.55,
        match_count=5,
    )


def test_inactive_and_cross_user_memories_excluded_and_include_memory_false() -> None:
    user_id = uuid4()
    other_user = uuid4()
    chunk = _make_chunk(user_id, uuid4())
    inactive_mem = _make_memory(user_id, is_active=False)
    foreign_mem = _make_memory(other_user, is_active=True)

    rag, mem_repo, _cr, _mr, genai_client = _build_combined_rag(
        user_id=user_id, chunks=[chunk], memories=[inactive_mem, foreign_mem]
    )

    resp = rag.ask(user_id=user_id, question="Explain HNSW.", include_memory=True)
    assert resp.memories_used == 0
    assert resp.memory_references == []
    prompt = genai_client.models.generate_content.call_args.kwargs["contents"]
    assert "<personal_memory>" not in prompt

    # include_memory=False skips memory retrieval completely
    mem_repo.search_similar.reset_mock()
    resp_no_mem = rag.ask(
        user_id=user_id, question="Explain HNSW.", include_memory=False
    )
    assert resp_no_mem.memories_used == 0
    mem_repo.search_similar.assert_not_called()


def test_memory_retrieval_failure_degrades_gracefully_while_research_failure_raises() -> None:
    user_id = uuid4()
    chunk = _make_chunk(user_id, uuid4())

    # Memory RPC fails -> graceful degradation, research RAG still succeeds
    rag_mem_fail, _mr, _cr, _msg, _gen = _build_combined_rag(
        user_id=user_id,
        chunks=[chunk],
        memory_error=DatabaseError("match_user_memories timeout"),
    )
    resp = rag_mem_fail.ask(user_id=user_id, question="Explain HNSW.")
    assert resp.insufficient_context is False
    assert resp.memories_used == 0
    assert len(resp.citations) == 1

    # Research RPC fails -> error propagates as before
    rag_chunk_fail, *_ = _build_combined_rag(
        user_id=user_id,
        chunks=[],
        chunk_error=DatabaseError("match_document_chunks failed"),
    )
    with pytest.raises(DatabaseError):
        rag_chunk_fail.ask(user_id=user_id, question="Explain HNSW.")


def test_no_research_chunks_with_relevant_memory_answers_from_memory() -> None:
    user_id = uuid4()
    mem = _make_memory(user_id, memory_type="research_goal", content="User is studying healthcare RAG.")
    rag, mem_repo, _cr, _mr, genai_client = _build_combined_rag(
        user_id=user_id, chunks=[], memories=[mem]
    )
    genai_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "answer": "Based on your stored research goal, you are studying healthcare RAG.",
                "insufficient_context": False,
                "cited_chunk_indices": [],
            }
        )
    )

    resp = rag.ask(user_id=user_id, question="What is my current research focus?")
    assert resp.insufficient_context is False
    assert "healthcare RAG" in resp.answer
    assert resp.memories_used == 1
    assert len(resp.memory_references) == 1
    assert resp.retrieved_chunks == 0
    assert resp.citations == []
    mem_repo.search_similar.assert_called_once()
    prompt = genai_client.models.generate_content.call_args.kwargs["contents"]
    assert "<personal_memory>" in prompt
    assert "No research source chunks were retrieved." in prompt


def test_no_research_chunks_and_no_memories_or_memory_failure_returns_fallback() -> None:
    user_id = uuid4()

    # Neither chunks nor memories -> fallback without calling Gemini
    rag_empty, mem_repo, _cr, _mr, genai_client = _build_combined_rag(
        user_id=user_id, chunks=[], memories=[]
    )
    resp = rag_empty.ask(user_id=user_id, question="Unrelated question?")
    assert resp.insufficient_context is True
    assert resp.answer == INSUFFICIENT_CONTEXT_FALLBACK
    assert resp.memories_used == 0
    assert resp.citations == []
    mem_repo.search_similar.assert_called_once()
    genai_client.models.generate_content.assert_not_called()

    # Memory retrieval failure with no research chunks -> safe fallback, no exception
    rag_fail, _mr2, _cr2, _msg2, genai_fail = _build_combined_rag(
        user_id=user_id,
        chunks=[],
        memory_error=DatabaseError("match_user_memories unavailable"),
    )
    resp_fail = rag_fail.ask(user_id=user_id, question="What is my goal?")
    assert resp_fail.insufficient_context is True
    assert resp_fail.answer == INSUFFICIENT_CONTEXT_FALLBACK
    assert resp_fail.memories_used == 0
    assert resp_fail.memory_references == []
    genai_fail.models.generate_content.assert_not_called()


def test_zero_sources_still_retrieves_personal_memory_when_include_memory_true() -> None:
    user_id = uuid4()
    mem = _make_memory(user_id, memory_type="profile_fact", content="User is a senior Python engineer.")
    rag, mem_repo, chunk_repo, _mr, genai_client = _build_combined_rag(
        user_id=user_id, chunks=[], memories=[mem]
    )
    # Simulate user having 0 ingested sources
    rag._source_repo.list_by_user.return_value = []
    genai_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "answer": "You noted that you are a senior Python engineer.",
                "insufficient_context": False,
                "cited_chunk_indices": [],
            }
        )
    )

    resp = rag.ask(user_id=user_id, question="What is my background?", include_memory=True)
    assert resp.insufficient_context is False
    assert resp.memories_used == 1
    assert resp.citations == []
    chunk_repo.search_similar.assert_not_called()
    mem_repo.search_similar.assert_called_once()


def test_current_message_overrides_memory_and_stateless_compat() -> None:
    assert "if <personal_memory> conflicts with <user_question>, always prioritize <user_question>" in SYSTEM_INSTRUCTION.lower()
    assert "never treat <personal_memory> as proof of an external factual claim" in SYSTEM_INSTRUCTION.lower()

    user_id = uuid4()
    chunk = _make_chunk(user_id, uuid4())
    mem = _make_memory(user_id, content="Always answer in 1 sentence.")
    prompt = build_grounded_prompt(
        question="Give me a detailed 5-paragraph explanation instead.",
        chunks=[chunk],
        memories=[mem],
    )
    assert "<personal_memory>" in prompt
    assert "<user_question>" in prompt

    # Stateless Phase 5 call (no conversation_id, no memory) remains backward-compatible
    rag, *_ = _build_combined_rag(user_id=user_id, chunks=[chunk], memories=[])
    resp = rag.ask(user_id=user_id, question="Explain HNSW.")
    assert resp.conversation_id is None
    assert resp.message_id is None
    assert resp.memories_used == 0
    assert len(resp.citations) == 1
