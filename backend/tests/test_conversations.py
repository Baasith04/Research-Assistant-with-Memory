"""Tests for Phase 6A: Persistent Conversations, History, Reliability, and /api/v1/conversations."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app.api.v1.chat import get_rag_service
from app.api.v1.conversations import get_conversation_service
from app.core.exceptions import NotFoundError
from app.core.security import AuthenticatedUser, get_current_user
from app.main import app
from app.models.database import (
    ChunkSearchResult,
    ConversationRecord,
    MessageRecord,
    SourceRecord,
)
from app.services.conversation_service import ConversationService
from app.services.gemini_service import (
    SYSTEM_INSTRUCTION,
    GeminiAnswerService,
    GenerationError,
    build_grounded_prompt,
)
from app.services.rag_service import RAGService, _idempotency_cache


def _make_conv(user_id: UUID, title: str = "Test Session") -> ConversationRecord:
    now = datetime.now(timezone.utc)
    return ConversationRecord(
        id=uuid4(),
        user_id=user_id,
        title=title,
        created_at=now,
        updated_at=now,
    )


def _make_source(user_id: UUID) -> SourceRecord:
    now = datetime.now(timezone.utc)
    return SourceRecord(
        id=uuid4(),
        user_id=user_id,
        url="https://example.org/doc",
        title="Example Doc",
        domain="example.org",
        content_hash="h1",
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
        content="Project Helios achieved a 42.5% reduction in battery degradation.",
        token_count=12,
        metadata={},
        source_url="https://example.org/doc",
        source_title="Example Doc",
        source_domain="example.org",
        similarity=0.90,
    )


class _InMemoryConversationStore:
    """In-memory fake for ConversationRepository + MessageRepository."""

    def __init__(self) -> None:
        self.conversations: dict[UUID, ConversationRecord] = {}
        self.messages: list[MessageRecord] = []

    def get_by_id(self, conversation_id: UUID, user_id: UUID):
        conv = self.conversations.get(conversation_id)
        if conv and conv.user_id == user_id:
            return conv
        return None

    def create_conv(self, user_id: UUID, title: str = "New Conversation") -> ConversationRecord:
        conv = _make_conv(user_id, title)
        self.conversations[conv.id] = conv
        return conv

    def touch(self, conversation_id: UUID, user_id: UUID):
        conv = self.get_by_id(conversation_id, user_id)
        if conv:
            updated = conv.model_copy(update={"updated_at": datetime.now(timezone.utc)})
            self.conversations[conversation_id] = updated
            return updated
        return None

    def create_msg(self, conversation_id: UUID, user_id: UUID, role: str, content: str, citations=None):
        msg = MessageRecord(
            id=uuid4(),
            conversation_id=conversation_id,
            user_id=user_id,
            role=role,
            content=content,
            citations=citations or [],
            created_at=datetime.now(timezone.utc),
        )
        self.messages.append(msg)
        return msg

    def list_recent(self, conversation_id: UUID, user_id: UUID, limit: int = 10):
        matching = [
            m for m in self.messages
            if m.conversation_id == conversation_id and m.user_id == user_id
        ]
        return matching[-limit:]


# ---------------------------------------------------------------------------
# 1. Conversation API Endpoints & User B Isolation
# ---------------------------------------------------------------------------


def test_conversation_endpoints_crud_and_isolation() -> None:
    client = TestClient(app)
    assert client.get("/api/v1/conversations").status_code == 401

    user_a = uuid4()
    user_b = uuid4()
    conv_a = _make_conv(user_a, "User A Research")
    msg_a = MessageRecord(
        id=uuid4(),
        conversation_id=conv_a.id,
        user_id=user_a,
        role="assistant",
        content="Grounded answer",
        citations=[
            {
                "chunk_id": str(uuid4()),
                "source_id": str(uuid4()),
                "source_title": "Example Doc",
                "source_url": "https://example.org/doc",
                "similarity": 0.9,
                "excerpt": "Excerpt",
            }
        ],
        created_at=datetime.now(timezone.utc),
    )

    conv_repo = MagicMock()
    msg_repo = MagicMock()
    conv_repo.create.side_effect = lambda *, user_id, title: conv_a
    conv_repo.list_by_user.side_effect = lambda *, user_id, limit, offset: (
        [conv_a] if user_id == user_a else []
    )
    conv_repo.get_by_id.side_effect = lambda *, conversation_id, user_id: (
        conv_a if (conversation_id == conv_a.id and user_id == user_a) else None
    )
    msg_repo.list_by_conversation.side_effect = lambda *, conversation_id, user_id, limit: (
        [msg_a] if (conversation_id == conv_a.id and user_id == user_a) else []
    )
    conv_repo.update_title.side_effect = lambda *, conversation_id, user_id, title: (
        conv_a.model_copy(update={"title": title})
        if (conversation_id == conv_a.id and user_id == user_a)
        else None
    )
    conv_repo.delete.side_effect = lambda *, conversation_id, user_id: (
        conversation_id == conv_a.id and user_id == user_a
    )

    service = ConversationService(conversation_repo=conv_repo, message_repo=msg_repo)
    app.dependency_overrides[get_conversation_service] = lambda: service

    try:
        # User A CRUD
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            user_id=user_a, access_token="tok-a"
        )
        r_create = client.post("/api/v1/conversations", json={"title": "User A Research"})
        assert r_create.status_code == 201
        assert r_create.json()["id"] == str(conv_a.id)

        r_list = client.get("/api/v1/conversations")
        assert r_list.status_code == 200
        assert len(r_list.json()["items"]) == 1

        r_detail = client.get(f"/api/v1/conversations/{conv_a.id}")
        assert r_detail.status_code == 200
        assert len(r_detail.json()["messages"]) == 1
        assert len(r_detail.json()["messages"][0]["citations"]) == 1

        r_patch = client.patch(
            f"/api/v1/conversations/{conv_a.id}", json={"title": "Renamed"}
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["title"] == "Renamed"

        # User B cannot read, update, or delete User A's conversation (404)
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            user_id=user_b, access_token="tok-b"
        )
        assert client.get(f"/api/v1/conversations/{conv_a.id}").status_code == 404
        assert (
            client.patch(
                f"/api/v1/conversations/{conv_a.id}", json={"title": "Hacked"}
            ).status_code
            == 404
        )
        assert client.delete(f"/api/v1/conversations/{conv_a.id}").status_code == 404

        # User A deletes own conversation
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            user_id=user_a, access_token="tok-a"
        )
        r_del = client.delete(f"/api/v1/conversations/{conv_a.id}")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True
    finally:
        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# 2. Stateless Preservation, Two-Turn Persistence, Failure & Idempotency
# ---------------------------------------------------------------------------


def _build_rag_with_store(user_id: UUID, store: _InMemoryConversationStore):
    source = _make_source(user_id)
    chunk = _make_chunk(user_id, source.id)

    source_repo = MagicMock()
    source_repo.list_by_user.return_value = [source]
    source_repo.get_by_ids.return_value = [source]

    chunk_repo = MagicMock()
    chunk_repo.search_similar.return_value = [chunk]

    conv_repo = MagicMock()
    conv_repo.get_by_id.side_effect = store.get_by_id
    conv_repo.touch.side_effect = store.touch

    msg_repo = MagicMock()
    msg_repo.create.side_effect = store.create_msg
    msg_repo.list_recent_by_conversation.side_effect = store.list_recent

    embedder = MagicMock()
    embedder.embed_query.return_value = [0.01] * 1536

    genai_client = MagicMock()
    genai_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "answer": "Project Helios achieved a 42.5% reduction.",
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
        conversation_repo=conv_repo,
        message_repo=msg_repo,
        history_limit=4,
    )
    return rag, conv_repo, msg_repo, genai_client


def test_stateless_phase5_behavior_preserved_when_conversation_id_omitted() -> None:
    user_id = uuid4()
    store = _InMemoryConversationStore()
    rag, conv_repo, msg_repo, _gen = _build_rag_with_store(user_id, store)

    resp = rag.ask(user_id=user_id, question="What is Project Helios?")
    assert resp.conversation_id is None
    assert resp.message_id is None
    assert len(store.messages) == 0
    conv_repo.get_by_id.assert_not_called()
    msg_repo.create.assert_not_called()


def test_two_turn_persistence_citations_and_history_grounding() -> None:
    user_id = uuid4()
    store = _InMemoryConversationStore()
    conv = store.create_conv(user_id, "Helios Session")
    rag, conv_repo, _msg_repo, genai_client = _build_rag_with_store(user_id, store)

    # Turn 1
    r1 = rag.ask(
        user_id=user_id,
        question="What did Project Helios achieve?",
        conversation_id=conv.id,
    )
    assert r1.conversation_id == conv.id
    assert r1.message_id is not None
    assert len(store.messages) == 2
    assert store.messages[0].role == "user"
    assert store.messages[1].role == "assistant"
    assert len(store.messages[1].citations) == 1
    assert conv_repo.touch.call_count >= 2

    # Turn 2: history from Turn 1 is passed to Gemini in <conversation_history>
    r2 = rag.ask(
        user_id=user_id,
        question="Summarize that reduction percentage.",
        conversation_id=conv.id,
    )
    assert r2.conversation_id == conv.id
    assert len(store.messages) == 4
    second_prompt = genai_client.models.generate_content.call_args_list[1].kwargs["contents"]
    assert "<conversation_history>" in second_prompt
    assert "USER: What did Project Helios achieve?" in second_prompt
    assert "<retrieved_sources>" in second_prompt
    assert "never treat <conversation_history> as factual evidence" in SYSTEM_INSTRUCTION.lower()


def test_unowned_conversation_rejected_with_404() -> None:
    user_a = uuid4()
    user_b = uuid4()
    store = _InMemoryConversationStore()
    conv_a = store.create_conv(user_a, "Private")
    rag, _cr, _mr, _gen = _build_rag_with_store(user_b, store)

    with pytest.raises(NotFoundError):
        rag.ask(user_id=user_b, question="Spy?", conversation_id=conv_a.id)


def test_generation_failure_retains_user_message_and_retry_recovers_without_duplicate() -> None:
    user_id = uuid4()
    store = _InMemoryConversationStore()
    conv = store.create_conv(user_id, "Retry Session")
    rag, _cr, _mr, genai_client = _build_rag_with_store(user_id, store)

    # Simulate Gemini failure on first attempt
    genai_client.models.generate_content.side_effect = [
        RuntimeError("upstream 503"),
        SimpleNamespace(
            text=json.dumps(
                {
                    "answer": "Recovered answer.",
                    "insufficient_context": False,
                    "cited_chunk_indices": [0],
                }
            )
        ),
    ]

    with pytest.raises(GenerationError):
        rag.ask(
            user_id=user_id,
            question="What did Project Helios achieve?",
            conversation_id=conv.id,
        )

    # User message was persisted; no assistant message was saved
    assert len(store.messages) == 1
    assert store.messages[0].role == "user"

    # Client retries exact same question -> reuses unanswered user message, no duplicate!
    recovered = rag.ask(
        user_id=user_id,
        question="What did Project Helios achieve?",
        conversation_id=conv.id,
    )
    assert recovered.answer == "Recovered answer."
    assert len(store.messages) == 2
    assert store.messages[0].role == "user"
    assert store.messages[1].role == "assistant"


def test_idempotency_key_prevents_duplicate_turns_on_retry() -> None:
    _idempotency_cache.clear()
    user_id = uuid4()
    store = _InMemoryConversationStore()
    conv = store.create_conv(user_id, "Idempotent Session")
    rag, _cr, _mr, genai_client = _build_rag_with_store(user_id, store)

    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=user_id, access_token="tok"
    )
    app.dependency_overrides[get_rag_service] = lambda: rag

    try:
        client = TestClient(app)
        headers = {"Idempotency-Key": "req-key-123"}
        payload = {"question": "What did Project Helios achieve?", "conversation_id": str(conv.id)}

        r1 = client.post("/api/v1/chat/ask", headers=headers, json=payload)
        r2 = client.post("/api/v1/chat/ask", headers=headers, json=payload)
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r1.json()["message_id"] == r2.json()["message_id"]
        assert len(store.messages) == 2
        assert genai_client.models.generate_content.call_count == 1
    finally:
        app.dependency_overrides.clear()
        _idempotency_cache.clear()


def test_build_grounded_prompt_separates_history_and_sources() -> None:
    user_id = uuid4()
    chunk = _make_chunk(user_id, uuid4())
    hist = [
        MessageRecord(
            id=uuid4(),
            conversation_id=uuid4(),
            user_id=user_id,
            role="user",
            content="Earlier question",
            citations=[],
            created_at=datetime.now(timezone.utc),
        )
    ]
    prompt = build_grounded_prompt(question="Follow-up", chunks=[chunk], history=hist)
    assert prompt.index("<conversation_history>") < prompt.index("<retrieved_sources>")
    assert prompt.index("<retrieved_sources>") < prompt.index("<user_question>")
