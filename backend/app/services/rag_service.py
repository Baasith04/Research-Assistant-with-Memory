"""Retrieval-Augmented Generation (RAG) orchestration service with conversation and memory support."""

import logging
import time
from collections import OrderedDict
from threading import Lock
from typing import Optional
from uuid import UUID

from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.models.database import MemorySearchResult, MessageRecord
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.conversation_repository import (
    ConversationRepository,
    MessageRepository,
)
from app.repositories.memory_repository import MemoryRepository
from app.repositories.source_repository import SourceRepository
from app.schemas.chat import CitationResponse, MemoryReferenceResponse, QuestionResponse

logger = logging.getLogger(__name__)
from app.services.citation_service import CitationService
from app.services.embedding_service import EmbeddingService
from app.services.gemini_service import GeminiAnswerService
from app.services.memory_extraction_service import MemoryExtractionService

INSUFFICIENT_CONTEXT_FALLBACK = (
    "The requested information was not found in your ingested sources."
)

_IDEMPOTENCY_TTL_SECONDS = 600.0
_IDEMPOTENCY_MAX_ENTRIES = 512
_idempotency_cache: OrderedDict[tuple[UUID, Optional[UUID], str], tuple[float, QuestionResponse]] = (
    OrderedDict()
)
_idempotency_lock = Lock()


def _get_cached_idempotent_response(
    key: tuple[UUID, Optional[UUID], str]
) -> Optional[QuestionResponse]:
    now = time.monotonic()
    with _idempotency_lock:
        entry = _idempotency_cache.get(key)
        if entry is None:
            return None
        expires_at, response = entry
        if now >= expires_at:
            _idempotency_cache.pop(key, None)
            return None
        _idempotency_cache.move_to_end(key)
        return response


def _store_idempotent_response(
    key: tuple[UUID, Optional[UUID], str], response: QuestionResponse
) -> None:
    now = time.monotonic()
    with _idempotency_lock:
        _idempotency_cache[key] = (now + _IDEMPOTENCY_TTL_SECONDS, response)
        _idempotency_cache.move_to_end(key)
        while len(_idempotency_cache) > _IDEMPOTENCY_MAX_ENTRIES:
            _idempotency_cache.popitem(last=False)


class RAGService:
    """Coordinates query embedding, pgvector retrieval, grounded generation, and persistence."""

    def __init__(
        self,
        *,
        source_repo: SourceRepository,
        chunk_repo: ChunkRepository,
        embedder: EmbeddingService,
        answer_service: GeminiAnswerService,
        citation_service: Optional[CitationService] = None,
        conversation_repo: Optional[ConversationRepository] = None,
        message_repo: Optional[MessageRepository] = None,
        memory_repo: Optional[MemoryRepository] = None,
        memory_extractor: Optional[MemoryExtractionService] = None,
        match_threshold: float = 0.45,
        match_count: int = 12,
        history_limit: int = 10,
        memory_match_threshold: float = 0.55,
        memory_match_count: int = 5,
    ) -> None:
        self._source_repo = source_repo
        self._chunk_repo = chunk_repo
        self._embedder = embedder
        self._answer_service = answer_service
        self._citation_service = citation_service or CitationService()
        self._conversation_repo = conversation_repo
        self._message_repo = message_repo
        self._memory_repo = memory_repo
        self._memory_extractor = memory_extractor
        self._match_threshold = match_threshold
        self._match_count = match_count
        self._history_limit = max(0, history_limit)
        self._memory_match_threshold = memory_match_threshold
        self._memory_match_count = memory_match_count

    @classmethod
    def from_settings(
        cls,
        *,
        source_repo: SourceRepository,
        chunk_repo: ChunkRepository,
        settings: Settings,
        conversation_repo: Optional[ConversationRepository] = None,
        message_repo: Optional[MessageRepository] = None,
        memory_repo: Optional[MemoryRepository] = None,
    ) -> "RAGService":
        """Build a RAGService configured from application Settings."""
        embedder = EmbeddingService(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_embedding_model,
            dimensions=settings.gemini_embedding_dimensions,
            batch_size=settings.gemini_embedding_batch_size,
            timeout_seconds=settings.gemini_embedding_timeout_seconds,
            max_retries=settings.gemini_embedding_max_retries,
        )
        answer_service = GeminiAnswerService(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            timeout_seconds=settings.gemini_generation_timeout_seconds,
            max_retries=settings.gemini_generation_max_retries,
            temperature=settings.gemini_generation_temperature,
            max_output_tokens=settings.gemini_generation_max_output_tokens,
        )
        memory_extractor = None
        if memory_repo is not None and settings.memory_extraction_enabled:
            memory_extractor = MemoryExtractionService(
                api_key=settings.gemini_api_key,
                model_name=settings.gemini_model,
                embedder=embedder,
                memory_repo=memory_repo,
                enabled=settings.memory_extraction_enabled,
                duplicate_threshold=settings.memory_duplicate_threshold,
                conflict_threshold=settings.memory_conflict_threshold,
            )
        return cls(
            source_repo=source_repo,
            chunk_repo=chunk_repo,
            embedder=embedder,
            answer_service=answer_service,
            conversation_repo=conversation_repo,
            message_repo=message_repo,
            memory_repo=memory_repo,
            memory_extractor=memory_extractor,
            match_threshold=settings.rag_match_threshold,
            match_count=settings.rag_match_count,
            history_limit=settings.rag_history_message_limit,
            memory_match_threshold=settings.memory_match_threshold,
            memory_match_count=settings.memory_match_count,
        )

    def _validate_source_scope(
        self, *, user_id: UUID, source_ids: list[UUID]
    ) -> tuple[Optional[list[UUID]], bool]:
        """Verify ownership of requested source_ids, or check whether user has any sources."""
        if source_ids:
            deduped = list(dict.fromkeys(source_ids))
            owned = self._source_repo.get_by_ids(source_ids=deduped, user_id=user_id)
            owned_ids = {s.id for s in owned}
            if len(owned_ids) != len(deduped):
                raise NotFoundError("One or more requested sources were not found.")
            return deduped, True

        existing = self._source_repo.list_by_user(user_id=user_id, limit=1, offset=0)
        return None, bool(existing)

    def _prepare_conversation_turn(
        self, *, user_id: UUID, conversation_id: UUID, question: str
    ) -> list[MessageRecord]:
        """Verify conversation ownership, load recent history, and persist user message once."""
        if self._conversation_repo is None or self._message_repo is None:
            raise RuntimeError("Conversation repositories are not configured.")

        conv = self._conversation_repo.get_by_id(
            conversation_id=conversation_id, user_id=user_id
        )
        if conv is None:
            raise NotFoundError("Conversation not found.")

        fetch_limit = max(1, self._history_limit + 1)
        recent = self._message_repo.list_recent_by_conversation(
            conversation_id=conversation_id,
            user_id=user_id,
            limit=fetch_limit,
        )

        # Retry recovery: if the last message is an unanswered identical user question,
        # reuse it instead of inserting a duplicate user message.
        if (
            recent
            and recent[-1].role == "user"
            and recent[-1].content.strip() == question.strip()
        ):
            history = recent[:-1][-self._history_limit :] if self._history_limit > 0 else []
            return history

        self._message_repo.create(
            conversation_id=conversation_id,
            user_id=user_id,
            role="user",
            content=question,
            citations=[],
        )
        self._conversation_repo.touch(conversation_id=conversation_id, user_id=user_id)
        return recent[-self._history_limit :] if self._history_limit > 0 else []

    def _persist_assistant_turn(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        answer: str,
        citations: list[CitationResponse],
    ) -> UUID:
        """Persist assistant answer + citations and bump conversation updated_at."""
        assert self._conversation_repo is not None and self._message_repo is not None
        msg = self._message_repo.create(
            conversation_id=conversation_id,
            user_id=user_id,
            role="assistant",
            content=answer,
            citations=[c.model_dump(mode="json") for c in citations],
        )
        self._conversation_repo.touch(conversation_id=conversation_id, user_id=user_id)
        return msg.id

    def _retrieve_personal_memories(
        self, *, user_id: UUID, query_embedding: list[float], include_memory: bool
    ) -> list[MemorySearchResult]:
        """Retrieve active user memories safely; degrade gracefully on error."""
        if not include_memory or self._memory_repo is None:
            return []
        try:
            memories = self._memory_repo.search_similar(
                user_id=user_id,
                query_embedding=query_embedding,
                match_threshold=self._memory_match_threshold,
                match_count=self._memory_match_count,
            )
            return [m for m in memories if m.user_id == user_id and m.is_active]
        except Exception as exc:
            logger.warning(
                "Personal memory retrieval failed (%s); degrading gracefully to research-only RAG.",
                type(exc).__name__,
            )
            return []

    def ask(
        self,
        *,
        user_id: UUID,
        question: str,
        source_ids: Optional[list[UUID]] = None,
        conversation_id: Optional[UUID] = None,
        idempotency_key: Optional[str] = None,
        include_memory: bool = True,
    ) -> QuestionResponse:
        """Answer a user question grounded strictly in their retrieved ingested sources."""
        clean_idem = idempotency_key.strip() if idempotency_key else None
        if clean_idem:
            cached = _get_cached_idempotent_response(
                (user_id, conversation_id, clean_idem)
            )
            if cached is not None:
                return cached

        # Validate source ownership before persisting any user message
        filter_ids, has_sources = self._validate_source_scope(
            user_id=user_id,
            source_ids=source_ids or [],
        )

        history: list[MessageRecord] = []
        if conversation_id is not None:
            history = self._prepare_conversation_turn(
                user_id=user_id,
                conversation_id=conversation_id,
                question=question,
            )

        need_research = has_sources
        need_memory = include_memory and (self._memory_repo is not None)

        owned_chunks = []
        owned_memories: list[MemorySearchResult] = []
        memory_references: list[MemoryReferenceResponse] = []

        if need_research or need_memory:
            query_embedding = self._embedder.embed_query(question)

            if need_research:
                chunks = self._chunk_repo.search_similar(
                    user_id=user_id,
                    query_embedding=query_embedding,
                    match_threshold=self._match_threshold,
                    match_count=self._match_count,
                    source_ids=filter_ids,
                )
                owned_chunks = [c for c in chunks if c.user_id == user_id]
                if logger.isEnabledFor(logging.DEBUG):
                    for chunk in owned_chunks:
                        logger.debug(
                            "Retrieved chunk chunk_id=%s source_id=%s chunk_index=%s similarity=%.4f",
                            chunk.chunk_id,
                            chunk.source_id,
                            chunk.chunk_index,
                            float(chunk.similarity),
                        )

            if need_memory:
                owned_memories = self._retrieve_personal_memories(
                    user_id=user_id,
                    query_embedding=query_embedding,
                    include_memory=include_memory,
                )

        if not owned_chunks and not owned_memories:
            answer_text = INSUFFICIENT_CONTEXT_FALLBACK
            citations: list[CitationResponse] = []
            insufficient_context = True
            retrieved_count = 0
        else:
            generated = self._answer_service.generate_grounded_answer(
                question=question,
                chunks=owned_chunks,
                history=history or None,
                memories=owned_memories or None,
            )
            citations = self._citation_service.build_citations(
                chunks=owned_chunks,
                cited_indices=generated.cited_chunk_indices,
                insufficient_context=generated.insufficient_context,
                answer=generated.answer,
            )
            memory_references = [
                MemoryReferenceResponse(
                    memory_id=m.memory_id,
                    memory_type=m.memory_type,
                    similarity=round(float(m.similarity), 4),
                )
                for m in owned_memories
            ]
            answer_text = generated.answer.strip()
            insufficient_context = generated.insufficient_context
            retrieved_count = len(owned_chunks)

        message_id: Optional[UUID] = None
        memories_extracted = 0
        if conversation_id is not None:
            message_id = self._persist_assistant_turn(
                user_id=user_id,
                conversation_id=conversation_id,
                answer=answer_text,
                citations=citations,
            )
            if self._memory_extractor is not None:
                memories_extracted = self._memory_extractor.extract_and_store(
                    user_id=user_id,
                    user_message=question,
                    conversation_id=conversation_id,
                )

        response = QuestionResponse(
            answer=answer_text,
            citations=citations,
            insufficient_context=insufficient_context,
            retrieved_chunks=retrieved_count,
            conversation_id=conversation_id,
            message_id=message_id,
            memories_extracted=memories_extracted,
            memories_used=len(memory_references),
            memory_references=memory_references,
        )
        if clean_idem:
            _store_idempotent_response(
                (user_id, conversation_id, clean_idem), response
            )
        return response
