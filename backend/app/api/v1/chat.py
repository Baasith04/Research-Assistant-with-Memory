"""API v1 endpoints for RAG question answering."""

from typing import Optional

from fastapi import APIRouter, Depends, Header

from app.core.config import Settings, get_settings
from app.core.database import get_supabase_user_client
from app.core.security import AuthenticatedUser, get_current_user
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.conversation_repository import (
    ConversationRepository,
    MessageRepository,
)
from app.repositories.memory_repository import MemoryRepository
from app.repositories.source_repository import SourceRepository
from app.schemas.chat import QuestionRequest, QuestionResponse
from app.services.rag_service import RAGService

router = APIRouter(prefix="/chat", tags=["Chat"])


def get_rag_service(
    current_user: AuthenticatedUser = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> RAGService:
    """Build a RAGService scoped to the authenticated user's RLS client."""
    client = get_supabase_user_client(current_user.access_token, settings)
    return RAGService.from_settings(
        source_repo=SourceRepository(client),
        chunk_repo=ChunkRepository(client),
        conversation_repo=ConversationRepository(client),
        message_repo=MessageRepository(client),
        memory_repo=MemoryRepository(client),
        settings=settings,
    )


@router.post(
    "/ask",
    response_model=QuestionResponse,
    summary="Ask a question over ingested sources",
    description=(
        "Embed the question, retrieve relevant user-owned chunks from pgvector, "
        "and generate a grounded Gemini answer with validated citations. "
        "When conversation_id is provided, persists turns and uses bounded history."
    ),
)
def ask_question(
    payload: QuestionRequest,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: RAGService = Depends(get_rag_service),
) -> QuestionResponse:
    return service.ask(
        user_id=current_user.user_id,
        question=payload.question,
        source_ids=payload.source_ids,
        conversation_id=payload.conversation_id,
        idempotency_key=idempotency_key,
        include_memory=payload.include_memory,
    )
