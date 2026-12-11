"""API v1 endpoints for personal memory CRUD management."""

from dataclasses import dataclass
from uuid import UUID

from fastapi import APIRouter, Depends, Query, status

from app.core.config import Settings, get_settings
from app.core.database import get_supabase_user_client
from app.core.exceptions import NotFoundError
from app.core.security import AuthenticatedUser, get_current_user
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.memory_repository import MemoryRepository
from app.schemas.memories import (
    MemoryCreateRequest,
    MemoryDeleteResponse,
    MemoryListResponse,
    MemoryResponse,
    MemoryUpdateRequest,
)
from app.services.embedding_service import EmbeddingService

router = APIRouter(prefix="/memories", tags=["Memories"])


@dataclass(frozen=True)
class MemoryDeps:
    """User-scoped dependencies for memory endpoints."""

    memory_repo: MemoryRepository
    conversation_repo: ConversationRepository
    embedder: EmbeddingService


def get_memory_deps(
    current_user: AuthenticatedUser = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> MemoryDeps:
    """Build user-scoped memory dependencies using the authenticated JWT client."""
    client = get_supabase_user_client(current_user.access_token, settings)
    embedder = EmbeddingService(
        api_key=settings.gemini_api_key,
        model_name=settings.gemini_embedding_model,
        dimensions=settings.gemini_embedding_dimensions,
        batch_size=settings.gemini_embedding_batch_size,
        timeout_seconds=settings.gemini_embedding_timeout_seconds,
        max_retries=settings.gemini_embedding_max_retries,
    )
    return MemoryDeps(
        memory_repo=MemoryRepository(client),
        conversation_repo=ConversationRepository(client),
        embedder=embedder,
    )


@router.post(
    "",
    response_model=MemoryResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a personal memory",
    description="Create a user-owned personal memory and generate its 1536-dimensional embedding.",
)
def create_memory(
    payload: MemoryCreateRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    deps: MemoryDeps = Depends(get_memory_deps),
) -> MemoryResponse:
    if payload.source_conversation_id is not None:
        conv = deps.conversation_repo.get_by_id(
            conversation_id=payload.source_conversation_id,
            user_id=current_user.user_id,
        )
        if conv is None:
            raise NotFoundError("Source conversation not found.")

    embedding = deps.embedder.embed_documents([payload.content])[0]
    record = deps.memory_repo.create(
        user_id=current_user.user_id,
        memory_type=payload.memory_type,
        content=payload.content,
        embedding=embedding,
        importance=payload.importance,
        source_conversation_id=payload.source_conversation_id,
        is_active=payload.is_active,
    )
    return MemoryResponse.model_validate(record.model_dump())


@router.get(
    "",
    response_model=MemoryListResponse,
    summary="List personal memories",
    description="List personal memories owned by the authenticated user.",
)
def list_memories(
    active_only: bool = Query(default=True),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: AuthenticatedUser = Depends(get_current_user),
    deps: MemoryDeps = Depends(get_memory_deps),
) -> MemoryListResponse:
    records = deps.memory_repo.list_by_user(
        user_id=current_user.user_id,
        active_only=active_only,
        limit=limit,
        offset=offset,
    )
    return MemoryListResponse(
        items=[MemoryResponse.model_validate(r.model_dump()) for r in records],
        active_only=active_only,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{memory_id}",
    response_model=MemoryResponse,
    summary="Get a personal memory",
    description="Retrieve a single user-owned personal memory by ID.",
)
def get_memory(
    memory_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    deps: MemoryDeps = Depends(get_memory_deps),
) -> MemoryResponse:
    record = deps.memory_repo.get_by_id(
        memory_id=memory_id, user_id=current_user.user_id
    )
    if record is None:
        raise NotFoundError("Memory not found.")
    return MemoryResponse.model_validate(record.model_dump())


@router.patch(
    "/{memory_id}",
    response_model=MemoryResponse,
    summary="Update a personal memory",
    description="Update memory fields and re-generate its 1536-dimensional embedding if content changed.",
)
def update_memory(
    memory_id: UUID,
    payload: MemoryUpdateRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    deps: MemoryDeps = Depends(get_memory_deps),
) -> MemoryResponse:
    existing = deps.memory_repo.get_by_id(
        memory_id=memory_id, user_id=current_user.user_id
    )
    if existing is None:
        raise NotFoundError("Memory not found.")

    new_embedding = None
    if payload.content is not None:
        new_embedding = deps.embedder.embed_documents([payload.content])[0]

    updated = deps.memory_repo.update(
        memory_id=memory_id,
        user_id=current_user.user_id,
        content=payload.content,
        embedding=new_embedding,
        memory_type=payload.memory_type,
        importance=payload.importance,
        is_active=payload.is_active,
    )
    if updated is None:
        raise NotFoundError("Memory not found.")
    return MemoryResponse.model_validate(updated.model_dump())


@router.delete(
    "/{memory_id}",
    response_model=MemoryDeleteResponse,
    summary="Delete a personal memory",
    description="Delete a user-owned personal memory without affecting research document chunks.",
)
def delete_memory(
    memory_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    deps: MemoryDeps = Depends(get_memory_deps),
) -> MemoryDeleteResponse:
    deleted = deps.memory_repo.delete(
        memory_id=memory_id, user_id=current_user.user_id
    )
    if not deleted:
        raise NotFoundError("Memory not found.")
    return MemoryDeleteResponse(deleted=True, memory_id=memory_id)
