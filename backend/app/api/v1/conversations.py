"""API v1 endpoints for persistent research conversations."""

from uuid import UUID

from fastapi import APIRouter, Depends, Query, status

from app.core.config import Settings, get_settings
from app.core.database import get_supabase_user_client
from app.core.security import AuthenticatedUser, get_current_user
from app.repositories.conversation_repository import (
    ConversationRepository,
    MessageRepository,
)
from app.schemas.chat import (
    CitationResponse,
    ConversationCreateRequest,
    ConversationDeleteResponse,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationResponse,
    ConversationUpdateRequest,
    MessageResponse,
)
from app.services.conversation_service import ConversationService

router = APIRouter(prefix="/conversations", tags=["Conversations"])


def get_conversation_service(
    current_user: AuthenticatedUser = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> ConversationService:
    """Build a ConversationService scoped to the authenticated user's RLS client."""
    client = get_supabase_user_client(current_user.access_token, settings)
    return ConversationService(
        conversation_repo=ConversationRepository(client),
        message_repo=MessageRepository(client),
    )


@router.post(
    "",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a conversation",
    description="Create a new persistent research conversation owned by the authenticated user.",
)
def create_conversation(
    payload: ConversationCreateRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationResponse:
    record = service.create_conversation(user_id=current_user.user_id, title=payload.title)
    return ConversationResponse.model_validate(record.model_dump())


@router.get(
    "",
    response_model=ConversationListResponse,
    summary="List conversations",
    description="List research conversations owned by the authenticated user ordered by recent activity.",
)
def list_conversations(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationListResponse:
    records = service.list_conversations(
        user_id=current_user.user_id, limit=limit, offset=offset
    )
    return ConversationListResponse(
        items=[ConversationResponse.model_validate(r.model_dump()) for r in records],
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetailResponse,
    summary="Get conversation details",
    description="Retrieve a user-owned conversation and its ordered message history.",
)
def get_conversation(
    conversation_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDetailResponse:
    conversation, messages = service.get_conversation(
        user_id=current_user.user_id, conversation_id=conversation_id
    )
    msg_responses = [
        MessageResponse(
            id=m.id,
            conversation_id=m.conversation_id,
            role=m.role,
            content=m.content,
            citations=[CitationResponse.model_validate(c) for c in (m.citations or [])],
            created_at=m.created_at,
        )
        for m in messages
    ]
    return ConversationDetailResponse(
        **conversation.model_dump(),
        messages=msg_responses,
    )


@router.patch(
    "/{conversation_id}",
    response_model=ConversationResponse,
    summary="Update conversation title",
    description="Rename a user-owned conversation.",
)
def update_conversation(
    conversation_id: UUID,
    payload: ConversationUpdateRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationResponse:
    updated = service.update_title(
        user_id=current_user.user_id,
        conversation_id=conversation_id,
        title=payload.title,
    )
    return ConversationResponse.model_validate(updated.model_dump())


@router.delete(
    "/{conversation_id}",
    response_model=ConversationDeleteResponse,
    summary="Delete a conversation",
    description="Delete a user-owned conversation and cascade-delete all its messages.",
)
def delete_conversation(
    conversation_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDeleteResponse:
    service.delete_conversation(
        user_id=current_user.user_id, conversation_id=conversation_id
    )
    return ConversationDeleteResponse(deleted=True, conversation_id=conversation_id)
