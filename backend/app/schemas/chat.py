"""Pydantic request and response schemas for /api/v1/chat and /api/v1/conversations."""

from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.models.database import MemoryType, MessageRole


class QuestionRequest(BaseModel):
    """Request payload for asking a question over ingested user sources."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        examples=["What are the main findings?"],
    )
    source_ids: list[UUID] = Field(
        default_factory=list,
        max_length=50,
        description="Optional list of user-owned source IDs to restrict retrieval. Empty searches all user sources.",
    )
    conversation_id: Optional[UUID] = Field(
        default=None,
        description="Optional conversation ID for persisting turns and using conversation history.",
    )
    include_memory: bool = Field(
        default=True,
        description="Whether to retrieve active personal memories as contextual guidance.",
    )

    @field_validator("question")
    @classmethod
    def _strip_non_empty_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty or whitespace.")
        return cleaned


class CitationResponse(BaseModel):
    """Source-grounded citation derived from a retrieved document chunk."""

    chunk_id: UUID
    source_id: UUID
    source_title: Optional[str] = None
    source_url: str
    similarity: float
    excerpt: str


class MemoryReferenceResponse(BaseModel):
    """Minimal metadata for a personal memory used as response context."""

    memory_id: UUID
    memory_type: MemoryType
    similarity: float


class QuestionResponse(BaseModel):
    """Grounded RAG answer with validated citations and retrieval metadata."""

    answer: str
    citations: list[CitationResponse] = Field(default_factory=list)
    insufficient_context: bool
    retrieved_chunks: int
    conversation_id: Optional[UUID] = None
    message_id: Optional[UUID] = None
    memories_extracted: int = 0
    memories_used: int = 0
    memory_references: list[MemoryReferenceResponse] = Field(default_factory=list)


class ConversationCreateRequest(BaseModel):
    """Request payload to create a new research conversation."""

    title: str = Field(default="New Conversation", min_length=1, max_length=200)

    @field_validator("title")
    @classmethod
    def _strip_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Conversation title must not be empty.")
        return cleaned


class ConversationUpdateRequest(BaseModel):
    """Request payload to rename an existing conversation."""

    title: str = Field(..., min_length=1, max_length=200)

    @field_validator("title")
    @classmethod
    def _strip_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Conversation title must not be empty.")
        return cleaned


class ConversationResponse(BaseModel):
    """Public representation of a user conversation."""

    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    """Paginated list of user conversations."""

    items: list[ConversationResponse]
    limit: int
    offset: int


class MessageResponse(BaseModel):
    """Public representation of a persisted conversation message."""

    id: UUID
    conversation_id: UUID
    role: MessageRole
    content: str
    citations: list[CitationResponse] = Field(default_factory=list)
    created_at: datetime


class ConversationDetailResponse(ConversationResponse):
    """Conversation metadata along with its ordered message history."""

    messages: list[MessageResponse] = Field(default_factory=list)


class ConversationDeleteResponse(BaseModel):
    """Confirmation of conversation deletion."""

    deleted: bool = True
    conversation_id: UUID
