"""Typed domain models for Supabase PostgreSQL tables and pgvector search results."""

import json
from datetime import datetime
from typing import Any, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

SourceStatus = Literal["pending", "processing", "completed", "failed"]
MessageRole = Literal["user", "assistant", "system"]
MemoryType = Literal[
    "preference",
    "profile_fact",
    "research_goal",
    "constraint",
    "domain_context",
]


class SourceRecord(BaseModel):
    """Represents a row in public.sources."""

    id: UUID
    user_id: UUID
    url: str
    title: Optional[str] = None
    domain: Optional[str] = None
    content_hash: Optional[str] = None
    status: SourceStatus = "pending"
    error_message: Optional[str] = None
    active_job_id: Optional[UUID] = None
    created_at: datetime
    updated_at: datetime


class DocumentChunkRecord(BaseModel):
    """Represents a row in public.document_chunks."""

    id: UUID
    source_id: UUID
    user_id: UUID
    chunk_index: int
    content: str
    token_count: int = 0
    embedding: Optional[list[float]] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime

    @field_validator("embedding", mode="before")
    @classmethod
    def _parse_pgvector_string(cls, value: Any) -> Any:
        """Parse PostgREST pgvector string representation '[0.1,0.2,...]' into list[float]."""
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            return [float(x) for x in json.loads(stripped)]
        return value


class ChunkSearchResult(BaseModel):
    """Represents a similarity search match returned by match_document_chunks."""

    chunk_id: UUID
    source_id: UUID
    user_id: UUID
    chunk_index: int
    content: str
    token_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_url: str
    source_title: Optional[str] = None
    source_domain: Optional[str] = None
    similarity: float


class ConversationRecord(BaseModel):
    """Represents a row in public.conversations."""

    id: UUID
    user_id: UUID
    title: str
    created_at: datetime
    updated_at: datetime


class MessageRecord(BaseModel):
    """Represents a row in public.messages."""

    id: UUID
    conversation_id: UUID
    user_id: UUID
    role: MessageRole
    content: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime


class ResearchReportRecord(BaseModel):
    """Represents a row in public.research_reports."""

    id: UUID
    user_id: UUID
    conversation_id: Optional[UUID] = None
    title: str
    content: str
    source_references: list[dict[str, Any]] = Field(default_factory=list)
    pdf_storage_path: Optional[str] = None
    created_at: datetime


class UserMemoryRecord(BaseModel):
    """Represents a row in public.user_memories."""

    id: UUID
    user_id: UUID
    memory_type: MemoryType
    content: str
    embedding: Optional[list[float]] = None
    importance: int = 3
    source_conversation_id: Optional[UUID] = None
    is_active: bool = True
    created_at: datetime
    updated_at: datetime

    @field_validator("embedding", mode="before")
    @classmethod
    def _parse_pgvector_string(cls, value: Any) -> Any:
        """Parse PostgREST pgvector string representation into list[float]."""
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            return [float(x) for x in json.loads(stripped)]
        return value


class MemorySearchResult(BaseModel):
    """Represents a similarity search match returned by match_user_memories."""

    memory_id: UUID
    user_id: UUID
    memory_type: MemoryType
    content: str
    importance: int
    source_conversation_id: Optional[UUID] = None
    is_active: bool
    created_at: datetime
    updated_at: datetime
    similarity: float
