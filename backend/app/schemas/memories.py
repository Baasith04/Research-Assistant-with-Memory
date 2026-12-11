"""Pydantic request and response schemas for /api/v1/memories."""

from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator

from app.models.database import MemoryType


class MemoryCreateRequest(BaseModel):
    """Request payload to create a personal memory record."""

    memory_type: MemoryType = Field(..., examples=["preference"])
    content: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        examples=["I prefer concise bullet-point summaries."],
    )
    importance: int = Field(default=3, ge=1, le=5)
    source_conversation_id: Optional[UUID] = None
    is_active: bool = True

    @field_validator("content")
    @classmethod
    def _strip_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Memory content must not be empty or whitespace.")
        return cleaned


class MemoryUpdateRequest(BaseModel):
    """Request payload to update an existing personal memory."""

    memory_type: Optional[MemoryType] = None
    content: Optional[str] = Field(default=None, min_length=1, max_length=1000)
    importance: Optional[int] = Field(default=None, ge=1, le=5)
    is_active: Optional[bool] = None

    @field_validator("content")
    @classmethod
    def _strip_optional_content(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Memory content must not be empty or whitespace.")
        return cleaned

    @model_validator(mode="after")
    def _require_at_least_one_field(self) -> "MemoryUpdateRequest":
        if (
            self.memory_type is None
            and self.content is None
            and self.importance is None
            and self.is_active is None
        ):
            raise ValueError("At least one field must be provided for update.")
        return self


class MemoryResponse(BaseModel):
    """Public representation of a user personal memory."""

    id: UUID
    memory_type: MemoryType
    content: str
    importance: int
    source_conversation_id: Optional[UUID] = None
    is_active: bool
    created_at: datetime
    updated_at: datetime


class MemoryListResponse(BaseModel):
    """Paginated list of user personal memories."""

    items: list[MemoryResponse]
    active_only: bool
    limit: int
    offset: int


class MemoryDeleteResponse(BaseModel):
    """Confirmation of personal memory deletion."""

    deleted: bool = True
    memory_id: UUID
