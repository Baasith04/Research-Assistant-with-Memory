"""Pydantic request and response schemas for /api/v1/sources."""

from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field

from app.models.database import SourceStatus


class SourceCreateRequest(BaseModel):
    """Request payload to submit a URL for ingestion."""

    url: str = Field(..., min_length=1, max_length=2048, examples=["https://example.com/article"])


class SourceResponse(BaseModel):
    """Public representation of an ingested URL source."""

    id: UUID
    url: str
    title: Optional[str] = None
    domain: Optional[str] = None
    content_hash: Optional[str] = None
    status: SourceStatus
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class SourceDetailResponse(SourceResponse):
    """Source details including chunk count."""

    chunk_count: int = 0


class SourceIngestResponse(BaseModel):
    """Response returned after ingesting or reprocessing a source."""

    source: SourceResponse
    chunks_created: int
    unchanged: bool = False


class SourceAcceptedResponse(BaseModel):
    """Response returned when asynchronous URL ingestion is queued via Make.com."""

    job_id: UUID
    status: SourceStatus
    source: SourceResponse


class SourceListResponse(BaseModel):
    """Paginated list of user sources."""

    items: list[SourceResponse]
    limit: int
    offset: int


class SourceDeleteResponse(BaseModel):
    """Confirmation of source deletion."""

    deleted: bool = True
    source_id: UUID
