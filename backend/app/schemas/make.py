"""Pydantic request and response schemas for internal /api/internal/make endpoints."""

import math
from typing import Any, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator

from app.models.database import SourceStatus

EXPECTED_EMBEDDING_DIM = 1536
MAX_CALLBACK_CHUNKS = 200
MAX_CHUNK_CONTENT_CHARS = 20_000


class MakeFetchUrlRequest(BaseModel):
    """Request sent by Make.com to fetch a user-owned URL via SSRF-safe proxy."""

    job_id: UUID
    source_id: UUID
    user_id: UUID


class MakeFetchUrlResponse(BaseModel):
    """Raw webpage HTML and metadata returned to Make.com."""

    job_id: UUID
    source_id: UUID
    url: str
    final_url: str
    domain: str
    content_type: str
    encoding: str
    status_code: int
    html: str


class MakeChunkPayload(BaseModel):
    """Single chunk + 1536-dim embedding produced by Make.com."""

    chunk_index: int = Field(..., ge=0)
    content: str = Field(..., min_length=1, max_length=MAX_CHUNK_CONTENT_CHARS)
    token_count: int = Field(default=0, ge=0)
    embedding: list[float]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _normalize_make_aggregator_payload(cls, value: Any) -> Any:
        """Accept both standard callback fields and Make.com Array Aggregator items."""
        if not isinstance(value, dict):
            return value

        normalized = dict(value)

        if "chunk_index" not in normalized and "i" in normalized:
            raw_offset = normalized["i"]
            parsed_offset: Optional[int] = None
            if isinstance(raw_offset, int) and not isinstance(raw_offset, bool):
                parsed_offset = raw_offset
            elif isinstance(raw_offset, str):
                stripped = raw_offset.strip()
                if stripped.lstrip("+-").isdigit():
                    parsed_offset = int(stripped)

            if parsed_offset is not None and parsed_offset > 0:
                normalized["chunk_index"] = ((parsed_offset - 1) // 1600) + 1
            else:
                normalized["chunk_index"] = raw_offset

        if "content" not in normalized and "current_chunk" in normalized:
            normalized["content"] = normalized["current_chunk"]

        if "embedding" not in normalized:
            data_obj = normalized.get("Data")
            if not isinstance(data_obj, dict):
                data_obj = normalized.get("data")
            if isinstance(data_obj, dict):
                embedding_obj = data_obj.get("embedding")
                if isinstance(embedding_obj, dict) and "values" in embedding_obj:
                    normalized["embedding"] = embedding_obj["values"]

        if normalized.get("token_count") is None:
            normalized["token_count"] = 0

        if normalized.get("metadata") is None:
            normalized["metadata"] = {}

        return normalized

    @field_validator("content")
    @classmethod
    def _strip_non_empty_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Chunk content must not be empty or whitespace.")
        return cleaned

    @field_validator("embedding")
    @classmethod
    def _validate_embedding_vector(cls, value: list[float]) -> list[float]:
        if len(value) != EXPECTED_EMBEDDING_DIM:
            raise ValueError(
                f"Embedding must have exactly {EXPECTED_EMBEDDING_DIM} dimensions, got {len(value)}."
            )
        for idx, num in enumerate(value):
            if not isinstance(num, (int, float)) or not math.isfinite(float(num)):
                raise ValueError(
                    f"Embedding contains non-finite value at index {idx}."
                )
        return [float(x) for x in value]


class MakeCallbackRequest(BaseModel):
    """Completion, progress, or failure callback sent by Make.com to FastAPI."""

    job_id: UUID
    source_id: UUID
    user_id: UUID
    status: Literal["processing", "completed", "failed"]
    title: Optional[str] = Field(default=None, max_length=500)
    content_hash: Optional[str] = Field(default=None, max_length=128)
    chunks: list[MakeChunkPayload] = Field(default_factory=list, max_length=MAX_CALLBACK_CHUNKS)
    error_message: Optional[str] = Field(default=None, max_length=1000)
    is_reprocess: bool = False

    @model_validator(mode="after")
    def _validate_status_payload(self) -> "MakeCallbackRequest":
        if self.status == "completed" and not self.chunks:
            raise ValueError("Completed callbacks must include at least one chunk.")
        return self


class MakeCallbackResponse(BaseModel):
    """Acknowledgement returned to Make.com after processing callback."""

    acknowledged: bool = True
    source_id: UUID
    status: SourceStatus
    chunks_stored: int = 0
    ignored: bool = False
