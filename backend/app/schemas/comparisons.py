"""Pydantic request and response schemas for /api/v1/comparisons."""

from typing import Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.models.database import SourceStatus


class ComparisonRetrieveRequest(BaseModel):
    """Request payload for retrieving relevant chunks across multiple sources."""

    topic: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        examples=["Compare authentication and rate-limiting approaches across these sources."],
    )
    source_ids: list[UUID] = Field(
        ...,
        min_length=2,
        max_length=10,
        description="At least two distinct, user-owned, completed source IDs to compare.",
    )
    max_chunks_per_source: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Maximum number of relevant chunks to retrieve per selected source.",
    )
    match_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional cosine similarity threshold override (defaults to RAG_MATCH_THRESHOLD).",
    )

    @field_validator("topic")
    @classmethod
    def _strip_non_empty_topic(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Topic must not be empty or whitespace.")
        return cleaned

    @field_validator("source_ids")
    @classmethod
    def _require_distinct_source_ids(cls, value: list[UUID]) -> list[UUID]:
        if len(set(value)) != len(value):
            raise ValueError("Duplicate source IDs are not allowed.")
        return value


class ComparisonSourceMetadata(BaseModel):
    """Metadata for a selected, validated user-owned source."""

    source_id: UUID
    title: Optional[str] = None
    url: str
    domain: Optional[str] = None
    status: SourceStatus


class ComparisonChunkItem(BaseModel):
    """Relevant chunk excerpt retrieved for a specific source."""

    chunk_id: UUID
    source_id: UUID
    source_title: Optional[str] = None
    source_url: str
    chunk_index: int
    similarity: float
    excerpt: str


class ComparisonSourceGroup(BaseModel):
    """Retrieved chunks grouped under a single selected source."""

    source_id: UUID
    source_title: Optional[str] = None
    source_url: str
    chunk_count: int
    chunks: list[ComparisonChunkItem] = Field(default_factory=list)


class ComparisonRetrieveResponse(BaseModel):
    """Grouped multi-source retrieval payload for Phase 8A comparison workflows."""

    topic: str
    selected_sources: list[ComparisonSourceMetadata] = Field(default_factory=list)
    chunk_groups: list[ComparisonSourceGroup] = Field(default_factory=list)
    total_chunks: int
    sources_without_results: list[UUID] = Field(default_factory=list)


class ComparisonAnalyzeRequest(ComparisonRetrieveRequest):
    """Request payload for Phase 8B agreement, contradiction, and gap analysis."""


ContradictionClassification = Literal["direct_contradiction", "contextual_difference"]


class AgreementFinding(BaseModel):
    """A point of agreement supported by chunks from at least two distinct sources."""

    claim: str
    summary: str
    supporting_references: list[ComparisonChunkItem] = Field(default_factory=list)


class ContradictionFinding(BaseModel):
    """A genuine contradiction or contextual difference between selected sources."""

    topic: str
    classification: ContradictionClassification
    summary: str
    distinction_reason: str
    side_a_position: str
    side_a_references: list[ComparisonChunkItem] = Field(default_factory=list)
    side_b_position: str
    side_b_references: list[ComparisonChunkItem] = Field(default_factory=list)


class ResearchGapFinding(BaseModel):
    """An unanswered aspect or evidence gap for the requested comparison topic."""

    gap: str
    reason: str
    related_references: list[ComparisonChunkItem] = Field(default_factory=list)


class ComparisonAnalyzeResponse(BaseModel):
    """Structured multi-source comparison analysis grounded in retrieved chunks."""

    topic: str
    selected_sources: list[ComparisonSourceMetadata] = Field(default_factory=list)
    sources_without_results: list[UUID] = Field(default_factory=list)
    retrieved_chunks: int
    insufficient_evidence: bool
    insufficient_evidence_reason: Optional[str] = None
    agreements: list[AgreementFinding] = Field(default_factory=list)
    contradictions: list[ContradictionFinding] = Field(default_factory=list)
    contextual_differences: list[ContradictionFinding] = Field(default_factory=list)
    research_gaps: list[ResearchGapFinding] = Field(default_factory=list)
