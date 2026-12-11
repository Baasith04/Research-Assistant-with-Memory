"""Pydantic request and response schemas for /api/v1/reports (Phase 8C)."""

from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.schemas.comparisons import (
    AgreementFinding,
    ComparisonAnalyzeRequest,
    ComparisonChunkItem,
    ComparisonSourceMetadata,
    ContradictionFinding,
    ResearchGapFinding,
)


class ReportGenerateRequest(ComparisonAnalyzeRequest):
    """Request payload for generating a structured AI research report."""


class ReferencedFinding(BaseModel):
    """A factual finding backed by validated retrieved chunk references."""

    statement: str
    references: list[ComparisonChunkItem] = Field(default_factory=list)


class SourceFindingsSection(BaseModel):
    """Per-source findings section of the structured research report."""

    source_id: UUID
    source_title: Optional[str] = None
    source_url: str
    summary: str
    key_findings: list[ReferencedFinding] = Field(default_factory=list)


class StructuredResearchReport(BaseModel):
    """Twelve-section structured research report grounded in verified evidence."""

    title: str
    topic_and_objective: str
    executive_summary: str
    introduction_and_background: str
    individual_source_findings: list[SourceFindingsSection] = Field(default_factory=list)
    areas_of_agreement: list[AgreementFinding] = Field(default_factory=list)
    direct_contradictions: list[ContradictionFinding] = Field(default_factory=list)
    contextual_differences: list[ContradictionFinding] = Field(default_factory=list)
    research_gaps: list[ResearchGapFinding] = Field(default_factory=list)
    overall_analysis: str
    conclusion: str
    references: list[ComparisonChunkItem] = Field(default_factory=list)


class ReportGenerateResponse(BaseModel):
    """Response payload for Phase 8C structured research report generation."""

    report: StructuredResearchReport
    insufficient_evidence: bool
    insufficient_evidence_reason: Optional[str] = None
    selected_sources: list[ComparisonSourceMetadata] = Field(default_factory=list)
    sources_without_results: list[UUID] = Field(default_factory=list)
    retrieved_chunks: int


class ReportCreateRequest(ReportGenerateRequest):
    """Request payload for Phase 8D generate-and-save research report endpoint."""

    title: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=250,
        description="Optional custom title override; defaults to the generated report title.",
    )
    conversation_id: Optional[UUID] = Field(
        default=None,
        description="Optional user-owned conversation ID to associate with this report.",
    )

    @field_validator("title")
    @classmethod
    def _strip_optional_title(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Report title must not be empty or whitespace.")
        return cleaned


class ReportUpdateRequest(BaseModel):
    """Request payload for updating permitted report metadata (title only)."""

    title: str = Field(..., min_length=1, max_length=250)

    @field_validator("title")
    @classmethod
    def _strip_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Report title must not be empty or whitespace.")
        return cleaned


class SavedReportResponse(BaseModel):
    """Persisted research report representation (or unsaved insufficient-evidence notice)."""

    saved: bool = True
    id: Optional[UUID] = None
    user_id: Optional[UUID] = None
    conversation_id: Optional[UUID] = None
    title: str
    report: StructuredResearchReport
    source_references: list[ComparisonChunkItem] = Field(default_factory=list)
    pdf_storage_path: Optional[str] = None
    created_at: Optional[datetime] = None
    insufficient_evidence: bool = False
    insufficient_evidence_reason: Optional[str] = None


class ReportSummaryResponse(BaseModel):
    """Lightweight summary item for paginated report listing."""

    id: UUID
    user_id: UUID
    conversation_id: Optional[UUID] = None
    title: str
    reference_count: int
    pdf_storage_path: Optional[str] = None
    created_at: datetime


class ReportListResponse(BaseModel):
    """Paginated list of user-owned saved research reports."""

    items: list[ReportSummaryResponse] = Field(default_factory=list)
    limit: int
    offset: int


class ReportDeleteResponse(BaseModel):
    """Confirmation payload after deleting a saved research report."""

    deleted: bool
    report_id: UUID
