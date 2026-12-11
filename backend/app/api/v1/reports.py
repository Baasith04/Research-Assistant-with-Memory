"""API v1 endpoints for AI-generated structured research reports (Phases 8C & 8D)."""

from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Response, status

from app.api.v1.comparisons import get_comparison_analysis_service
from app.core.config import Settings, get_settings
from app.core.database import get_supabase_user_client
from app.core.security import AuthenticatedUser, get_current_user
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.report_idempotency_repository import ReportIdempotencyRepository
from app.repositories.report_repository import ReportRepository
from app.schemas.reports import (
    ReportCreateRequest,
    ReportDeleteResponse,
    ReportGenerateRequest,
    ReportGenerateResponse,
    ReportListResponse,
    ReportUpdateRequest,
    SavedReportResponse,
)
from app.services.comparison_analysis_service import ComparisonAnalysisService
from app.services.report_export_service import (
    render_report_markdown,
    render_report_pdf,
    sanitize_export_filename,
)
from app.services.report_generation_service import ReportGenerationService
from app.services.report_persistence_service import ReportPersistenceService

router = APIRouter(prefix="/reports", tags=["Reports"])


def get_report_generation_service(
    analysis_service: ComparisonAnalysisService = Depends(get_comparison_analysis_service),
    settings: Settings = Depends(get_settings),
) -> ReportGenerationService:
    """Build a ReportGenerationService reusing user-scoped Phase 8A/8B services."""
    return ReportGenerationService.from_settings(
        analysis_service=analysis_service,
        settings=settings,
    )


def get_report_persistence_service(
    current_user: AuthenticatedUser = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    generation_service: ReportGenerationService = Depends(get_report_generation_service),
) -> ReportPersistenceService:
    """Build a ReportPersistenceService scoped to the authenticated user's RLS client."""
    client = get_supabase_user_client(current_user.access_token, settings)
    return ReportPersistenceService(
        report_repo=ReportRepository(client),
        generation_service=generation_service,
        conversation_repo=ConversationRepository(client),
        idempotency_repo=ReportIdempotencyRepository(client),
    )


@router.post(
    "",
    response_model=SavedReportResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Generate and save a structured research report",
    description=(
        "Generate a 12-section structured research report and persist it to research_reports "
        "when evidence is sufficient. Insufficient-evidence reports are returned without saving."
    ),
)
def create_and_save_report(
    payload: ReportCreateRequest,
    response: Response,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ReportPersistenceService = Depends(get_report_persistence_service),
) -> SavedReportResponse:
    result = service.generate_and_save(
        user_id=current_user.user_id,
        topic=payload.topic,
        source_ids=payload.source_ids,
        max_chunks_per_source=payload.max_chunks_per_source,
        match_threshold=payload.match_threshold,
        title=payload.title,
        conversation_id=payload.conversation_id,
        idempotency_key=idempotency_key,
    )
    if not result.saved:
        response.status_code = status.HTTP_200_OK
    return result


@router.post(
    "/generate",
    response_model=ReportGenerateResponse,
    summary="Generate a structured research report (stateless)",
    description=(
        "Run verified multi-source comparison retrieval and analysis, then synthesize a "
        "12-section structured research report with validated source and chunk references."
    ),
)
def generate_report(
    payload: ReportGenerateRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ReportGenerationService = Depends(get_report_generation_service),
) -> ReportGenerateResponse:
    return service.generate(
        user_id=current_user.user_id,
        topic=payload.topic,
        source_ids=payload.source_ids,
        max_chunks_per_source=payload.max_chunks_per_source,
        match_threshold=payload.match_threshold,
    )


@router.get(
    "",
    response_model=ReportListResponse,
    summary="List saved research reports",
    description="List saved research reports owned by the authenticated user with pagination.",
)
def list_reports(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ReportPersistenceService = Depends(get_report_persistence_service),
) -> ReportListResponse:
    items = service.list_reports(
        user_id=current_user.user_id, limit=limit, offset=offset
    )
    return ReportListResponse(items=items, limit=limit, offset=offset)


@router.get(
    "/{report_id}",
    response_model=SavedReportResponse,
    summary="Get a saved research report",
    description="Retrieve a single user-owned saved research report and its validated references.",
)
def get_report(
    report_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ReportPersistenceService = Depends(get_report_persistence_service),
) -> SavedReportResponse:
    return service.get_report(user_id=current_user.user_id, report_id=report_id)


@router.patch(
    "/{report_id}",
    response_model=SavedReportResponse,
    summary="Update saved report metadata",
    description="Rename a user-owned saved research report without altering validated content or citations.",
)
def update_report_metadata(
    report_id: UUID,
    payload: ReportUpdateRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ReportPersistenceService = Depends(get_report_persistence_service),
) -> SavedReportResponse:
    return service.update_metadata(
        user_id=current_user.user_id,
        report_id=report_id,
        title=payload.title,
    )


@router.delete(
    "/{report_id}",
    response_model=ReportDeleteResponse,
    summary="Delete a saved research report",
    description="Delete a user-owned saved research report without deleting research sources or chunks.",
)
def delete_report(
    report_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ReportPersistenceService = Depends(get_report_persistence_service),
) -> ReportDeleteResponse:
    service.delete_report(user_id=current_user.user_id, report_id=report_id)
    return ReportDeleteResponse(deleted=True, report_id=report_id)


@router.get(
    "/{report_id}/export/pdf",
    summary="Download saved research report as PDF",
    description="Generate and download an A4 academic PDF for a user-owned saved research report.",
)
def export_report_pdf(
    report_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ReportPersistenceService = Depends(get_report_persistence_service),
) -> Response:
    saved_report = service.get_report(
        user_id=current_user.user_id, report_id=report_id
    )
    pdf_bytes = render_report_pdf(saved_report)
    filename = sanitize_export_filename(saved_report.title, "pdf")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


@router.get(
    "/{report_id}/export/markdown",
    summary="Download saved research report as Markdown",
    description="Generate and download a Markdown (.md) document for a user-owned saved research report.",
)
def export_report_markdown(
    report_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ReportPersistenceService = Depends(get_report_persistence_service),
) -> Response:
    saved_report = service.get_report(
        user_id=current_user.user_id, report_id=report_id
    )
    md_text = render_report_markdown(saved_report)
    filename = sanitize_export_filename(saved_report.title, "md")
    return Response(
        content=md_text.encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )
