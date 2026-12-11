"""API v1 endpoints for multi-source research comparison (Phases 8A & 8B)."""

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.core.database import get_supabase_user_client
from app.core.security import AuthenticatedUser, get_current_user
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.source_repository import SourceRepository
from app.schemas.comparisons import (
    ComparisonAnalyzeRequest,
    ComparisonAnalyzeResponse,
    ComparisonRetrieveRequest,
    ComparisonRetrieveResponse,
)
from app.services.comparison_analysis_service import ComparisonAnalysisService
from app.services.comparison_service import ComparisonRetrievalService

router = APIRouter(prefix="/comparisons", tags=["Comparisons"])


def get_comparison_service(
    current_user: AuthenticatedUser = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> ComparisonRetrievalService:
    """Build a ComparisonRetrievalService scoped to the authenticated user's RLS client."""
    client = get_supabase_user_client(current_user.access_token, settings)
    return ComparisonRetrievalService.from_settings(
        source_repo=SourceRepository(client),
        chunk_repo=ChunkRepository(client),
        settings=settings,
    )


def get_comparison_analysis_service(
    retrieval_service: ComparisonRetrievalService = Depends(get_comparison_service),
    settings: Settings = Depends(get_settings),
) -> ComparisonAnalysisService:
    """Build a ComparisonAnalysisService reusing user-scoped Phase 8A retrieval."""
    return ComparisonAnalysisService.from_settings(
        retrieval_service=retrieval_service,
        settings=settings,
    )


@router.post(
    "/retrieve",
    response_model=ComparisonRetrieveResponse,
    summary="Retrieve relevant chunks across multiple sources",
    description=(
        "Validate at least two distinct user-owned completed sources, embed the comparison topic, "
        "and return bounded relevant chunks grouped by source."
    ),
)
def retrieve_comparison_chunks(
    payload: ComparisonRetrieveRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ComparisonRetrievalService = Depends(get_comparison_service),
) -> ComparisonRetrieveResponse:
    return service.retrieve_for_comparison(
        user_id=current_user.user_id,
        topic=payload.topic,
        source_ids=payload.source_ids,
        max_chunks_per_source=payload.max_chunks_per_source,
        match_threshold=payload.match_threshold,
    )


@router.post(
    "/analyze",
    response_model=ComparisonAnalyzeResponse,
    summary="Analyze agreements, contradictions, and research gaps across sources",
    description=(
        "Retrieve relevant chunks from selected user-owned completed sources and generate "
        "a strictly grounded analysis of agreements, contradictions, contextual differences, "
        "and research gaps with traceable chunk references."
    ),
)
def analyze_comparison(
    payload: ComparisonAnalyzeRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ComparisonAnalysisService = Depends(get_comparison_analysis_service),
) -> ComparisonAnalyzeResponse:
    return service.analyze(
        user_id=current_user.user_id,
        topic=payload.topic,
        source_ids=payload.source_ids,
        max_chunks_per_source=payload.max_chunks_per_source,
        match_threshold=payload.match_threshold,
    )
