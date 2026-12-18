"""API v1 endpoints for URL source ingestion and management."""

from typing import Union
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response, status

from app.core.config import Settings, get_settings
from app.core.database import get_supabase_user_client
from app.core.security import AuthenticatedUser, get_current_user
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.source_repository import SourceRepository
from app.schemas.sources import (
    SourceAcceptedResponse,
    SourceCreateRequest,
    SourceDeleteResponse,
    SourceDetailResponse,
    SourceIngestResponse,
    SourceListResponse,
    SourceResponse,
)
from app.services.ingestion_service import IngestionResult, IngestionService

router = APIRouter(prefix="/sources", tags=["Sources"])


def get_ingestion_service(
    current_user: AuthenticatedUser = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> IngestionService:
    """Build an IngestionService scoped to the authenticated user's RLS client."""
    client = get_supabase_user_client(current_user.access_token, settings)
    return IngestionService.from_settings(
        source_repo=SourceRepository(client),
        chunk_repo=ChunkRepository(client),
        settings=settings,
    )


def _format_ingestion_response(
    result: IngestionResult,
    response: Response,
) -> Union[SourceIngestResponse, SourceAcceptedResponse]:
    source_payload = SourceResponse.model_validate(result.source.model_dump())
    if result.queued:
        if result.job_id is None:
            raise ValueError("Queued ingestion result must include job_id.")
        response.status_code = status.HTTP_202_ACCEPTED
        return SourceAcceptedResponse(
            job_id=result.job_id,
            status=result.source.status,
            source=source_payload,
        )
    return SourceIngestResponse(
        source=source_payload,
        chunks_created=result.chunks_created,
        unchanged=result.unchanged,
    )


@router.post(
    "",
    response_model=Union[SourceIngestResponse, SourceAcceptedResponse],
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a URL",
    description="Validate, scrape, extract, clean, chunk, and store a webpage for the authenticated user (or queue asynchronously via Make.com).",
)
async def create_source(
    payload: SourceCreateRequest,
    response: Response,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: IngestionService = Depends(get_ingestion_service),
) -> Union[SourceIngestResponse, SourceAcceptedResponse]:
    result = await service.ingest_url(user_id=current_user.user_id, url=payload.url)
    return _format_ingestion_response(result, response)


@router.get(
    "",
    response_model=SourceListResponse,
    summary="List user sources",
    description="List URLs ingested by the authenticated user.",
)
def list_sources(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: IngestionService = Depends(get_ingestion_service),
) -> SourceListResponse:
    records = service.list_sources(user_id=current_user.user_id, limit=limit, offset=offset)
    return SourceListResponse(
        items=[SourceResponse.model_validate(r.model_dump()) for r in records],
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{source_id}",
    response_model=SourceDetailResponse,
    summary="Get source details",
    description="Retrieve metadata, ingestion status, and chunk count for a user-owned source.",
)
def get_source(
    source_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: IngestionService = Depends(get_ingestion_service),
) -> SourceDetailResponse:
    record, chunk_count = service.get_source(user_id=current_user.user_id, source_id=source_id)
    return SourceDetailResponse(
        **record.model_dump(),
        chunk_count=chunk_count,
    )


@router.delete(
    "/{source_id}",
    response_model=SourceDeleteResponse,
    summary="Delete a source",
    description="Delete a user-owned source and cascade-delete all associated chunks.",
)
def delete_source(
    source_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: IngestionService = Depends(get_ingestion_service),
) -> SourceDeleteResponse:
    service.delete_source(user_id=current_user.user_id, source_id=source_id)
    return SourceDeleteResponse(deleted=True, source_id=source_id)


@router.post(
    "/{source_id}/reprocess",
    response_model=Union[SourceIngestResponse, SourceAcceptedResponse],
    summary="Reprocess an existing source",
    description="Re-fetch and re-chunk an existing source if its content hash has changed (or queue asynchronously via Make.com).",
)
async def reprocess_source(
    source_id: UUID,
    response: Response,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: IngestionService = Depends(get_ingestion_service),
) -> Union[SourceIngestResponse, SourceAcceptedResponse]:
    result = await service.reprocess_source(user_id=current_user.user_id, source_id=source_id)
    return _format_ingestion_response(result, response)
