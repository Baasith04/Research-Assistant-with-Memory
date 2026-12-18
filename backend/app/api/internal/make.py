"""Internal endpoints for Make.com asynchronous URL ingestion orchestration."""

import hmac
import logging
from dataclasses import dataclass
from typing import Optional

from fastapi import APIRouter, Depends, Header, Request, status

from app.core.config import Settings, get_settings
from app.core.database import get_supabase_admin_client
from app.core.exceptions import (
    AppException,
    ConfigurationError,
    ConflictError,
    NotFoundError,
    UnauthorizedError,
    ValidationError,
)
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.source_repository import SourceRepository
from app.schemas.make import (
    MakeCallbackRequest,
    MakeCallbackResponse,
    MakeFetchUrlRequest,
    MakeFetchUrlResponse,
)
from app.services.embedding_service import EmbeddingError, _l2_normalize
from app.services.scraper import WebScraperService
from app.services.url_validator import validate_and_resolve_url

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/make", tags=["Internal Make"])

MAX_CALLBACK_BODY_BYTES = 10 * 1024 * 1024  # 10 MB


async def enforce_callback_body_limit(request: Request) -> None:
    """Reject oversized callback payloads with HTTP 413 before JSON parsing."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > MAX_CALLBACK_BODY_BYTES:
                raise AppException(
                    message="Callback payload exceeds the maximum allowed size.",
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    error_code="payload_too_large",
                )
        except ValueError:
            pass
    body = await request.body()
    if len(body) > MAX_CALLBACK_BODY_BYTES:
        raise AppException(
            message="Callback payload exceeds the maximum allowed size.",
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            error_code="payload_too_large",
        )


@dataclass(frozen=True)
class MakeInternalDeps:
    """Server-side dependencies for Make.com internal endpoints."""

    source_repo: SourceRepository
    chunk_repo: ChunkRepository
    scraper: WebScraperService
    settings: Settings


def verify_make_secret(
    x_make_secret: Optional[str] = Header(default=None, alias="X-Make-Secret"),
    settings: Settings = Depends(get_settings),
) -> None:
    """Verify the shared MAKE_WEBHOOK_SECRET using constant-time comparison."""
    expected = settings.make_webhook_secret.strip()
    if not expected:
        raise ConfigurationError(
            "MAKE_WEBHOOK_SECRET is not configured for internal Make endpoints."
        )
    if not x_make_secret or not hmac.compare_digest(x_make_secret.strip(), expected):
        raise UnauthorizedError("Invalid or missing Make webhook secret.")


def get_make_internal_deps(
    settings: Settings = Depends(get_settings),
) -> MakeInternalDeps:
    """Build repositories and SSRF-safe scraper for verified Make.com requests."""
    client = get_supabase_admin_client(settings)
    scraper = WebScraperService(
        user_agent=settings.scraper_user_agent,
        timeout_seconds=settings.scraper_timeout_seconds,
        max_redirects=settings.scraper_max_redirects,
        max_content_bytes=settings.scraper_max_content_bytes,
        max_url_length=settings.scraper_max_url_length,
        respect_robots_txt=settings.scraper_respect_robots_txt,
    )
    return MakeInternalDeps(
        source_repo=SourceRepository(client),
        chunk_repo=ChunkRepository(client),
        scraper=scraper,
        settings=settings,
    )


@router.post(
    "/fetch-url",
    response_model=MakeFetchUrlResponse,
    status_code=status.HTTP_200_OK,
    summary="SSRF-safe URL fetch proxy for Make.com",
    description=(
        "Verify ownership of a user source and fetch its webpage HTML using the "
        "SSRF-hardened WebScraperService (DNS pinning, redirect validation, robots.txt, "
        "and streaming byte limits)."
    ),
)
async def make_fetch_url(
    payload: MakeFetchUrlRequest,
    _: None = Depends(verify_make_secret),
    deps: MakeInternalDeps = Depends(get_make_internal_deps),
) -> MakeFetchUrlResponse:
    source = deps.source_repo.get_by_id(
        source_id=payload.source_id,
        user_id=payload.user_id,
    )
    if source is None:
        raise NotFoundError("Source not found.")

    if source.active_job_id is not None and payload.job_id != source.active_job_id:
        raise ConflictError("Stale or mismatched job_id for this source.")

    validated = validate_and_resolve_url(
        source.url,
        max_length=deps.settings.scraper_max_url_length,
    )

    if source.status == "pending":
        deps.source_repo.update_status(
            source_id=source.id,
            user_id=payload.user_id,
            status="processing",
            error_message=None,
        )

    scraped = await deps.scraper.fetch(validated)
    return MakeFetchUrlResponse(
        job_id=payload.job_id,
        source_id=source.id,
        url=source.url,
        final_url=scraped.final_url,
        domain=scraped.domain,
        content_type=scraped.content_type,
        encoding=scraped.encoding,
        status_code=scraped.status_code,
        html=scraped.html,
    )


@router.post(
    "/callback",
    response_model=MakeCallbackResponse,
    status_code=status.HTTP_200_OK,
    summary="Completion or failure callback from Make.com",
    description=(
        "Receive Make.com processing updates or final chunks + 1536-dim embeddings, "
        "validate ownership and embeddings, and atomically store chunks via replace_source_chunks."
    ),
)
def make_ingest_callback(
    payload: MakeCallbackRequest,
    _: None = Depends(verify_make_secret),
    __: None = Depends(enforce_callback_body_limit),
    deps: MakeInternalDeps = Depends(get_make_internal_deps),
) -> MakeCallbackResponse:
    source = deps.source_repo.get_by_id(
        source_id=payload.source_id,
        user_id=payload.user_id,
    )
    if source is None:
        raise NotFoundError("Source not found.")

    # Reject/ignore stale callbacks from superseded jobs (Job A after Job B started)
    if source.active_job_id is not None and payload.job_id != source.active_job_id:
        logger.info(
            "Ignoring stale Make callback (job_id=%s != active_job_id=%s) for source %s.",
            payload.job_id,
            source.active_job_id,
            source.id,
        )
        return MakeCallbackResponse(
            acknowledged=True,
            source_id=source.id,
            status=source.status,
            chunks_stored=0,
            ignored=True,
        )

    # Strictly idempotent once the active job has already completed
    if source.status == "completed":
        return MakeCallbackResponse(
            acknowledged=True,
            source_id=source.id,
            status="completed",
            chunks_stored=0,
            ignored=True,
        )

    if payload.status == "processing":
        if source.status == "processing":
            return MakeCallbackResponse(
                acknowledged=True,
                source_id=source.id,
                status="processing",
                chunks_stored=0,
                ignored=True,
            )
        deps.source_repo.update_status(
            source_id=source.id,
            user_id=payload.user_id,
            status="processing",
            error_message=None,
        )
        return MakeCallbackResponse(
            acknowledged=True,
            source_id=source.id,
            status="processing",
            chunks_stored=0,
            ignored=False,
        )

    if payload.status == "failed":
        if source.status == "failed":
            return MakeCallbackResponse(
                acknowledged=True,
                source_id=source.id,
                status="failed",
                chunks_stored=0,
                ignored=True,
            )
        preserve_existing = (source.content_hash is not None) or payload.is_reprocess
        if not preserve_existing:
            try:
                deps.chunk_repo.delete_by_source(
                    source_id=source.id,
                    user_id=payload.user_id,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to clean up partial chunks for source %s: %s",
                    source.id,
                    type(exc).__name__,
                )
        err_msg = (payload.error_message or "Make.com ingestion failed.").strip()[:500]
        deps.source_repo.update_status(
            source_id=source.id,
            user_id=payload.user_id,
            status="failed",
            error_message=err_msg,
        )
        return MakeCallbackResponse(
            acknowledged=True,
            source_id=source.id,
            status="failed",
            chunks_stored=0,
            ignored=False,
        )

    # status == "completed"
    normalized_chunks = []
    for chunk in payload.chunks:
        try:
            norm_vec = _l2_normalize(chunk.embedding)
        except EmbeddingError as exc:
            raise ValidationError(
                f"Chunk {chunk.chunk_index} has an invalid zero-norm embedding."
            ) from exc
        normalized_chunks.append(
            {
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "token_count": chunk.token_count,
                "embedding": norm_vec,
                "metadata": chunk.metadata,
            }
        )

    stored = deps.chunk_repo.replace_source_chunks(
        source_id=source.id,
        user_id=payload.user_id,
        chunks=normalized_chunks,
        title=payload.title,
        content_hash=payload.content_hash,
    )
    return MakeCallbackResponse(
        acknowledged=True,
        source_id=source.id,
        status="completed",
        chunks_stored=len(stored),
        ignored=False,
    )
