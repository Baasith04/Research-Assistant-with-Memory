"""URL ingestion orchestration service with chunking and local embeddings."""

import logging
from dataclasses import dataclass
from typing import Literal, Optional
from uuid import UUID, uuid4

from app.core.config import Settings
from app.core.exceptions import AppException, ConfigurationError, ConflictError, NotFoundError
from app.models.database import SourceRecord
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.source_repository import SourceRepository
from app.services.chunker import TextChunkerService
from app.services.content_extractor import ContentExtractorService
from app.services.embedding_service import EmbeddingService
from app.services.make_client import MakeWebhookClient
from app.services.scraper import WebScraperService
from app.services.text_cleaner import TextCleanerService
from app.services.url_validator import validate_and_resolve_url

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    """Outcome of ingesting or reprocessing a URL source."""

    source: SourceRecord
    chunks_created: int
    unchanged: bool = False
    job_id: Optional[UUID] = None
    queued: bool = False


class IngestionService:
    """Coordinates URL validation, scraping, extraction, cleaning, chunking, and persistence."""

    def __init__(
        self,
        *,
        source_repo: SourceRepository,
        chunk_repo: ChunkRepository,
        scraper: WebScraperService,
        extractor: Optional[ContentExtractorService] = None,
        cleaner: Optional[TextCleanerService] = None,
        chunker: Optional[TextChunkerService] = None,
        embedder: Optional[EmbeddingService] = None,
        make_client: Optional[MakeWebhookClient] = None,
        make_enabled: bool = False,
        max_url_length: int = 2048,
    ) -> None:
        self._source_repo = source_repo
        self._chunk_repo = chunk_repo
        self._scraper = scraper
        self._extractor = extractor or ContentExtractorService()
        self._cleaner = cleaner or TextCleanerService()
        self._chunker = chunker or TextChunkerService()
        self._embedder = embedder or EmbeddingService()
        self._make_client = make_client
        self._make_enabled = make_enabled
        self._max_url_length = max_url_length

    @classmethod
    def from_settings(
        cls,
        *,
        source_repo: SourceRepository,
        chunk_repo: ChunkRepository,
        settings: Settings,
    ) -> "IngestionService":
        """Build an IngestionService configured from application Settings."""
        scraper = WebScraperService(
            user_agent=settings.scraper_user_agent,
            timeout_seconds=settings.scraper_timeout_seconds,
            max_redirects=settings.scraper_max_redirects,
            max_content_bytes=settings.scraper_max_content_bytes,
            max_url_length=settings.scraper_max_url_length,
            respect_robots_txt=settings.scraper_respect_robots_txt,
        )
        chunker = TextChunkerService(
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
            min_chunk_tokens=settings.chunk_min_tokens,
        )
        embedder = EmbeddingService(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_embedding_model,
            dimensions=settings.gemini_embedding_dimensions,
            batch_size=settings.gemini_embedding_batch_size,
            timeout_seconds=settings.gemini_embedding_timeout_seconds,
            max_retries=settings.gemini_embedding_max_retries,
        )
        make_client = (
            MakeWebhookClient.from_settings(settings)
            if settings.make_ingest_enabled
            else None
        )
        return cls(
            source_repo=source_repo,
            chunk_repo=chunk_repo,
            scraper=scraper,
            chunker=chunker,
            embedder=embedder,
            make_client=make_client,
            make_enabled=settings.make_ingest_enabled,
            max_url_length=settings.scraper_max_url_length,
        )

    async def ingest_url(self, *, user_id: UUID, url: str) -> IngestionResult:
        """Ingest a new URL for the authenticated user."""
        validated = validate_and_resolve_url(url, max_length=self._max_url_length)

        existing = self._source_repo.get_by_url(user_id=user_id, url=validated.normalized_url)
        if existing is not None:
            raise ConflictError(
                message="This URL has already been submitted. Use the reprocess endpoint to update it.",
                details={"source_id": str(existing.id), "status": existing.status},
            )

        job_id = uuid4()
        source = self._source_repo.create(
            user_id=user_id,
            url=validated.normalized_url,
            domain=validated.domain,
            status="pending",
            active_job_id=job_id,
        )
        if self._make_enabled:
            await self._dispatch_make_ingest(
                source=source,
                user_id=user_id,
                url=validated.normalized_url,
                job_id=job_id,
                mode="ingest",
                preserve_existing_chunks=False,
            )
            return IngestionResult(
                source=source,
                chunks_created=0,
                unchanged=False,
                job_id=job_id,
                queued=True,
            )
        return await self._process_source(source=source, user_id=user_id, validated_url=validated)

    async def reprocess_source(self, *, user_id: UUID, source_id: UUID) -> IngestionResult:
        """Re-fetch and re-chunk an existing user-owned source if content changed."""
        existing = self._source_repo.get_by_id(source_id=source_id, user_id=user_id)
        if existing is None:
            raise NotFoundError("Source not found.")

        validated = validate_and_resolve_url(existing.url, max_length=self._max_url_length)
        job_id = uuid4()
        if self._make_enabled:
            updated = self._source_repo.update_status(
                source_id=existing.id,
                user_id=user_id,
                status="pending",
                active_job_id=job_id,
                error_message=None,
            )
            target_source = updated or existing
            await self._dispatch_make_ingest(
                source=target_source,
                user_id=user_id,
                url=validated.normalized_url,
                job_id=job_id,
                mode="reprocess",
                preserve_existing_chunks=(existing.content_hash is not None),
            )
            return IngestionResult(
                source=target_source,
                chunks_created=0,
                unchanged=False,
                job_id=job_id,
                queued=True,
            )
        return await self._process_source(
            source=existing,
            user_id=user_id,
            validated_url=validated,
            previous_hash=existing.content_hash,
            active_job_id=job_id,
        )

    async def _dispatch_make_ingest(
        self,
        *,
        source: SourceRecord,
        user_id: UUID,
        url: str,
        job_id: UUID,
        mode: Literal["ingest", "reprocess"],
        preserve_existing_chunks: bool,
    ) -> None:
        if self._make_client is None:
            exc = ConfigurationError(
                "Make integration is enabled, but MakeWebhookClient is not configured."
            )
            self._cleanup_and_mark_failed(
                source.id,
                user_id,
                exc.message,
                preserve_existing_chunks=preserve_existing_chunks,
            )
            raise exc
        try:
            await self._make_client.dispatch_ingest(
                job_id=job_id,
                source_id=source.id,
                user_id=user_id,
                url=url,
                mode=mode,
            )
        except AppException as exc:
            self._cleanup_and_mark_failed(
                source.id,
                user_id,
                exc.message,
                preserve_existing_chunks=preserve_existing_chunks,
            )
            raise
        except Exception as exc:
            logger.exception("Unexpected Make dispatch failure for source %s: %s", source.id, exc)
            self._cleanup_and_mark_failed(
                source.id,
                user_id,
                "Unexpected error while dispatching URL to Make.com.",
                preserve_existing_chunks=preserve_existing_chunks,
            )
            raise

    async def _process_source(
        self,
        *,
        source: SourceRecord,
        user_id: UUID,
        validated_url,
        previous_hash: Optional[str] = None,
        active_job_id: Optional[UUID] = None,
    ) -> IngestionResult:
        update_kwargs: dict[str, object] = {"error_message": None}
        if active_job_id is not None:
            update_kwargs["active_job_id"] = active_job_id
        self._source_repo.update_status(
            source_id=source.id,
            user_id=user_id,
            status="processing",
            **update_kwargs,  # type: ignore[arg-type]
        )

        try:
            scraped = await self._scraper.fetch(validated_url)
            extracted = self._extractor.extract(
                html=scraped.html,
                url=scraped.final_url,
                domain=scraped.domain,
                content_type=scraped.content_type,
            )
            cleaned = self._cleaner.clean(extracted.raw_text)

            # Skip chunk regeneration if content hash is unchanged on a completed source
            if (
                previous_hash is not None
                and source.status == "completed"
                and cleaned.content_hash == previous_hash
            ):
                updated = self._source_repo.update_status(
                    source_id=source.id,
                    user_id=user_id,
                    status="completed",
                    title=extracted.title or source.title,
                    content_hash=cleaned.content_hash,
                    error_message=None,
                )
                existing_chunks = self._chunk_repo.list_by_source(
                    source_id=source.id, user_id=user_id
                )
                return IngestionResult(
                    source=updated or source,
                    chunks_created=len(existing_chunks),
                    unchanged=True,
                )

            chunks = self._chunker.chunk(
                text=cleaned.text,
                source_url=scraped.final_url,
                source_title=extracted.title,
                domain=scraped.domain,
                extra_metadata=extracted.metadata,
            )

            embeddings = self._embedder.embed_documents([c.content for c in chunks])

            # Atomically replace chunks + embeddings and mark source completed in one DB transaction
            chunk_payloads = [
                {
                    "chunk_index": c.chunk_index,
                    "content": c.content,
                    "token_count": c.token_count,
                    "embedding": emb,
                    "metadata": c.metadata,
                }
                for c, emb in zip(chunks, embeddings)
            ]
            stored_chunks = self._chunk_repo.replace_source_chunks(
                source_id=source.id,
                user_id=user_id,
                chunks=chunk_payloads,
                title=extracted.title,
                content_hash=cleaned.content_hash,
            )

            updated_source = self._source_repo.get_by_id(
                source_id=source.id, user_id=user_id
            )
            return IngestionResult(
                source=updated_source or source,
                chunks_created=len(stored_chunks),
                unchanged=False,
            )

        except AppException as exc:
            self._cleanup_and_mark_failed(
                source.id,
                user_id,
                exc.message,
                preserve_existing_chunks=(previous_hash is not None),
            )
            raise
        except Exception as exc:
            logger.exception("Unexpected ingestion failure for source %s: %s", source.id, exc)
            self._cleanup_and_mark_failed(
                source.id,
                user_id,
                "Unexpected error while processing URL.",
                preserve_existing_chunks=(previous_hash is not None),
            )
            raise

    def _cleanup_and_mark_failed(
        self,
        source_id: UUID,
        user_id: UUID,
        error_message: str,
        *,
        preserve_existing_chunks: bool = False,
    ) -> None:
        """Record failure status; only clean up chunks when not preserving prior atomic state."""
        if not preserve_existing_chunks:
            try:
                self._chunk_repo.delete_by_source(source_id=source_id, user_id=user_id)
            except Exception as cleanup_exc:
                logger.warning(
                    "Failed to clean up partial chunks for source %s: %s",
                    source_id,
                    cleanup_exc,
                )
        try:
            self._source_repo.update_status(
                source_id=source_id,
                user_id=user_id,
                status="failed",
                error_message=error_message[:500],
            )
        except Exception as status_exc:
            logger.warning(
                "Failed to mark source %s as failed: %s", source_id, status_exc
            )

    def list_sources(
        self, *, user_id: UUID, limit: int = 50, offset: int = 0
    ) -> list[SourceRecord]:
        return self._source_repo.list_by_user(user_id=user_id, limit=limit, offset=offset)

    def get_source(self, *, user_id: UUID, source_id: UUID) -> tuple[SourceRecord, int]:
        source = self._source_repo.get_by_id(source_id=source_id, user_id=user_id)
        if source is None:
            raise NotFoundError("Source not found.")
        chunks = self._chunk_repo.list_by_source(source_id=source_id, user_id=user_id)
        return source, len(chunks)

    def delete_source(self, *, user_id: UUID, source_id: UUID) -> None:
        deleted = self._source_repo.delete(source_id=source_id, user_id=user_id)
        if not deleted:
            raise NotFoundError("Source not found.")
