"""Multi-source comparison retrieval service (Phase 8A)."""

from dataclasses import dataclass
from typing import Optional
from uuid import UUID

from app.core.config import Settings
from app.core.exceptions import NotFoundError, ValidationError
from app.models.database import ChunkSearchResult, SourceRecord
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.source_repository import SourceRepository
from app.schemas.comparisons import (
    ComparisonChunkItem,
    ComparisonRetrieveResponse,
    ComparisonSourceGroup,
    ComparisonSourceMetadata,
)
from app.services.citation_service import _build_excerpt
from app.services.embedding_service import EmbeddingService


@dataclass(frozen=True)
class RetrievedComparisonContext:
    """Validated sources and full retrieved chunks grouped by source."""

    topic: str
    ordered_sources: list[SourceRecord]
    chunks_by_source: dict[UUID, list[ChunkSearchResult]]
    sources_without_results: list[UUID]

    @property
    def all_chunks(self) -> list[ChunkSearchResult]:
        combined: list[ChunkSearchResult] = []
        for src in self.ordered_sources:
            combined.extend(self.chunks_by_source.get(src.id, []))
        return combined


class ComparisonRetrievalService:
    """Validates selected sources and retrieves per-source relevant chunks for comparison."""

    def __init__(
        self,
        *,
        source_repo: SourceRepository,
        chunk_repo: ChunkRepository,
        embedder: EmbeddingService,
        default_match_threshold: float = 0.45,
    ) -> None:
        self._source_repo = source_repo
        self._chunk_repo = chunk_repo
        self._embedder = embedder
        self._default_match_threshold = default_match_threshold

    @classmethod
    def from_settings(
        cls,
        *,
        source_repo: SourceRepository,
        chunk_repo: ChunkRepository,
        settings: Settings,
    ) -> "ComparisonRetrievalService":
        embedder = EmbeddingService(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_embedding_model,
            dimensions=settings.gemini_embedding_dimensions,
            batch_size=settings.gemini_embedding_batch_size,
            timeout_seconds=settings.gemini_embedding_timeout_seconds,
            max_retries=settings.gemini_embedding_max_retries,
        )
        return cls(
            source_repo=source_repo,
            chunk_repo=chunk_repo,
            embedder=embedder,
            default_match_threshold=settings.rag_match_threshold,
        )

    def retrieve_raw_chunks(
        self,
        *,
        user_id: UUID,
        topic: str,
        source_ids: list[UUID],
        max_chunks_per_source: int = 4,
        match_threshold: Optional[float] = None,
    ) -> RetrievedComparisonContext:
        cleaned_topic = topic.strip()
        if not cleaned_topic:
            raise ValidationError("Topic must not be empty.")
        if len(source_ids) < 2:
            raise ValidationError("At least two distinct source IDs are required.")
        if len(set(source_ids)) != len(source_ids):
            raise ValidationError("Duplicate source IDs are not allowed.")
        if max_chunks_per_source < 1 or max_chunks_per_source > 20:
            raise ValidationError("max_chunks_per_source must be between 1 and 20.")

        threshold = (
            self._default_match_threshold
            if match_threshold is None
            else match_threshold
        )
        if not 0.0 <= threshold <= 1.0:
            raise ValidationError("match_threshold must be between 0.0 and 1.0.")

        # Ownership & existence check: return uniform 404 without leaking other users' IDs.
        found_sources = self._source_repo.get_by_ids(
            source_ids=source_ids, user_id=user_id
        )
        source_map: dict[UUID, SourceRecord] = {
            src.id: src for src in found_sources if src.user_id == user_id
        }
        if len(source_map) != len(source_ids):
            raise NotFoundError("One or more selected sources were not found.")

        ordered_sources: list[SourceRecord] = []
        for sid in source_ids:
            src = source_map[sid]
            if src.status != "completed":
                raise ValidationError(
                    f"Source {sid} has not completed ingestion (status: {src.status})."
                )
            ordered_sources.append(src)

        query_embedding = self._embedder.embed_query(cleaned_topic)

        chunks_by_source: dict[UUID, list[ChunkSearchResult]] = {}
        sources_without_results: list[UUID] = []

        for src in ordered_sources:
            raw_matches = self._chunk_repo.search_similar(
                user_id=user_id,
                query_embedding=query_embedding,
                match_threshold=threshold,
                match_count=max_chunks_per_source,
                source_ids=[src.id],
            )
            scoped_matches = [
                match
                for match in raw_matches
                if match.source_id == src.id and match.user_id == user_id
            ][:max_chunks_per_source]
            chunks_by_source[src.id] = scoped_matches
            if not scoped_matches:
                sources_without_results.append(src.id)

        return RetrievedComparisonContext(
            topic=cleaned_topic,
            ordered_sources=ordered_sources,
            chunks_by_source=chunks_by_source,
            sources_without_results=sources_without_results,
        )

    def retrieve_for_comparison(
        self,
        *,
        user_id: UUID,
        topic: str,
        source_ids: list[UUID],
        max_chunks_per_source: int = 4,
        match_threshold: Optional[float] = None,
    ) -> ComparisonRetrieveResponse:
        ctx = self.retrieve_raw_chunks(
            user_id=user_id,
            topic=topic,
            source_ids=source_ids,
            max_chunks_per_source=max_chunks_per_source,
            match_threshold=match_threshold,
        )

        selected_metadata = [
            ComparisonSourceMetadata(
                source_id=src.id,
                title=src.title,
                url=src.url,
                domain=src.domain,
                status=src.status,
            )
            for src in ctx.ordered_sources
        ]

        chunk_groups: list[ComparisonSourceGroup] = []
        total_chunks = 0

        for src in ctx.ordered_sources:
            scoped_matches = ctx.chunks_by_source.get(src.id, [])
            items = [
                ComparisonChunkItem(
                    chunk_id=match.chunk_id,
                    source_id=src.id,
                    source_title=match.source_title or src.title,
                    source_url=match.source_url or src.url,
                    chunk_index=match.chunk_index,
                    similarity=round(float(match.similarity), 4),
                    excerpt=_build_excerpt(match.content),
                )
                for match in scoped_matches
            ]

            total_chunks += len(items)
            chunk_groups.append(
                ComparisonSourceGroup(
                    source_id=src.id,
                    source_title=src.title,
                    source_url=src.url,
                    chunk_count=len(items),
                    chunks=items,
                )
            )

        return ComparisonRetrieveResponse(
            topic=ctx.topic,
            selected_sources=selected_metadata,
            chunk_groups=chunk_groups,
            total_chunks=total_chunks,
            sources_without_results=ctx.sources_without_results,
        )
