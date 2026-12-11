"""Citation validation and formatting service."""

from uuid import UUID

from app.models.database import ChunkSearchResult
from app.schemas.chat import CitationResponse

DEFAULT_EXCERPT_MAX_CHARS = 280


def _build_excerpt(content: str, max_chars: int = DEFAULT_EXCERPT_MAX_CHARS) -> str:
    """Return a clean, word-boundary-trimmed excerpt from chunk text."""
    compact = " ".join(content.split())
    if len(compact) <= max_chars:
        return compact
    trimmed = compact[:max_chars].rsplit(" ", 1)[0].strip()
    return f"{trimmed or compact[:max_chars]}..."


class CitationService:
    """Validates and builds citations strictly from retrieved database chunks."""

    @staticmethod
    def build_citations(
        *,
        chunks: list[ChunkSearchResult],
        cited_indices: list[int],
        insufficient_context: bool,
    ) -> list[CitationResponse]:
        """Construct deduplicated CitationResponse items from retrieved chunks."""
        if insufficient_context or not chunks:
            return []

        valid_indices: list[int] = []
        seen_indices: set[int] = set()
        for idx in cited_indices:
            if isinstance(idx, int) and 0 <= idx < len(chunks) and idx not in seen_indices:
                seen_indices.add(idx)
                valid_indices.append(idx)

        # If model answered with sufficient context but omitted indices, cite top retrieved chunks
        if not valid_indices:
            valid_indices = list(range(len(chunks)))

        citations: list[CitationResponse] = []
        seen_chunk_ids: set[UUID] = set()
        for idx in valid_indices:
            chunk = chunks[idx]
            if chunk.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk.chunk_id)
            citations.append(
                CitationResponse(
                    chunk_id=chunk.chunk_id,
                    source_id=chunk.source_id,
                    source_title=chunk.source_title,
                    source_url=chunk.source_url,
                    similarity=round(float(chunk.similarity), 4),
                    excerpt=_build_excerpt(chunk.content),
                )
            )
        return citations
