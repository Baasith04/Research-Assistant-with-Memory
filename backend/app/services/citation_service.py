"""Citation validation and formatting service."""

import re
from typing import Optional
from uuid import UUID

from app.models.database import ChunkSearchResult
from app.schemas.chat import CitationResponse

DEFAULT_EXCERPT_MAX_CHARS = 280

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was",
        "were", "have", "has", "had", "not", "but", "you", "your", "can",
        "all", "use", "using", "used", "into", "also", "when", "what",
        "which", "who", "how", "does", "did", "will", "would", "could",
        "should", "about", "more", "than", "then", "they", "their", "there",
        "been", "being", "only", "some", "such", "each", "other", "over",
        "may", "its", "it's", "our", "out", "one", "two", "any", "per",
    }
)


def _extract_meaningful_terms(text: str) -> list[str]:
    """Extract deduplicated lowercase keywords of length >= 3, excluding stopwords."""
    tokens = re.findall(r"[A-Za-z0-9_]{3,}", text.lower())
    seen: set[str] = set()
    terms: list[str] = []
    for tok in tokens:
        if tok in _STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        terms.append(tok)
    return terms


def _format_window(compact: str, start: int, max_chars: int) -> str:
    """Format a word-boundary-trimmed window from compact[start:] within max_chars."""
    if max_chars <= 0:
        return ""
    if max_chars <= 3:
        return compact[start : start + max_chars]

    prefix = "..." if start > 0 else ""
    remaining = max_chars - len(prefix)

    if start + remaining >= len(compact):
        return f"{prefix}{compact[start:].strip()}"

    slice_limit = max(1, remaining - 3)
    raw_slice = compact[start : start + slice_limit]
    next_char = compact[start + slice_limit] if start + slice_limit < len(compact) else " "

    if next_char == " ":
        segment = raw_slice.rstrip()
    else:
        trimmed = raw_slice.rsplit(" ", 1)[0].strip()
        segment = trimmed or raw_slice.strip()

    return f"{prefix}{segment}..."


def _build_excerpt(
    content: str,
    max_chars: int = DEFAULT_EXCERPT_MAX_CHARS,
    *,
    reference_text: Optional[str] = None,
) -> str:
    """Return a clean, word-boundary-trimmed excerpt, preferring passages matching reference_text."""
    compact = " ".join(content.split())
    if len(compact) <= max_chars:
        return compact

    if not reference_text or not reference_text.strip():
        return _format_window(compact, 0, max_chars)

    terms = _extract_meaningful_terms(reference_text)
    if not terms:
        return _format_window(compact, 0, max_chars)

    pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b",
        re.IGNORECASE,
    )
    matches = list(pattern.finditer(compact))
    if not matches:
        return _format_window(compact, 0, max_chars)

    best_score: tuple[int, int, int] = (-1, -1, 0)
    best_start = 0
    lookback = min(60, max(0, (max_chars - 6) // 3))

    for match in matches:
        raw_start = max(0, match.start() - lookback)
        if raw_start > 0:
            space_idx = compact.find(" ", raw_start)
            start = space_idx + 1 if space_idx != -1 and space_idx < match.start() else match.start()
        else:
            start = 0

        prefix_len = 3 if start > 0 else 0
        budget = max(1, max_chars - prefix_len - 3)
        end = min(len(compact), start + budget)
        window_matches = [m for m in matches if start <= m.start() < end]
        distinct_terms = len({m.group(0).lower() for m in window_matches})
        total_hits = len(window_matches)
        score = (distinct_terms, total_hits, -start)
        if score > best_score:
            best_score = score
            best_start = start

    return _format_window(compact, best_start, max_chars)


class CitationService:
    """Validates and builds citations strictly from retrieved database chunks."""

    @staticmethod
    def build_citations(
        *,
        chunks: list[ChunkSearchResult],
        cited_indices: list[int],
        insufficient_context: bool,
        answer: Optional[str] = None,
    ) -> list[CitationResponse]:
        """Construct deduplicated CitationResponse items from explicitly cited chunks."""
        if insufficient_context or not chunks or not cited_indices:
            return []

        valid_indices: list[int] = []
        seen_indices: set[int] = set()
        for idx in cited_indices:
            if (
                isinstance(idx, int)
                and not isinstance(idx, bool)
                and 0 <= idx < len(chunks)
                and idx not in seen_indices
            ):
                seen_indices.add(idx)
                valid_indices.append(idx)

        if not valid_indices:
            return []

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
                    excerpt=_build_excerpt(chunk.content, reference_text=answer),
                )
            )
        return citations
