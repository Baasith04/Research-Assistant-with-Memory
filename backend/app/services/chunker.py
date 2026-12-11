"""Content chunking service with configurable token size, overlap, and metadata."""

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import tiktoken

logger = logging.getLogger(__name__)

_HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class TextChunk:
    """A single chunk ready for storage and future embedding."""

    chunk_index: int
    content: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


class TokenCounter:
    """Counts tokens using tiktoken cl100k_base with an offline fallback."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._encoding = None
        try:
            self._encoding = tiktoken.get_encoding(encoding_name)
        except Exception as exc:
            logger.warning(
                "Falling back to approximate token counting (%s): %s",
                encoding_name,
                exc,
            )

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            return len(self._encoding.encode(text))
        # Deterministic approximation (~1.3 tokens per word) when BPE cache is unavailable
        return max(1, int(len(text.split()) * 1.3))


class TextChunkerService:
    """Splits cleaned text into semantically coherent chunks with overlap."""

    def __init__(
        self,
        *,
        chunk_size_tokens: int = 500,
        chunk_overlap_tokens: int = 75,
        min_chunk_tokens: int = 40,
        token_counter: Optional[TokenCounter] = None,
    ) -> None:
        if chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens.")
        self._chunk_size = chunk_size_tokens
        self._overlap = chunk_overlap_tokens
        self._min_tokens = min_chunk_tokens
        self._counter = token_counter or TokenCounter()

    def _split_long_paragraph(self, paragraph: str) -> list[str]:
        """Split an oversized paragraph along sentence boundaries, or words as last resort."""
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
        if len(sentences) <= 1:
            words = paragraph.split()
            pieces: list[str] = []
            current: list[str] = []
            for word in words:
                candidate = " ".join([*current, word])
                if current and self._counter.count(candidate) > self._chunk_size:
                    pieces.append(" ".join(current))
                    current = [word]
                else:
                    current.append(word)
            if current:
                pieces.append(" ".join(current))
            return pieces

        pieces = []
        current_sents: list[str] = []
        for sent in sentences:
            if self._counter.count(sent) > self._chunk_size:
                if current_sents:
                    pieces.append(" ".join(current_sents))
                    current_sents = []
                pieces.extend(self._split_long_paragraph(sent))
                continue

            candidate = " ".join([*current_sents, sent])
            if current_sents and self._counter.count(candidate) > self._chunk_size:
                pieces.append(" ".join(current_sents))
                current_sents = [sent]
            else:
                current_sents.append(sent)

        if current_sents:
            pieces.append(" ".join(current_sents))
        return pieces

    def _build_overlap_units(self, units: list[str]) -> list[str]:
        """Select trailing units whose combined token count fits within overlap budget."""
        if self._overlap <= 0 or not units:
            return []
        selected: list[str] = []
        total = 0
        for unit in reversed(units):
            t = self._counter.count(unit)
            if selected and total + t > self._overlap:
                break
            if t <= self._overlap:
                selected.insert(0, unit)
                total += t
            else:
                break
        return selected

    def chunk(
        self,
        *,
        text: str,
        source_url: str,
        source_title: Optional[str] = None,
        domain: Optional[str] = None,
        extra_metadata: Optional[dict[str, Any]] = None,
    ) -> list[TextChunk]:
        if not text.strip():
            return []

        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        units_with_headings: list[tuple[Optional[str], str]] = []
        current_heading: Optional[str] = None

        for para in paragraphs:
            match = _HEADING_LINE_RE.match(para)
            if match:
                current_heading = match.group(2).strip()
                units_with_headings.append((current_heading, para))
            elif self._counter.count(para) > self._chunk_size:
                for sub in self._split_long_paragraph(para):
                    units_with_headings.append((current_heading, sub))
            else:
                units_with_headings.append((current_heading, para))

        raw_chunks: list[tuple[Optional[str], list[str]]] = []
        current_units: list[str] = []
        chunk_heading: Optional[str] = None

        for heading, unit in units_with_headings:
            if not current_units:
                chunk_heading = heading

            candidate_text = "\n\n".join([*current_units, unit])
            if current_units and self._counter.count(candidate_text) > self._chunk_size:
                raw_chunks.append((chunk_heading, current_units))
                overlap_units = self._build_overlap_units(current_units)
                current_units = [*overlap_units, unit]
                chunk_heading = heading
            else:
                current_units.append(unit)
                if chunk_heading is None and heading is not None:
                    chunk_heading = heading

        if current_units:
            raw_chunks.append((chunk_heading, current_units))

        # Merge tiny trailing chunk into the previous chunk if it fits safely
        if len(raw_chunks) >= 2:
            last_heading, last_units = raw_chunks[-1]
            last_text = "\n\n".join(last_units)
            if self._counter.count(last_text) < self._min_tokens:
                prev_heading, prev_units = raw_chunks[-2]
                merged_text = "\n\n".join([*prev_units, *last_units])
                if self._counter.count(merged_text) <= int(self._chunk_size * 1.2):
                    raw_chunks[-2] = (prev_heading or last_heading, [*prev_units, *last_units])
                    raw_chunks.pop()

        base_meta = dict(extra_metadata or {})
        results: list[TextChunk] = []
        for idx, (heading, units) in enumerate(raw_chunks):
            chunk_text = "\n\n".join(units).strip()
            token_count = self._counter.count(chunk_text)
            metadata = {
                **base_meta,
                "source_url": source_url,
                "source_title": source_title,
                "domain": domain,
                "heading": heading,
                "chunk_index": idx,
            }
            results.append(
                TextChunk(
                    chunk_index=idx,
                    content=chunk_text,
                    token_count=token_count,
                    metadata=metadata,
                )
            )
        return results
