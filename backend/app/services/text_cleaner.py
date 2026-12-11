"""Text cleaning, normalization, and content hashing service."""

import hashlib
import re
import unicodedata
from dataclasses import dataclass

from app.core.exceptions import UnprocessableContentError

MIN_MEANINGFUL_TEXT_CHARS = 25

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HORIZONTAL_WS_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class CleanedContent:
    """Normalized text and SHA-256 content hash."""

    text: str
    content_hash: str
    char_count: int


class TextCleanerService:
    """Cleans and normalizes extracted webpage text without stripping punctuation."""

    def __init__(self, min_chars: int = MIN_MEANINGFUL_TEXT_CHARS) -> None:
        self._min_chars = min_chars

    def clean(self, raw_text: str) -> CleanedContent:
        if not raw_text:
            raise UnprocessableContentError(
                "No meaningful text content could be extracted from the webpage."
            )

        text = unicodedata.normalize("NFKC", raw_text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = _CONTROL_CHARS_RE.sub("", text)

        cleaned_lines: list[str] = []
        for line in text.split("\n"):
            normalized_line = _HORIZONTAL_WS_RE.sub(" ", line).strip()
            cleaned_lines.append(normalized_line)

        text = "\n".join(cleaned_lines)
        text = _MULTI_NEWLINE_RE.sub("\n\n", text).strip()

        if len(text) < self._min_chars:
            raise UnprocessableContentError(
                "Extracted webpage content is too short or empty to index."
            )

        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return CleanedContent(
            text=text,
            content_hash=content_hash,
            char_count=len(text),
        )
