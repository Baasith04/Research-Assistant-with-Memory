"""Google Gemini embedding service using the official google-genai SDK."""

import logging
import math
import time
from functools import lru_cache
from typing import Any, Literal, Optional

from fastapi import status
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.core.exceptions import AppException, ConfigurationError, ValidationError

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_GEMINI_EMBEDDING_DIMENSIONS = 1536
TASK_RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_RETRIEVAL_QUERY = "RETRIEVAL_QUERY"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

EmbeddingTaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


class EmbeddingError(AppException):
    """Raised when Gemini embedding generation fails."""

    def __init__(
        self,
        message: str = "Failed to generate embeddings.",
        status_code: int = status.HTTP_502_BAD_GATEWAY,
        details: Any = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            error_code="embedding_error",
            details=details,
        )


@lru_cache(maxsize=4)
def _get_gemini_client(api_key: str, timeout_ms: int) -> genai.Client:
    """Create and cache a reusable Google Gen AI client."""
    return genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(timeout=timeout_ms),
    )


def _l2_normalize(vector: list[float]) -> list[float]:
    """Return L2-normalized vector for cosine similarity."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0.0:
        raise EmbeddingError("Generated embedding has zero norm and cannot be normalized.")
    return [v / norm for v in vector]


class EmbeddingService:
    """Generates 1536-dimensional embeddings using Google Gemini gemini-embedding-001."""

    def __init__(
        self,
        *,
        api_key: str = "",
        model_name: str = DEFAULT_GEMINI_EMBEDDING_MODEL,
        dimensions: int = DEFAULT_GEMINI_EMBEDDING_DIMENSIONS,
        batch_size: int = 32,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        normalize: bool = True,
        client: Optional[Any] = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._model_name = model_name
        self._dimensions = dimensions
        self._batch_size = max(1, batch_size)
        self._timeout_ms = max(1000, int(timeout_seconds * 1000))
        self._max_retries = max(0, max_retries)
        self._retry_base_delay = max(0.0, retry_base_delay)
        self._normalize = normalize
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise ConfigurationError(
                "GEMINI_API_KEY is not configured. Set it in backend/.env before generating embeddings."
            )
        self._client = _get_gemini_client(self._api_key, self._timeout_ms)
        return self._client

    def _embed_batch_with_retry(
        self,
        texts: list[str],
        *,
        task_type: EmbeddingTaskType,
    ) -> list[list[float]]:
        client = self._get_client()
        config = genai_types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self._dimensions,
        )

        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                response = client.models.embed_content(
                    model=self._model_name,
                    contents=texts,
                    config=config,
                )
                raw_embeddings = getattr(response, "embeddings", None)
                if not raw_embeddings or len(raw_embeddings) != len(texts):
                    raise EmbeddingError(
                        "Gemini embedding response count did not match input batch size."
                    )

                vectors: list[list[float]] = []
                for item in raw_embeddings:
                    values = [float(x) for x in (getattr(item, "values", None) or [])]
                    if len(values) != self._dimensions:
                        raise EmbeddingError(
                            f"Expected {self._dimensions}-dimensional embedding, got {len(values)}."
                        )
                    if self._normalize:
                        values = _l2_normalize(values)
                    vectors.append(values)
                return vectors

            except EmbeddingError:
                raise
            except genai_errors.APIError as exc:
                last_exc = exc
                code = getattr(exc, "code", None)
                if code in RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                    delay = self._retry_base_delay * (2**attempt)
                    logger.warning(
                        "Gemini embedding API returned %s; retrying in %.1fs (%d/%d).",
                        code,
                        delay,
                        attempt + 1,
                        self._max_retries,
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue

                if code == 429:
                    raise EmbeddingError(
                        "Gemini embedding API rate limit exceeded. Please try again later.",
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    ) from exc
                raise EmbeddingError(
                    f"Gemini embedding API error (HTTP {code or 'unknown'})."
                ) from exc
            except Exception as exc:
                last_exc = exc
                logger.error("Unexpected Gemini embedding error: %s", exc)
                raise EmbeddingError("Failed to generate Gemini embeddings.") from exc

        raise EmbeddingError(
            "Gemini embedding API failed after maximum retries."
        ) from last_exc

    def embed_batch(
        self,
        texts: list[str],
        *,
        task_type: EmbeddingTaskType = TASK_RETRIEVAL_DOCUMENT,
    ) -> list[list[float]]:
        """Generate 1536-dim embeddings in batches for non-empty texts."""
        if not texts:
            return []

        cleaned: list[str] = []
        for idx, item in enumerate(texts):
            if not isinstance(item, str) or not item.strip():
                raise ValidationError(f"Chunk at index {idx} is empty and cannot be embedded.")
            cleaned.append(item.strip())

        all_vectors: list[list[float]] = []
        for start in range(0, len(cleaned), self._batch_size):
            batch = cleaned[start : start + self._batch_size]
            all_vectors.extend(self._embed_batch_with_retry(batch, task_type=task_type))
        return all_vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate RETRIEVAL_DOCUMENT embeddings for ingested document chunks."""
        return self.embed_batch(texts, task_type=TASK_RETRIEVAL_DOCUMENT)

    def embed_query(self, query: str) -> list[float]:
        """Generate a RETRIEVAL_QUERY embedding for a user search question."""
        if not isinstance(query, str) or not query.strip():
            raise ValidationError("Query text for embedding must be a non-empty string.")
        return self.embed_batch([query], task_type=TASK_RETRIEVAL_QUERY)[0]
