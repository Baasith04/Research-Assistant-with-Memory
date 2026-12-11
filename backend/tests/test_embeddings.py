"""Tests for Phase 4: Google Gemini embeddings (gemini-embedding-001, 1536 dims)."""

import math
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import httpx
import pytest
from google.genai import errors as genai_errors

from app.core.exceptions import ConfigurationError, ValidationError
from app.models.database import DocumentChunkRecord, SourceRecord
from app.repositories.chunk_repository import ChunkRepository
from app.services.content_extractor import ContentExtractorService
from app.services.embedding_service import (
    DEFAULT_GEMINI_EMBEDDING_DIMENSIONS,
    DEFAULT_GEMINI_EMBEDDING_MODEL,
    TASK_RETRIEVAL_DOCUMENT,
    TASK_RETRIEVAL_QUERY,
    EmbeddingError,
    EmbeddingService,
    _get_gemini_client,
)
from app.services.ingestion_service import IngestionService
from app.services.scraper import WebScraperService
from app.services.text_cleaner import TextCleanerService

SAMPLE_HTML = """<!DOCTYPE html>
<html>
<head><title>Gemini Embeddings Guide</title></head>
<body>
<main><article>
<h1>Gemini Embeddings Guide</h1>
<p>Google Gemini gemini-embedding-001 produces 1536-dimensional vectors for semantic retrieval.</p>
<p>Using RETRIEVAL_DOCUMENT and RETRIEVAL_QUERY optimizes asymmetric search in pgvector.</p>
</article></main>
</body>
</html>"""


def _make_fake_client(dim: int = 1536, scale: float = 2.0, zero: bool = False):
    """Build a mocked google.genai.Client recording model/contents/config calls."""
    calls: list[dict] = []

    def embed_content(*, model, contents, config):
        calls.append({"model": model, "contents": list(contents), "config": config})
        embeddings = []
        for idx, _text in enumerate(contents):
            if zero:
                vals = [0.0] * dim
            else:
                vals = [float(idx + 1) * scale] + [0.0] * (dim - 1)
            embeddings.append(SimpleNamespace(values=vals))
        return SimpleNamespace(embeddings=embeddings)

    client = MagicMock()
    client.models.embed_content.side_effect = embed_content
    client.recorded_calls = calls
    return client


# ---------------------------------------------------------------------------
# 1. Gemini EmbeddingService Unit Tests (Mocked SDK)
# ---------------------------------------------------------------------------


def test_gemini_document_and_query_embeddings_1536_dims() -> None:
    fake_client = _make_fake_client(dim=1536, scale=3.0)
    service = EmbeddingService(client=fake_client)

    doc_vecs = service.embed_documents(["Document chunk one", "Document chunk two"])
    assert len(doc_vecs) == 2
    assert all(len(v) == DEFAULT_GEMINI_EMBEDDING_DIMENSIONS == 1536 for v in doc_vecs)
    assert math.isclose(math.sqrt(sum(x * x for x in doc_vecs[0])), 1.0, rel_tol=1e-6)
    assert fake_client.recorded_calls[0]["model"] == DEFAULT_GEMINI_EMBEDDING_MODEL
    assert fake_client.recorded_calls[0]["config"].task_type == TASK_RETRIEVAL_DOCUMENT
    assert fake_client.recorded_calls[0]["config"].output_dimensionality == 1536

    query_vec = service.embed_query("What is gemini-embedding-001?")
    assert len(query_vec) == 1536
    assert fake_client.recorded_calls[1]["config"].task_type == TASK_RETRIEVAL_QUERY
    assert fake_client.recorded_calls[1]["config"].output_dimensionality == 1536


def test_gemini_batch_splitting_and_empty_inputs() -> None:
    fake_client = _make_fake_client(dim=1536)
    service = EmbeddingService(client=fake_client, batch_size=2)

    assert service.embed_documents([]) == []
    assert len(fake_client.recorded_calls) == 0

    with pytest.raises(ValidationError):
        service.embed_query("   ")
    with pytest.raises(ValidationError):
        service.embed_documents(["valid chunk", "  "])

    vecs = service.embed_documents(["c1", "c2", "c3"])
    assert len(vecs) == 3
    assert len(fake_client.recorded_calls) == 2
    assert len(fake_client.recorded_calls[0]["contents"]) == 2
    assert len(fake_client.recorded_calls[1]["contents"]) == 1


def test_gemini_missing_api_key_and_client_reuse() -> None:
    service_no_key = EmbeddingService(api_key="")
    with pytest.raises(ConfigurationError):
        service_no_key.embed_query("hello")

    _get_gemini_client.cache_clear()
    with patch("app.services.embedding_service.genai.Client", return_value=_make_fake_client()) as mock_cls:
        s1 = EmbeddingService(api_key="test-key-1")
        s2 = EmbeddingService(api_key="test-key-1")
        s1.embed_query("first")
        s2.embed_query("second")
        mock_cls.assert_called_once()
    _get_gemini_client.cache_clear()


def test_gemini_dimension_validation_and_rate_limit_retries() -> None:
    wrong_dim_client = _make_fake_client(dim=384)
    with pytest.raises(EmbeddingError):
        EmbeddingService(client=wrong_dim_client).embed_query("wrong dim")

    zero_client = _make_fake_client(dim=1536, zero=True)
    with pytest.raises(EmbeddingError):
        EmbeddingService(client=zero_client).embed_query("zero norm")

    # Retryable 429 succeeds on 2nd attempt
    rate_limit_err = genai_errors.APIError(429, {"error": {"message": "Rate limit"}})
    flaky_client = MagicMock()
    flaky_client.models.embed_content.side_effect = [
        rate_limit_err,
        SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] + [0.0] * 1535)]),
    ]
    res = EmbeddingService(
        client=flaky_client, max_retries=2, retry_base_delay=0.0
    ).embed_query("retry succeeds")
    assert len(res) == 1536
    assert flaky_client.models.embed_content.call_count == 2

    # Exhausted 429 raises EmbeddingError with 429 status_code
    always_429 = MagicMock()
    always_429.models.embed_content.side_effect = rate_limit_err
    with pytest.raises(EmbeddingError) as exc_info:
        EmbeddingService(
            client=always_429, max_retries=1, retry_base_delay=0.0
        ).embed_query("rate limited")
    assert exc_info.value.status_code == 429
    assert always_429.models.embed_content.call_count == 2


# ---------------------------------------------------------------------------
# 2. Ingestion + Atomic Replacement + Unchanged Content Skip
# ---------------------------------------------------------------------------


def _make_source(user_id, url: str, status: str = "pending", content_hash: str | None = None) -> SourceRecord:
    now = datetime.now(timezone.utc)
    return SourceRecord(
        id=uuid4(),
        user_id=user_id,
        url=url,
        title="Gemini Embeddings Guide",
        domain="93.184.216.34",
        content_hash=content_hash,
        status=status,
        error_message=None,
        created_at=now,
        updated_at=now,
    )


@pytest.mark.anyio
async def test_ingestion_generates_1536_dim_gemini_embeddings_and_skips_unchanged() -> None:
    user_id = uuid4()

    def html_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, headers={"Content-Type": "text/html"}, text=SAMPLE_HTML)

    scraper = WebScraperService(
        user_agent="TestBot/1.0",
        resolve_dns=False,
        transport=httpx.MockTransport(html_handler),
    )
    fake_client = _make_fake_client(dim=1536)
    embedder = EmbeddingService(client=fake_client)
    source_repo = MagicMock()
    chunk_repo = MagicMock()

    pending = _make_source(user_id, "https://93.184.216.34/gemini", status="pending")
    completed = pending.model_copy(update={"status": "completed"})
    source_repo.get_by_url.return_value = None
    source_repo.create.return_value = pending
    source_repo.get_by_id.return_value = completed
    chunk_repo.replace_source_chunks.return_value = [
        DocumentChunkRecord(
            id=uuid4(),
            source_id=pending.id,
            user_id=user_id,
            chunk_index=0,
            content="chunk",
            token_count=10,
            embedding=[0.1] * 1536,
            metadata={},
            created_at=datetime.now(timezone.utc),
        )
    ]

    service = IngestionService(
        source_repo=source_repo,
        chunk_repo=chunk_repo,
        scraper=scraper,
        embedder=embedder,
    )
    result = await service.ingest_url(user_id=user_id, url="https://93.184.216.34/gemini")
    assert result.source.status == "completed"
    assert result.chunks_created == 1
    assert fake_client.recorded_calls[0]["config"].task_type == TASK_RETRIEVAL_DOCUMENT

    passed_chunks = chunk_repo.replace_source_chunks.call_args.kwargs["chunks"]
    assert len(passed_chunks) >= 1
    assert all(len(c["embedding"]) == 1536 for c in passed_chunks)

    # Unchanged content on reprocess must skip Gemini embedding API call
    extracted = ContentExtractorService().extract(
        html=SAMPLE_HTML, url="https://93.184.216.34/gemini", domain="93.184.216.34"
    )
    cleaned_hash = TextCleanerService().clean(extracted.raw_text).content_hash
    unchanged_source = completed.model_copy(update={"content_hash": cleaned_hash})
    source_repo.get_by_id.return_value = unchanged_source
    chunk_repo.list_by_source.return_value = [MagicMock()]
    chunk_repo.replace_source_chunks.reset_mock()

    with patch.object(embedder, "embed_documents") as mock_embed_docs:
        reprocess_res = await service.reprocess_source(user_id=user_id, source_id=unchanged_source.id)
        assert reprocess_res.unchanged is True
        mock_embed_docs.assert_not_called()
        chunk_repo.replace_source_chunks.assert_not_called()


@pytest.mark.anyio
async def test_gemini_failure_preserves_existing_chunks_on_reprocess() -> None:
    user_id = uuid4()

    def html_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, headers={"Content-Type": "text/html"}, text=SAMPLE_HTML)

    scraper = WebScraperService(
        user_agent="TestBot/1.0",
        resolve_dns=False,
        transport=httpx.MockTransport(html_handler),
    )
    failing_embedder = MagicMock()
    failing_embedder.embed_documents.side_effect = EmbeddingError("Gemini API error")

    source_repo = MagicMock()
    chunk_repo = MagicMock()
    existing = _make_source(
        user_id,
        "https://93.184.216.34/gemini",
        status="completed",
        content_hash="previous-hash",
    )
    source_repo.get_by_id.return_value = existing

    service = IngestionService(
        source_repo=source_repo,
        chunk_repo=chunk_repo,
        scraper=scraper,
        embedder=failing_embedder,
    )
    with pytest.raises(EmbeddingError):
        await service.reprocess_source(user_id=user_id, source_id=existing.id)

    chunk_repo.replace_source_chunks.assert_not_called()
    chunk_repo.delete_by_source.assert_not_called()
    source_repo.update_status.assert_any_call(
        source_id=existing.id,
        user_id=user_id,
        status="failed",
        error_message="Gemini API error",
    )


# ---------------------------------------------------------------------------
# 3. Database 1536-dim Compatibility Checks
# ---------------------------------------------------------------------------


def test_database_migrations_keep_vector_1536_and_no_006() -> None:
    migrations_dir = Path(__file__).resolve().parents[2] / "database" / "migrations"
    assert not (migrations_dir / "006_update_embedding_dimension.sql").exists()
    assert "vector(1536)" in (migrations_dir / "002_create_core_tables.sql").read_text(encoding="utf-8")
    assert "vector(1536)" in (migrations_dir / "003_vector_index_and_search.sql").read_text(encoding="utf-8")
    assert "vector(1536)" in (migrations_dir / "005_atomic_chunk_replacement.sql").read_text(encoding="utf-8")


def test_chunk_repository_accepts_1536_and_rejects_384() -> None:
    client = MagicMock()
    rpc_builder = MagicMock()
    rpc_builder.execute.return_value = SimpleNamespace(data=[])
    client.rpc.return_value = rpc_builder

    repo = ChunkRepository(client)
    res = repo.search_similar(user_id=uuid4(), query_embedding=[0.01] * 1536)
    assert res == []

    with pytest.raises(ValidationError):
        repo.search_similar(user_id=uuid4(), query_embedding=[0.01] * 384)
