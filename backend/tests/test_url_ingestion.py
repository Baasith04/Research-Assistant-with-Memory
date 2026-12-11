"""Tests for Phase 3: URL validation, SSRF protection, scraping, extraction, cleaning, chunking, and /api/v1/sources."""

import socket
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import httpx
import jwt
import pytest
from fastapi.testclient import TestClient

from app.api.v1.sources import get_ingestion_service
from app.core.config import Settings
from app.core.exceptions import (
    ConflictError,
    DatabaseError,
    ForbiddenError,
    GatewayTimeoutError,
    NotFoundError,
    SSRFBlockedError,
    UnauthorizedError,
    UnprocessableContentError,
    ValidationError,
)
from app.core.security import AuthenticatedUser, get_current_user, verify_supabase_jwt
from app.main import app
from app.models.database import DocumentChunkRecord, SourceRecord
from app.repositories.chunk_repository import ChunkRepository
from app.services.chunker import TextChunkerService, TokenCounter
from app.services.content_extractor import ContentExtractorService
from app.services.ingestion_service import IngestionResult, IngestionService
from app.services.scraper import ROBOTS_MAX_BYTES, SSRFSafeNetworkBackend, WebScraperService
from app.services.text_cleaner import TextCleanerService
from app.services.url_validator import validate_and_resolve_url

SAMPLE_ARTICLE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8" />
    <title>Understanding RAG Systems</title>
    <meta name="description" content="A practical guide to Retrieval-Augmented Generation." />
    <meta name="author" content="Jane Doe" />
    <meta property="article:published_time" content="2026-01-15T10:00:00Z" />
    <link rel="canonical" href="https://example.org/articles/rag-systems" />
    <style>body { font-family: sans-serif; }</style>
    <script>console.log("tracking");</script>
</head>
<body>
    <header><nav><a href="/">Home</a> <a href="/about">About</a></nav></header>
    <div class="advertisement-banner">Buy now!</div>
    <main>
        <article>
            <h1>Understanding RAG Systems</h1>
            <p>Retrieval-Augmented Generation combines vector search with language models to produce grounded answers.</p>
            <h2>Core Components</h2>
            <p>First, documents are cleaned and split into overlapping chunks. Second, embeddings are stored in pgvector for cosine similarity retrieval.</p>
            <p>Finally, the retrieved context is passed to the model with strict citation requirements.</p>
        </article>
    </main>
    <footer>Copyright 2026 Example Org</footer>
</body>
</html>"""


# ---------------------------------------------------------------------------
# 1. URL Validation & SSRF Protection
# ---------------------------------------------------------------------------


def test_url_validation_rejects_bad_schemes_and_malformed_urls() -> None:
    for bad_url in ("", "   ", "ftp://example.com/file", "file:///etc/passwd", "javascript:alert(1)", "not-a-url"):
        with pytest.raises(ValidationError):
            validate_and_resolve_url(bad_url, resolve_dns=False)

    with pytest.raises(ValidationError):
        validate_and_resolve_url("https://user:pass@example.com/secret", resolve_dns=False)

    with pytest.raises(ValidationError):
        validate_and_resolve_url("https://example.com/" + "a" * 2050, max_length=2048, resolve_dns=False)


def test_ssrf_blocks_localhost_private_and_metadata_ips() -> None:
    blocked_urls = [
        "http://localhost:8000/admin",
        "http://127.0.0.1/internal",
        "http://10.0.0.1/status",
        "http://172.16.0.10/metrics",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://service.internal/api",
    ]
    for url in blocked_urls:
        with pytest.raises(SSRFBlockedError):
            validate_and_resolve_url(url, resolve_dns=False)


def test_dns_resolution_blocks_private_resolved_ip() -> None:
    fake_addrinfo = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.20.30.40", 443)),
    ]
    with patch("app.services.url_validator.socket.getaddrinfo", return_value=fake_addrinfo):
        with pytest.raises(SSRFBlockedError):
            validate_and_resolve_url("https://rebind.example.com/page", resolve_dns=True)


def test_dns_resolution_failure_raises_validation_error() -> None:
    with patch("app.services.url_validator.socket.getaddrinfo", side_effect=socket.gaierror("fail")):
        with pytest.raises(ValidationError):
            validate_and_resolve_url("https://nonexistent.invalid/page", resolve_dns=True)


# ---------------------------------------------------------------------------
# 2. Scraper & Redirect Validation (Mocked httpx Transport)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_scraper_blocks_redirect_to_private_ip() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(302, headers={"Location": "http://127.0.0.1:8080/secret"})

    scraper = WebScraperService(
        user_agent="TestBot/1.0",
        transport=httpx.MockTransport(handler),
    )
    validated = validate_and_resolve_url("https://93.184.216.34/start", resolve_dns=False)
    with pytest.raises(SSRFBlockedError):
        await scraper.fetch(validated)


@pytest.mark.anyio
async def test_scraper_respects_robots_txt_and_unsupported_content_types() -> None:
    def robots_disallow_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private\n")
        return httpx.Response(200, text="<html><body>Hello</body></html>")

    scraper = WebScraperService(
        user_agent="TestBot/1.0",
        transport=httpx.MockTransport(robots_disallow_handler),
    )
    validated = validate_and_resolve_url("https://93.184.216.34/private/doc", resolve_dns=False)
    with pytest.raises(ForbiddenError):
        await scraper.fetch(validated)

    def pdf_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(
            200,
            headers={"Content-Type": "application/pdf"},
            content=b"%PDF-1.4...",
        )

    scraper_pdf = WebScraperService(
        user_agent="TestBot/1.0",
        transport=httpx.MockTransport(pdf_handler),
    )
    validated_pdf = validate_and_resolve_url("https://93.184.216.34/doc.pdf", resolve_dns=False)
    with pytest.raises(UnprocessableContentError):
        await scraper_pdf.fetch(validated_pdf)


@pytest.mark.anyio
async def test_scraper_handles_timeout() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        raise httpx.ReadTimeout("timed out")

    scraper = WebScraperService(
        user_agent="TestBot/1.0",
        timeout_seconds=1.0,
        transport=httpx.MockTransport(timeout_handler),
    )
    validated = validate_and_resolve_url("https://93.184.216.34/slow", resolve_dns=False)
    with pytest.raises(GatewayTimeoutError):
        await scraper.fetch(validated)


# ---------------------------------------------------------------------------
# 3. Extraction, Cleaning & Chunking
# ---------------------------------------------------------------------------


def test_content_extractor_removes_noise_and_preserves_metadata() -> None:
    extractor = ContentExtractorService()
    doc = extractor.extract(
        html=SAMPLE_ARTICLE_HTML,
        url="https://example.org/articles/rag-systems",
        domain="example.org",
    )
    assert doc.title == "Understanding RAG Systems"
    assert doc.canonical_url == "https://example.org/articles/rag-systems"
    assert doc.meta_description == "A practical guide to Retrieval-Augmented Generation."
    assert doc.author == "Jane Doe"
    assert doc.publication_date == "2026-01-15T10:00:00Z"
    assert "Retrieval-Augmented Generation combines vector search" in doc.raw_text
    assert "## Core Components" in doc.raw_text
    assert "Buy now!" not in doc.raw_text
    assert "Copyright 2026" not in doc.raw_text
    assert "console.log" not in doc.raw_text


def test_text_cleaner_normalizes_whitespace_and_detects_empty() -> None:
    cleaner = TextCleanerService()
    cleaned = cleaner.clean("  Hello   world.\r\n\r\n\r\n\r\nSecond   paragraph!  ")
    assert cleaned.text == "Hello world.\n\nSecond paragraph!"
    assert len(cleaned.content_hash) == 64

    with pytest.raises(UnprocessableContentError):
        cleaner.clean("   too short   ")


def test_chunker_splits_with_overlap_and_token_counts() -> None:
    counter = TokenCounter()
    assert counter.count("Hello world") > 0

    chunker = TextChunkerService(
        chunk_size_tokens=30,
        chunk_overlap_tokens=10,
        min_chunk_tokens=5,
        token_counter=counter,
    )
    text = (
        "# Introduction\n\n"
        "First paragraph explains how retrieval augmented generation works in modern systems.\n\n"
        "Second paragraph describes vector indexing using HNSW and cosine distance metrics.\n\n"
        "Third paragraph covers citation validation and strict grounding against source chunks."
    )
    chunks = chunker.chunk(
        text=text,
        source_url="https://example.org/rag",
        source_title="RAG Guide",
        domain="example.org",
    )
    assert len(chunks) >= 2
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.token_count > 0 for c in chunks)
    assert chunks[0].metadata["source_url"] == "https://example.org/rag"
    assert chunks[0].metadata["source_title"] == "RAG Guide"
    assert chunks[0].metadata["heading"] == "Introduction"


# ---------------------------------------------------------------------------
# 4. IngestionService Pipeline (Mocked Repos + Mocked Scraper)
# ---------------------------------------------------------------------------


def _make_source_record(user_id: UUID, url: str, status: str = "completed", content_hash: str | None = None) -> SourceRecord:
    now = datetime.now(timezone.utc)
    return SourceRecord(
        id=uuid4(),
        user_id=user_id,
        url=url,
        title="Understanding RAG Systems",
        domain="93.184.216.34",
        content_hash=content_hash,
        status=status,
        error_message=None,
        created_at=now,
        updated_at=now,
    )


@pytest.mark.anyio
async def test_ingestion_service_success_duplicate_reprocess_and_failure() -> None:
    user_id = uuid4()

    def html_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, headers={"Content-Type": "text/html"}, text=SAMPLE_ARTICLE_HTML)

    scraper = WebScraperService(
        user_agent="TestBot/1.0",
        transport=httpx.MockTransport(html_handler),
    )

    source_repo = MagicMock()
    chunk_repo = MagicMock()

    created_source = _make_source_record(user_id, "https://93.184.216.34/article", status="pending")
    completed_source = created_source.model_copy(update={"status": "completed"})

    source_repo.get_by_url.return_value = None
    source_repo.create.return_value = created_source
    source_repo.update_status.return_value = completed_source
    source_repo.get_by_id.return_value = completed_source
    chunk_repo.replace_source_chunks.return_value = [
        DocumentChunkRecord(
            id=uuid4(),
            source_id=created_source.id,
            user_id=user_id,
            chunk_index=0,
            content="chunk",
            token_count=5,
            metadata={},
            created_at=datetime.now(timezone.utc),
        )
    ]

    mock_embedder = MagicMock()
    mock_embedder.embed_documents.side_effect = lambda texts: [[0.01] * 1536 for _ in texts]

    service = IngestionService(
        source_repo=source_repo,
        chunk_repo=chunk_repo,
        scraper=scraper,
        embedder=mock_embedder,
    )
    with patch("app.services.url_validator.socket.getaddrinfo") as mock_dns:
        mock_dns.return_value = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        result = await service.ingest_url(user_id=user_id, url="https://93.184.216.34/article")

    assert result.source.status == "completed"
    assert result.chunks_created == 1
    assert result.unchanged is False
    chunk_repo.replace_source_chunks.assert_called_once()

    # Duplicate URL check
    source_repo.get_by_url.return_value = completed_source
    with pytest.raises(ConflictError):
        await service.ingest_url(user_id=user_id, url="https://93.184.216.34/article")

    # Content hash unchanged on reprocess
    cleaned_hash = TextCleanerService().clean(
        ContentExtractorService().extract(
            html=SAMPLE_ARTICLE_HTML, url="https://93.184.216.34/article", domain="93.184.216.34"
        ).raw_text
    ).content_hash
    unchanged_source = completed_source.model_copy(update={"content_hash": cleaned_hash})
    source_repo.get_by_id.return_value = unchanged_source
    chunk_repo.list_by_source.return_value = [MagicMock(), MagicMock()]
    chunk_repo.replace_source_chunks.reset_mock()

    reprocess_result = await service.reprocess_source(user_id=user_id, source_id=unchanged_source.id)
    assert reprocess_result.unchanged is True
    assert reprocess_result.chunks_created == 2
    chunk_repo.replace_source_chunks.assert_not_called()


@pytest.mark.anyio
async def test_ingestion_service_marks_failed_and_cleans_up_on_error() -> None:
    user_id = uuid4()

    def error_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(500)

    scraper = WebScraperService(
        user_agent="TestBot/1.0",
        transport=httpx.MockTransport(error_handler),
    )
    source_repo = MagicMock()
    chunk_repo = MagicMock()
    pending_source = _make_source_record(user_id, "https://93.184.216.34/broken", status="pending")
    source_repo.get_by_url.return_value = None
    source_repo.create.return_value = pending_source

    mock_embedder = MagicMock()
    mock_embedder.embed_documents.side_effect = lambda texts: [[0.01] * 1536 for _ in texts]

    service = IngestionService(
        source_repo=source_repo,
        chunk_repo=chunk_repo,
        scraper=scraper,
        embedder=mock_embedder,
    )
    with pytest.raises(Exception):
        await service.ingest_url(user_id=user_id, url="https://93.184.216.34/broken")

    chunk_repo.delete_by_source.assert_called_with(source_id=pending_source.id, user_id=user_id)
    source_repo.update_status.assert_any_call(
        source_id=pending_source.id,
        user_id=user_id,
        status="failed",
        error_message="Website returned HTTP 500.",
    )


# ---------------------------------------------------------------------------
# 5. API Endpoints & Auth Isolation
# ---------------------------------------------------------------------------


def test_jwt_verification_and_unauthorized_requests() -> None:
    client = TestClient(app)
    resp = client.get("/api/v1/sources")
    assert resp.status_code == 401

    import time
    user_id = uuid4()
    secret = "test-jwt-secret-key-with-at-least-32-bytes"
    token = jwt.encode(
        {
            "sub": str(user_id),
            "aud": "authenticated",
            "email": "user@example.com",
            "exp": int(time.time()) + 300,
        },
        secret,
        algorithm="HS256",
    )
    cfg = Settings(supabase_url="", supabase_jwt_secret=secret)
    verified = verify_supabase_jwt(token, cfg)
    assert verified.user_id == user_id

    with pytest.raises(UnauthorizedError):
        verify_supabase_jwt("invalid.jwt.token", cfg)


def test_sources_endpoints_and_ownership_checks() -> None:
    user_id = uuid4()
    source = _make_source_record(user_id, "https://example.org/post")

    mock_service = MagicMock()
    mock_service.ingest_url = MagicMock()

    async def fake_ingest(*, user_id: UUID, url: str) -> IngestionResult:
        return IngestionResult(source=source, chunks_created=3, unchanged=False)

    async def fake_reprocess(*, user_id: UUID, source_id: UUID) -> IngestionResult:
        return IngestionResult(source=source, chunks_created=3, unchanged=True)

    mock_service.ingest_url = fake_ingest
    mock_service.reprocess_source = fake_reprocess
    mock_service.list_sources.return_value = [source]
    mock_service.get_source.side_effect = lambda *, user_id, source_id: (
        (source, 3) if source_id == source.id else (_ for _ in ()).throw(NotFoundError("Source not found."))
    )
    mock_service.delete_source.return_value = None

    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=user_id, access_token="test-token"
    )
    app.dependency_overrides[get_ingestion_service] = lambda: mock_service

    try:
        client = TestClient(app)

        create_resp = client.post("/api/v1/sources", json={"url": "https://example.org/post"})
        assert create_resp.status_code == 201
        assert create_resp.json()["chunks_created"] == 3

        list_resp = client.get("/api/v1/sources")
        assert list_resp.status_code == 200
        assert len(list_resp.json()["items"]) == 1

        detail_resp = client.get(f"/api/v1/sources/{source.id}")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["chunk_count"] == 3

        # Accessing another user's (or non-existent) source returns 404
        other_resp = client.get(f"/api/v1/sources/{uuid4()}")
        assert other_resp.status_code == 404

        reprocess_resp = client.post(f"/api/v1/sources/{source.id}/reprocess")
        assert reprocess_resp.status_code == 200
        assert reprocess_resp.json()["unchanged"] is True

        delete_resp = client.delete(f"/api/v1/sources/{source.id}")
        assert delete_resp.status_code == 200
        assert delete_resp.json()["deleted"] is True
    finally:
        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# 6. Audit Remediation Regression Tests (Fixes 1–4)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_fix1_network_backend_pins_validated_ip_and_blocks_private() -> None:
    backend = SSRFSafeNetworkBackend()
    validated = validate_and_resolve_url("https://93.184.216.34/page", resolve_dns=False)
    backend.pin(validated)

    # Simulate hostname pinned to public IP
    with patch("app.services.url_validator.socket.getaddrinfo") as mock_dns:
        mock_dns.return_value = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        v_host = validate_and_resolve_url("https://example.org/article", resolve_dns=True)
    backend.pin(v_host)

    # Even if DNS later rebinds to 127.0.0.1, connect_tcp must use the pinned IP
    with (
        patch("app.services.url_validator.socket.getaddrinfo") as mock_dns_rebind,
        patch.object(SSRFSafeNetworkBackend.__bases__[0], "connect_tcp") as mock_super_connect,
    ):
        mock_dns_rebind.return_value = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]
        mock_super_connect.return_value = MagicMock()
        await backend.connect_tcp("example.org", 443)
        mock_super_connect.assert_called_once()
        assert mock_super_connect.call_args[0][0] == "93.184.216.34"
        assert mock_super_connect.call_args[0][1] == 443
        mock_dns_rebind.assert_not_called()

    # Unpinned private literal IP must be blocked without fallback
    with pytest.raises(SSRFBlockedError):
        await backend.connect_tcp("127.0.0.1", 80)

    # Default scraper client attaches SSRFSafeNetworkBackend and disables trust_env
    scraper = WebScraperService(user_agent="TestBot/1.0")
    async with scraper._build_client(backend) as client:
        assert client._trust_env is False
        assert client._transport._pool._network_backend is backend  # type: ignore[attr-defined]


def test_fix2_chunk_repository_replace_source_chunks_rpc_and_sql_migration() -> None:
    from pathlib import Path
    from types import SimpleNamespace

    user_id = uuid4()
    source_id = uuid4()
    chunk_id = uuid4()
    now = datetime.now(timezone.utc).isoformat()
    rpc_row = {
        "id": str(chunk_id),
        "source_id": str(source_id),
        "user_id": str(user_id),
        "chunk_index": 0,
        "content": "Replaced chunk",
        "token_count": 2,
        "metadata": {},
        "created_at": now,
    }
    rpc_builder = MagicMock()
    rpc_builder.execute.return_value = SimpleNamespace(data=[rpc_row])
    client = MagicMock()
    client.rpc.return_value = rpc_builder

    repo = ChunkRepository(client)
    res = repo.replace_source_chunks(
        source_id=source_id,
        user_id=user_id,
        chunks=[{"chunk_index": 0, "content": "Replaced chunk", "token_count": 2, "metadata": {}}],
        title="New Title",
        content_hash="abc123",
    )
    assert len(res) == 1
    assert res[0].content == "Replaced chunk"
    client.rpc.assert_called_once_with(
        "replace_source_chunks",
        {
            "p_source_id": str(source_id),
            "p_user_id": str(user_id),
            "p_chunks": [
                {
                    "chunk_index": 0,
                    "content": "Replaced chunk",
                    "token_count": 2,
                    "embedding": None,
                    "metadata": {},
                }
            ],
            "p_title": "New Title",
            "p_content_hash": "abc123",
        },
    )

    # Verify migration 005 exists and enforces atomic transaction & ownership
    mig_path = Path(__file__).resolve().parents[2] / "database" / "migrations" / "005_atomic_chunk_replacement.sql"
    assert mig_path.is_file()
    sql = mig_path.read_text(encoding="utf-8")
    assert "SECURITY INVOKER" in sql
    assert "auth.uid()" in sql
    assert "FOR UPDATE" in sql
    assert "FROM PUBLIC, anon" in sql
    assert "TO authenticated, service_role" in sql


@pytest.mark.anyio
async def test_fix2_reprocess_preserves_existing_chunks_when_rpc_fails() -> None:
    user_id = uuid4()
    existing = _make_source_record(user_id, "https://93.184.216.34/article", status="completed", content_hash="oldhash")

    def html_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, headers={"Content-Type": "text/html"}, text=SAMPLE_ARTICLE_HTML)

    scraper = WebScraperService(
        user_agent="TestBot/1.0",
        resolve_dns=False,
        transport=httpx.MockTransport(html_handler),
    )
    source_repo = MagicMock()
    chunk_repo = MagicMock()
    source_repo.get_by_id.return_value = existing
    chunk_repo.replace_source_chunks.side_effect = DatabaseError("RPC rolled back")

    mock_embedder = MagicMock()
    mock_embedder.embed_documents.side_effect = lambda texts: [[0.01] * 1536 for _ in texts]

    service = IngestionService(
        source_repo=source_repo,
        chunk_repo=chunk_repo,
        scraper=scraper,
        embedder=mock_embedder,
    )
    with pytest.raises(DatabaseError):
        await service.reprocess_source(user_id=user_id, source_id=existing.id)

    # Must NOT call delete_by_source when reprocessing fails (atomic RPC rolled back)
    chunk_repo.delete_by_source.assert_not_called()
    source_repo.update_status.assert_any_call(
        source_id=existing.id,
        user_id=user_id,
        status="failed",
        error_message="RPC rolled back",
    )


@pytest.mark.anyio
async def test_fix3_robots_txt_streaming_limit_redirect_timeout_and_allow() -> None:
    # 1. Oversized robots.txt (> 256 KB)
    def oversized_robots(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, content=b"A" * (ROBOTS_MAX_BYTES + 1024))
        return httpx.Response(200, text="<html><body>OK</body></html>")

    scraper_big = WebScraperService(
        user_agent="TestBot/1.0",
        resolve_dns=False,
        transport=httpx.MockTransport(oversized_robots),
    )
    validated = validate_and_resolve_url("https://93.184.216.34/page", resolve_dns=False)
    with pytest.raises(UnprocessableContentError):
        await scraper_big.fetch(validated)

    # 2. robots.txt redirecting to private IP
    def redirect_robots(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1/robots.txt"})
        return httpx.Response(200, text="<html><body>OK</body></html>")

    scraper_redir = WebScraperService(
        user_agent="TestBot/1.0",
        resolve_dns=False,
        transport=httpx.MockTransport(redirect_robots),
    )
    with pytest.raises(SSRFBlockedError):
        await scraper_redir.fetch(validated)

    # 3. robots.txt timeout
    def timeout_robots(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            raise httpx.ReadTimeout("robots timeout")
        return httpx.Response(200, text="<html><body>OK</body></html>")

    scraper_timeout = WebScraperService(
        user_agent="TestBot/1.0",
        resolve_dns=False,
        transport=httpx.MockTransport(timeout_robots),
    )
    with pytest.raises(GatewayTimeoutError):
        await scraper_timeout.fetch(validated)

    # 4. Normal robots.txt allowing crawl
    def allow_robots(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        return httpx.Response(200, headers={"Content-Type": "text/html"}, text=SAMPLE_ARTICLE_HTML)

    scraper_ok = WebScraperService(
        user_agent="TestBot/1.0",
        resolve_dns=False,
        transport=httpx.MockTransport(allow_robots),
    )
    page = await scraper_ok.fetch(validated)
    assert page.status_code == 200


@pytest.mark.anyio
async def test_fix4_explicit_resolve_dns_flag_on_redirects() -> None:
    def redirect_to_host(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        if request.url.host == "93.184.216.34":
            return httpx.Response(302, headers={"Location": "https://example.org/final"})
        return httpx.Response(200, headers={"Content-Type": "text/html"}, text=SAMPLE_ARTICLE_HTML)

    # resolve_dns=True must resolve the redirect hostname even when starting from a literal IP
    scraper_dns = WebScraperService(
        user_agent="TestBot/1.0",
        resolve_dns=True,
        transport=httpx.MockTransport(redirect_to_host),
    )
    start_ip = validate_and_resolve_url("https://93.184.216.34/start", resolve_dns=False)
    with patch("app.services.url_validator.socket.getaddrinfo") as mock_dns:
        mock_dns.return_value = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.35", 443))]
        page = await scraper_dns.fetch(start_ip)
        assert page.final_url == "https://example.org/final"
        mock_dns.assert_called()

    # resolve_dns=False (test-only) must not invoke socket.getaddrinfo
    scraper_no_dns = WebScraperService(
        user_agent="TestBot/1.0",
        resolve_dns=False,
        transport=httpx.MockTransport(redirect_to_host),
    )
    with patch("app.services.url_validator.socket.getaddrinfo") as mock_dns:
        page_no_dns = await scraper_no_dns.fetch(start_ip)
        assert page_no_dns.final_url == "https://example.org/final"
        mock_dns.assert_not_called()
