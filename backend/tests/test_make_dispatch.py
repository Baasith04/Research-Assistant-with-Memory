"""Phase 2 Make.com webhook dispatch and async source ingestion tests."""

from datetime import datetime, timezone
import json
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import httpx
from fastapi.testclient import TestClient

from app.api.v1.sources import get_ingestion_service
from app.core.config import Settings, get_settings
from app.core.security import AuthenticatedUser, get_current_user
from app.main import create_app
from app.models.database import SourceRecord
from app.services.ingestion_service import IngestionService
from app.services.make_client import MakeWebhookClient, sign_make_payload
from app.services.scraper import ScrapedPage
from app.services.url_validator import ValidatedURL


def _make_settings(*, make_enabled: bool = True) -> Settings:
    return Settings(
        supabase_url="https://example.supabase.co",
        supabase_anon_key="anon",
        supabase_service_role_key="service-role",
        make_ingest_enabled=make_enabled,
        make_ingest_webhook_url="https://hook.us1.make.com/test-hook",
        make_webhook_api_key="test-make-apikey",
        make_webhook_secret="super-secret-make-key",
        make_callback_base_url="https://api.example.com",
        make_webhook_timeout_seconds=10.0,
    )


def _source_record(
    *,
    user_id: UUID,
    source_id: UUID | None = None,
    url: str = "https://example.com/article",
    status: str = "pending",
    content_hash: str | None = None,
    active_job_id: UUID | None = None,
) -> SourceRecord:
    now = datetime.now(timezone.utc)
    return SourceRecord(
        id=source_id or uuid4(),
        user_id=user_id,
        url=url,
        title="Example Article" if status == "completed" else None,
        domain="example.com",
        content_hash=content_hash,
        status=status,  # type: ignore[arg-type]
        error_message=None,
        active_job_id=active_job_id,
        created_at=now,
        updated_at=now,
    )


def _validated_url(url: str = "https://example.com/article") -> ValidatedURL:
    return ValidatedURL(
        normalized_url=url,
        scheme="https",
        hostname="example.com",
        port=443,
        domain="example.com",
        resolved_ips=("93.184.216.34",),
    )


def _build_client(
    *,
    user_id: UUID,
    settings: Settings,
    service: IngestionService,
) -> TestClient:
    app = create_app(settings_override=settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=user_id,
        email="user@example.com",
        access_token="user-jwt-token",
    )
    app.dependency_overrides[get_ingestion_service] = lambda: service
    return TestClient(app)


def test_create_source_async_make_dispatch_returns_202_and_hmac_headers(monkeypatch) -> None:
    user_id = uuid4()
    settings = _make_settings(make_enabled=True)
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, text="Accepted")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    make_client = MakeWebhookClient(
        webhook_url=settings.make_ingest_webhook_url,
        webhook_api_key=settings.make_webhook_api_key,
        webhook_secret=settings.make_webhook_secret,
        callback_base_url=settings.make_callback_base_url,
        timeout_seconds=settings.make_webhook_timeout_seconds,
        http_client=mock_http,
    )

    source_repo = MagicMock()
    source_repo.get_by_url.return_value = None
    created_holders: list[SourceRecord] = []

    def fake_create(**kwargs):
        rec = _source_record(
            user_id=kwargs["user_id"],
            url=kwargs["url"],
            status=kwargs["status"],
            active_job_id=kwargs["active_job_id"],
        )
        created_holders.append(rec)
        return rec

    source_repo.create.side_effect = fake_create
    chunk_repo = MagicMock()
    scraper = MagicMock()
    scraper.fetch = AsyncMock()

    monkeypatch.setattr(
        "app.services.ingestion_service.validate_and_resolve_url",
        lambda url, max_length=2048: _validated_url(url),
    )

    service = IngestionService(
        source_repo=source_repo,
        chunk_repo=chunk_repo,
        scraper=scraper,
        embedder=MagicMock(),
        make_client=make_client,
        make_enabled=True,
    )
    client = _build_client(user_id=user_id, settings=settings, service=service)

    resp = client.post("/api/v1/sources", json={"url": "https://example.com/article"})

    assert resp.status_code == 202
    body = resp.json()
    assert body["status"] == "pending"
    assert UUID(body["job_id"]) == created_holders[0].active_job_id
    assert body["source"]["id"] == str(created_holders[0].id)
    assert scraper.fetch.await_count == 0

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert str(req.url) == "https://hook.us1.make.com/test-hook"
    assert req.headers["x-make-apikey"] == "test-make-apikey"
    assert req.headers["x-make-secret"] == "super-secret-make-key"
    timestamp = req.headers["x-make-timestamp"]
    signature = req.headers["x-make-signature"]
    assert signature == sign_make_payload("super-secret-make-key", timestamp, req.content)

    dispatched = json.loads(req.content.decode("utf-8"))
    assert dispatched["job_id"] == body["job_id"]
    assert dispatched["source_id"] == body["source"]["id"]
    assert dispatched["user_id"] == str(user_id)
    assert dispatched["mode"] == "ingest"
    assert dispatched["fetch_url_endpoint"] == "https://api.example.com/api/internal/make/fetch-url"
    assert dispatched["callback_endpoint"] == "https://api.example.com/api/internal/make/callback"


def test_reprocess_source_async_rotates_active_job_id_and_returns_202(monkeypatch) -> None:
    user_id = uuid4()
    old_job_id = uuid4()
    existing = _source_record(
        user_id=user_id,
        status="completed",
        content_hash="old-hash",
        active_job_id=old_job_id,
    )
    settings = _make_settings(make_enabled=True)
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, text="Accepted")

    make_client = MakeWebhookClient(
        webhook_url=settings.make_ingest_webhook_url,
        webhook_api_key=settings.make_webhook_api_key,
        webhook_secret=settings.make_webhook_secret,
        callback_base_url=settings.make_callback_base_url,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    source_repo = MagicMock()
    source_repo.get_by_id.return_value = existing

    def fake_update_status(**kwargs):
        return _source_record(
            user_id=user_id,
            source_id=existing.id,
            url=existing.url,
            status=kwargs["status"],
            content_hash=existing.content_hash,
            active_job_id=kwargs.get("active_job_id"),
        )

    source_repo.update_status.side_effect = fake_update_status

    monkeypatch.setattr(
        "app.services.ingestion_service.validate_and_resolve_url",
        lambda url, max_length=2048: _validated_url(url),
    )

    service = IngestionService(
        source_repo=source_repo,
        chunk_repo=MagicMock(),
        scraper=MagicMock(),
        embedder=MagicMock(),
        make_client=make_client,
        make_enabled=True,
    )
    client = _build_client(user_id=user_id, settings=settings, service=service)

    resp = client.post(f"/api/v1/sources/{existing.id}/reprocess")

    assert resp.status_code == 202
    body = resp.json()
    new_job_id = UUID(body["job_id"])
    assert new_job_id != old_job_id
    assert body["status"] == "pending"
    assert captured_payloads[0]["mode"] == "reprocess"
    assert captured_payloads[0]["job_id"] == str(new_job_id)


def test_make_dispatch_timeout_marks_source_failed_and_returns_504(monkeypatch) -> None:
    user_id = uuid4()
    settings = _make_settings(make_enabled=True)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    make_client = MakeWebhookClient(
        webhook_url=settings.make_ingest_webhook_url,
        webhook_api_key=settings.make_webhook_api_key,
        webhook_secret=settings.make_webhook_secret,
        callback_base_url=settings.make_callback_base_url,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    source_repo = MagicMock()
    source_repo.get_by_url.return_value = None
    source_repo.create.side_effect = lambda **kw: _source_record(
        user_id=kw["user_id"],
        url=kw["url"],
        status=kw["status"],
        active_job_id=kw["active_job_id"],
    )
    chunk_repo = MagicMock()

    monkeypatch.setattr(
        "app.services.ingestion_service.validate_and_resolve_url",
        lambda url, max_length=2048: _validated_url(url),
    )

    service = IngestionService(
        source_repo=source_repo,
        chunk_repo=chunk_repo,
        scraper=MagicMock(),
        embedder=MagicMock(),
        make_client=make_client,
        make_enabled=True,
    )
    client = _build_client(user_id=user_id, settings=settings, service=service)

    resp = client.post("/api/v1/sources", json={"url": "https://example.com/article"})

    assert resp.status_code == 504
    assert chunk_repo.delete_by_source.called
    assert source_repo.update_status.call_args.kwargs["status"] == "failed"


def test_make_reprocess_failure_marks_failed_and_preserves_existing_chunks(monkeypatch) -> None:
    user_id = uuid4()
    existing = _source_record(
        user_id=user_id,
        status="completed",
        content_hash="existing-hash",
        active_job_id=uuid4(),
    )
    settings = _make_settings(make_enabled=True)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Make unavailable")

    make_client = MakeWebhookClient(
        webhook_url=settings.make_ingest_webhook_url,
        webhook_api_key=settings.make_webhook_api_key,
        webhook_secret=settings.make_webhook_secret,
        callback_base_url=settings.make_callback_base_url,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    source_repo = MagicMock()
    source_repo.get_by_id.return_value = existing
    source_repo.update_status.return_value = existing
    chunk_repo = MagicMock()

    monkeypatch.setattr(
        "app.services.ingestion_service.validate_and_resolve_url",
        lambda url, max_length=2048: _validated_url(url),
    )

    service = IngestionService(
        source_repo=source_repo,
        chunk_repo=chunk_repo,
        scraper=MagicMock(),
        embedder=MagicMock(),
        make_client=make_client,
        make_enabled=True,
    )
    client = _build_client(user_id=user_id, settings=settings, service=service)

    resp = client.post(f"/api/v1/sources/{existing.id}/reprocess")

    assert resp.status_code == 502
    assert not chunk_repo.delete_by_source.called
    assert source_repo.update_status.call_args.kwargs["status"] == "failed"


def test_make_dispatch_invalid_config_returns_500_and_marks_failed(monkeypatch) -> None:
    user_id = uuid4()
    settings = _make_settings(make_enabled=True)
    make_client = MakeWebhookClient(
        webhook_url="not-a-valid-url",
        webhook_api_key="test-make-apikey",
        webhook_secret="secret",
        callback_base_url="https://api.example.com",
    )

    source_repo = MagicMock()
    source_repo.get_by_url.return_value = None
    source_repo.create.side_effect = lambda **kw: _source_record(
        user_id=kw["user_id"],
        url=kw["url"],
        status=kw["status"],
        active_job_id=kw["active_job_id"],
    )

    monkeypatch.setattr(
        "app.services.ingestion_service.validate_and_resolve_url",
        lambda url, max_length=2048: _validated_url(url),
    )

    service = IngestionService(
        source_repo=source_repo,
        chunk_repo=MagicMock(),
        scraper=MagicMock(),
        embedder=MagicMock(),
        make_client=make_client,
        make_enabled=True,
    )
    client = _build_client(user_id=user_id, settings=settings, service=service)

    resp = client.post("/api/v1/sources", json={"url": "https://example.com/article"})

    assert resp.status_code == 500
    assert source_repo.update_status.call_args.kwargs["status"] == "failed"


def test_make_dispatch_missing_credentials_returns_500_and_marks_failed(monkeypatch) -> None:
    user_id = uuid4()
    settings = _make_settings(make_enabled=True)
    monkeypatch.setattr(
        "app.services.ingestion_service.validate_and_resolve_url",
        lambda url, max_length=2048: _validated_url(url),
    )

    for api_key, secret in [("", "super-secret"), ("test-apikey", "")]:
        make_client = MakeWebhookClient(
            webhook_url="https://hook.us1.make.com/test-hook",
            webhook_api_key=api_key,
            webhook_secret=secret,
            callback_base_url="https://api.example.com",
        )
        source_repo = MagicMock()
        source_repo.get_by_url.return_value = None
        source_repo.create.side_effect = lambda **kw: _source_record(
            user_id=kw["user_id"],
            url=kw["url"],
            status=kw["status"],
            active_job_id=kw["active_job_id"],
        )
        service = IngestionService(
            source_repo=source_repo,
            chunk_repo=MagicMock(),
            scraper=MagicMock(),
            embedder=MagicMock(),
            make_client=make_client,
            make_enabled=True,
        )
        client = _build_client(user_id=user_id, settings=settings, service=service)

        resp = client.post("/api/v1/sources", json={"url": "https://example.com/article"})

        assert resp.status_code == 500
        assert source_repo.update_status.call_args.kwargs["status"] == "failed"


def test_create_source_duplicate_url_returns_409_without_dispatching(monkeypatch) -> None:
    user_id = uuid4()
    settings = _make_settings(make_enabled=True)
    existing = _source_record(user_id=user_id, status="completed")

    make_client = MagicMock()
    make_client.dispatch_ingest = AsyncMock()

    source_repo = MagicMock()
    source_repo.get_by_url.return_value = existing

    monkeypatch.setattr(
        "app.services.ingestion_service.validate_and_resolve_url",
        lambda url, max_length=2048: _validated_url(url),
    )

    service = IngestionService(
        source_repo=source_repo,
        chunk_repo=MagicMock(),
        scraper=MagicMock(),
        embedder=MagicMock(),
        make_client=make_client,
        make_enabled=True,
    )
    client = _build_client(user_id=user_id, settings=settings, service=service)

    resp = client.post("/api/v1/sources", json={"url": "https://example.com/article"})

    assert resp.status_code == 409
    assert make_client.dispatch_ingest.await_count == 0


def test_create_source_sync_fallback_when_make_disabled_returns_201(monkeypatch) -> None:
    user_id = uuid4()
    settings = _make_settings(make_enabled=False)

    created_source = _source_record(user_id=user_id, status="pending")
    completed_source = _source_record(
        user_id=user_id,
        source_id=created_source.id,
        status="completed",
        content_hash="abc",
    )

    source_repo = MagicMock()
    source_repo.get_by_url.return_value = None
    source_repo.create.return_value = created_source
    source_repo.get_by_id.return_value = completed_source

    chunk_repo = MagicMock()
    chunk_repo.replace_source_chunks.return_value = [MagicMock()]

    scraper = MagicMock()
    scraper.fetch = AsyncMock(
        return_value=ScrapedPage(
            final_url="https://example.com/article",
            domain="example.com",
            status_code=200,
            content_type="text/html",
            encoding="utf-8",
            html="<html><head><title>Example</title></head><body><p>Example body content for synchronous ingestion fallback test.</p></body></html>",
        )
    )

    embedder = MagicMock()
    embedder.embed_documents.return_value = [[0.01] * 1536]

    monkeypatch.setattr(
        "app.services.ingestion_service.validate_and_resolve_url",
        lambda url, max_length=2048: _validated_url(url),
    )

    service = IngestionService(
        source_repo=source_repo,
        chunk_repo=chunk_repo,
        scraper=scraper,
        embedder=embedder,
        make_client=None,
        make_enabled=False,
    )
    client = _build_client(user_id=user_id, settings=settings, service=service)

    resp = client.post("/api/v1/sources", json={"url": "https://example.com/article"})

    assert resp.status_code == 201
    body = resp.json()
    assert body["chunks_created"] == 1
    assert body["unchanged"] is False
    assert body["source"]["status"] == "completed"
