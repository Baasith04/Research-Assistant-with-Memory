"""Phase 7 stabilization, security headers, rate limiting, and config tests."""

import inspect
from uuid import uuid4

from fastapi.testclient import TestClient

from app.api.v1 import chat, conversations, memories, sources
from app.core.config import Settings
from app.core.security import AuthenticatedUser, get_current_user
from app.main import InMemoryRateLimiter, create_app


def _make_test_app(
    *,
    rate_limit_enabled: bool = True,
    rate_limit_requests_per_minute: int = 3,
    rate_limit_window_seconds: int = 60,
):
    settings = Settings(
        environment="test",
        debug=False,
        rate_limit_enabled=rate_limit_enabled,
        rate_limit_requests_per_minute=rate_limit_requests_per_minute,
        rate_limit_window_seconds=rate_limit_window_seconds,
    )
    app = create_app(settings_override=settings)
    return app


def test_security_headers_present_on_health_and_api() -> None:
    app = _make_test_app(rate_limit_enabled=False)
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.headers["X-Content-Type-Options"] == "nosniff"
    assert health_resp.headers["X-Frame-Options"] == "DENY"
    assert health_resp.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert "camera=()" in health_resp.headers["Permissions-Policy"]
    assert "Cache-Control" not in health_resp.headers

    api_health = client.get("/api/v1/health")
    assert api_health.status_code == 200
    assert api_health.headers["Cache-Control"] == "no-store"
    assert api_health.headers["X-Content-Type-Options"] == "nosniff"


def test_rate_limiter_blocks_excess_requests_and_exempts_health() -> None:
    app = _make_test_app(rate_limit_enabled=True, rate_limit_requests_per_minute=2)
    client = TestClient(app)

    # Health endpoints remain exempt even after hitting API limits.
    for _ in range(5):
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/health").status_code == 200

    # Unauthenticated requests to protected endpoints are still rate-limited after 2 calls.
    r1 = client.get("/api/v1/sources")
    r2 = client.get("/api/v1/sources")
    r3 = client.get("/api/v1/sources")

    assert r1.status_code == 401
    assert r2.status_code == 401
    assert r3.status_code == 429
    assert int(r3.headers["Retry-After"]) >= 1
    body = r3.json()
    assert body["error"]["code"] == "rate_limit_exceeded"


def test_in_memory_rate_limiter_unit() -> None:
    limiter = InMemoryRateLimiter(max_requests=2, window_seconds=60)
    assert limiter.check("tok:abc")[0] is True
    assert limiter.check("tok:abc")[0] is True
    allowed, retry_after = limiter.check("tok:abc")
    assert allowed is False
    assert retry_after >= 1
    # Different key has independent bucket
    assert limiter.check("tok:def")[0] is True


def test_production_warnings_detect_unsafe_settings() -> None:
    unsafe = Settings(
        environment="production",
        debug=True,
        cors_origins=["*"],
        supabase_url="",
        gemini_api_key="",
    )
    warnings = unsafe.production_warnings()
    assert any("DEBUG=true" in w for w in warnings)
    assert any("CORS_ORIGINS" in w for w in warnings)
    assert any("Supabase" in w for w in warnings)
    assert any("GEMINI_API_KEY" in w for w in warnings)

    safe = Settings(
        environment="production",
        debug=False,
        cors_origins=["https://app.example.com"],
        supabase_url="https://example.supabase.co",
        supabase_anon_key="anon-placeholder",
        gemini_api_key="gemini-placeholder",
    )
    assert safe.production_warnings() == []


def test_sync_blocking_routes_are_not_async_def() -> None:
    """Verify sync DB/SDK routes use `def` so FastAPI runs them in a threadpool."""
    sync_handlers = [
        chat.ask_question,
        conversations.create_conversation,
        conversations.list_conversations,
        conversations.get_conversation,
        conversations.update_conversation,
        conversations.delete_conversation,
        memories.create_memory,
        memories.list_memories,
        memories.get_memory,
        memories.update_memory,
        memories.delete_memory,
        sources.list_sources,
        sources.get_source,
        sources.delete_source,
    ]
    for handler in sync_handlers:
        assert not inspect.iscoroutinefunction(handler), (
            f"{handler.__name__} should be `def` to avoid blocking the event loop"
        )

    # Scraping routes genuinely await httpx.AsyncClient
    assert inspect.iscoroutinefunction(sources.create_source)
    assert inspect.iscoroutinefunction(sources.reprocess_source)


def test_invalid_payloads_return_422() -> None:
    app = _make_test_app(rate_limit_enabled=False)
    test_user = AuthenticatedUser(user_id=uuid4(), email="u@example.com", access_token="tok")
    app.dependency_overrides[get_current_user] = lambda: test_user
    client = TestClient(app)

    # Empty question
    r_empty = client.post("/api/v1/chat/ask", json={"question": "   "})
    assert r_empty.status_code == 422

    # Invalid memory importance (> 5)
    r_mem = client.post(
        "/api/v1/memories",
        json={"memory_type": "preference", "content": "Prefer Python", "importance": 9},
    )
    assert r_mem.status_code == 422

    # Invalid UUID path param
    r_uuid = client.get("/api/v1/conversations/not-a-uuid")
    assert r_uuid.status_code == 422
