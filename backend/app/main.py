"""FastAPI application entrypoint and factory."""

import hashlib
import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from threading import Lock
from typing import AsyncIterator

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.internal.make import router as make_internal_router
from app.api.v1.health import build_health_response
from app.api.v1.router import api_v1_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import setup_logging
from app.schemas.health import HealthResponse

logger = logging.getLogger(__name__)

_RATE_LIMIT_EXEMPT_PATHS = frozenset({"/health", "/api/v1/health"})


class InMemoryRateLimiter:
    """Thread-safe sliding-window rate limiter keyed by client identity."""

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self._max_requests = max(1, max_requests)
        self._window_seconds = max(1, window_seconds)
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for the given client key."""
        now = time.monotonic()
        cutoff = now - self._window_seconds
        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                retry_after = max(1, int(self._window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            # Prune stale empty buckets periodically to bound memory.
            if len(self._buckets) > 4096:
                stale = [k for k, v in self._buckets.items() if not v or v[-1] <= cutoff]
                for k in stale:
                    self._buckets.pop(k, None)
            return True, 0


def _client_rate_limit_key(request: Request) -> str:
    """Derive a non-secret rate-limit key from bearer token hash or client IP."""
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
            return f"tok:{digest}"
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded:
        return f"ip:{forwarded}"
    client_host = request.client.host if request.client else "unknown"
    return f"ip:{client_host}"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown lifecycle."""
    settings = get_settings()
    logger.info(
        "Starting %s v%s (%s)",
        settings.app_name,
        settings.app_version,
        settings.environment,
    )
    for warning in settings.production_warnings():
        logger.warning("Production configuration warning: %s", warning)
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = settings_override or get_settings()
    setup_logging(debug=settings.debug)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Production-oriented Research Assistant With Memory backend API. "
            "Supports URL ingestion, persistent pgvector knowledge base, "
            "RAG Q&A with citations, persistent conversations, and personal memory."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    rate_limiter = InMemoryRateLimiter(
        max_requests=settings.rate_limit_requests_per_minute,
        window_seconds=settings.rate_limit_window_seconds,
    )
    app.state.rate_limiter = rate_limiter

    @app.middleware("http")
    async def security_and_rate_limit_middleware(request: Request, call_next):
        if (
            settings.rate_limit_enabled
            and request.method != "OPTIONS"
            and request.url.path not in _RATE_LIMIT_EXEMPT_PATHS
        ):
            allowed, retry_after = rate_limiter.check(_client_rate_limit_key(request))
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                    content={
                        "error": {
                            "code": "rate_limit_exceeded",
                            "message": "Too many requests. Please retry shortly.",
                            "details": {"retry_after_seconds": retry_after},
                        }
                    },
                )

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Referrer-Policy", "strict-origin-when-cross-origin"
        )
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        if request.url.path.startswith(settings.api_v1_prefix) or request.url.path.startswith("/api/internal"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key"],
    )

    register_exception_handlers(app)

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["Health"],
        summary="Root Health Check",
        description="Root-level health endpoint for load balancers and uptime probes.",
    )
    def root_health(
        app_settings: Settings = Depends(get_settings),
    ) -> HealthResponse:
        return build_health_response(app_settings)

    app.include_router(api_v1_router, prefix=settings.api_v1_prefix)
    app.include_router(make_internal_router, prefix="/api/internal")

    return app


app = create_app()
