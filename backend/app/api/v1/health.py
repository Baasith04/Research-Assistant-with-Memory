"""Health check endpoints for API v1."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.schemas.health import HealthResponse

router = APIRouter(tags=["Health"])


def build_health_response(settings: Settings) -> HealthResponse:
    """Build a consistent health check response."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        timestamp=datetime.now(timezone.utc),
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="API v1 Health Check",
    description="Returns service health status, version, environment, and UTC timestamp.",
)
async def health_v1(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return API v1 health status."""
    return build_health_response(settings)
