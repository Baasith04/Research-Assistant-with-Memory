"""Health check response schema."""

from datetime import datetime
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Standard health check payload."""

    status: str = Field(default="ok", examples=["ok"])
    service: str = Field(..., examples=["Research Assistant With Memory"])
    version: str = Field(..., examples=["0.1.0"])
    environment: str = Field(..., examples=["development"])
    timestamp: datetime
