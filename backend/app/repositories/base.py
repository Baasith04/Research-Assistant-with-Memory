"""Shared base repository with consistent Supabase error handling."""

import logging
from typing import Any, Callable, TypeVar

from supabase import Client

from app.core.exceptions import DatabaseError

logger = logging.getLogger(__name__)
T = TypeVar("T")


class BaseRepository:
    """Base class for Supabase repositories."""

    def __init__(self, client: Client) -> None:
        self._client = client

    def _execute(self, operation_name: str, fn: Callable[[], Any]) -> Any:
        """Execute a Supabase query callable and wrap failures in DatabaseError."""
        try:
            response = fn()
            return response.data
        except DatabaseError:
            raise
        except Exception as exc:
            logger.error("Database error during %s: %s", operation_name, exc)
            raise DatabaseError(
                message=f"Database error during {operation_name}.",
                details=str(exc),
            ) from exc
