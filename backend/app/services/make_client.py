"""Authenticated, HMAC-signed Make.com webhook dispatch client."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from typing import Any, Literal
from urllib.parse import urlparse
from uuid import UUID

import httpx

from app.core.config import Settings
from app.core.exceptions import (
    BadGatewayError,
    ConfigurationError,
    GatewayTimeoutError,
)

logger = logging.getLogger(__name__)


def _validate_http_url(url: str, field_name: str) -> str:
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        raise ConfigurationError(
            f"Make integration is enabled, but {field_name} is not configured."
        )
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigurationError(
            f"Make integration configuration error: {field_name} must be a valid HTTP(S) URL."
        )
    return cleaned


def sign_make_payload(secret: str, timestamp: str, body_bytes: bytes) -> str:
    """Compute an HMAC-SHA256 hex signature over ``{timestamp}.{body}``."""
    message = f"{timestamp}.".encode("utf-8") + body_bytes
    digest = hmac.new(
        secret.encode("utf-8"),
        message,
        hashlib.sha256,
    ).hexdigest()
    return f"sha256={digest}"


class MakeWebhookClient:
    """Dispatches asynchronous URL ingestion jobs to a Make.com Custom Webhook."""

    def __init__(
        self,
        *,
        webhook_url: str,
        webhook_api_key: str = "",
        webhook_secret: str,
        callback_base_url: str,
        timeout_seconds: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.webhook_url = webhook_url
        self.webhook_api_key = webhook_api_key
        self.webhook_secret = webhook_secret
        self.callback_base_url = callback_base_url
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    @classmethod
    def from_settings(cls, settings: Settings) -> MakeWebhookClient:
        """Build a client from application settings without validating until dispatch."""
        return cls(
            webhook_url=(settings.make_ingest_webhook_url or "").strip(),
            webhook_api_key=(settings.make_webhook_api_key or "").strip(),
            webhook_secret=(settings.make_webhook_secret or "").strip(),
            callback_base_url=(settings.make_callback_base_url or "").strip(),
            timeout_seconds=float(settings.make_webhook_timeout_seconds),
        )

    def _validate_configuration(self) -> tuple[str, str, str, str]:
        webhook_url = _validate_http_url(self.webhook_url, "MAKE_INGEST_WEBHOOK_URL")
        callback_base_url = _validate_http_url(
            self.callback_base_url, "MAKE_CALLBACK_BASE_URL"
        )
        api_key = (self.webhook_api_key or "").strip()
        if not api_key:
            raise ConfigurationError(
                "Make integration is enabled, but MAKE_WEBHOOK_API_KEY is not configured."
            )
        secret = (self.webhook_secret or "").strip()
        if not secret:
            raise ConfigurationError(
                "Make integration is enabled, but MAKE_WEBHOOK_SECRET is not configured."
            )
        return webhook_url, api_key, secret, callback_base_url

    async def dispatch_ingest(
        self,
        *,
        job_id: UUID,
        source_id: UUID,
        user_id: UUID,
        url: str,
        mode: Literal["ingest", "reprocess"] = "ingest",
    ) -> None:
        """Send an authenticated, HMAC-signed ingestion job to Make.com."""
        webhook_url, api_key, secret, callback_base_url = self._validate_configuration()

        payload: dict[str, Any] = {
            "job_id": str(job_id),
            "source_id": str(source_id),
            "user_id": str(user_id),
            "url": url,
            "mode": mode,
            "fetch_url_endpoint": f"{callback_base_url}/api/internal/make/fetch-url",
            "callback_endpoint": f"{callback_base_url}/api/internal/make/callback",
        }
        body_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
        timestamp = str(int(time.time()))
        signature = sign_make_payload(secret, timestamp, body_bytes)

        headers = {
            "Content-Type": "application/json",
            "x-make-apikey": api_key,
            "X-Make-Secret": secret,
            "X-Make-Timestamp": timestamp,
            "X-Make-Signature": signature,
        }

        try:
            if self._http_client is not None:
                response = await self._http_client.post(
                    webhook_url,
                    content=body_bytes,
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    response = await client.post(
                        webhook_url,
                        content=body_bytes,
                        headers=headers,
                    )
        except httpx.TimeoutException as exc:
            logger.warning(
                "Make webhook dispatch timed out",
                extra={"job_id": str(job_id), "source_id": str(source_id)},
            )
            raise GatewayTimeoutError(
                "Make.com webhook dispatch timed out. Please retry."
            ) from exc
        except httpx.HTTPError as exc:
            logger.warning(
                "Make webhook dispatch network error: %s",
                type(exc).__name__,
                extra={"job_id": str(job_id), "source_id": str(source_id)},
            )
            raise BadGatewayError(
                "Failed to reach Make.com ingestion webhook."
            ) from exc

        if response.status_code < 200 or response.status_code >= 300:
            logger.warning(
                "Make webhook returned non-2xx status %s",
                response.status_code,
                extra={"job_id": str(job_id), "source_id": str(source_id)},
            )
            raise BadGatewayError(
                f"Make.com ingestion webhook rejected the request (HTTP {response.status_code})."
            )
