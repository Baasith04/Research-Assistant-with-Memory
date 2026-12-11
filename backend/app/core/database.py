"""Supabase database client management.

Clients are created lazily on demand so application startup and health checks
never fail when Supabase credentials are not yet configured.
"""

import logging
from functools import lru_cache
from typing import Optional

from supabase import Client, create_client

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError, DatabaseError

logger = logging.getLogger(__name__)


def _validate_supabase_url(settings: Settings) -> str:
    url = settings.supabase_url.strip()
    if not url:
        raise ConfigurationError(
            "SUPABASE_URL is not configured. Set it in backend/.env before accessing the database."
        )
    return url


@lru_cache
def _cached_admin_client(url: str, service_role_key: str) -> Client:
    try:
        return create_client(url, service_role_key)
    except Exception as exc:
        logger.error("Failed to initialize Supabase admin client: %s", exc)
        raise DatabaseError("Unable to initialize Supabase admin client.") from exc


@lru_cache
def _cached_anon_client(url: str, anon_key: str) -> Client:
    try:
        return create_client(url, anon_key)
    except Exception as exc:
        logger.error("Failed to initialize Supabase anon client: %s", exc)
        raise DatabaseError("Unable to initialize Supabase client.") from exc


def get_supabase_admin_client(settings: Optional[Settings] = None) -> Client:
    """Return a server-side Supabase client using the service-role key.

    Must only be used in trusted backend code where user_id ownership is
    explicitly enforced in every query. Never expose this key to clients.
    """
    cfg = settings or get_settings()
    url = _validate_supabase_url(cfg)
    key = cfg.supabase_service_role_key.strip()
    if not key:
        raise ConfigurationError(
            "SUPABASE_SERVICE_ROLE_KEY is not configured. "
            "Set it in backend/.env for server-side database operations."
        )
    return _cached_admin_client(url, key)


def get_supabase_user_client(
    access_token: str, settings: Optional[Settings] = None
) -> Client:
    """Return a Supabase client scoped to an authenticated user's JWT for RLS."""
    cfg = settings or get_settings()
    url = _validate_supabase_url(cfg)
    anon_key = cfg.supabase_anon_key.strip()
    if not anon_key:
        raise ConfigurationError(
            "SUPABASE_ANON_KEY is not configured. Set it in backend/.env."
        )
    if not access_token or not access_token.strip():
        raise ConfigurationError("A valid user access token is required.")

    try:
        client = create_client(url, anon_key)
        client.postgrest.auth(access_token.strip())
        return client
    except Exception as exc:
        logger.error("Failed to initialize user-scoped Supabase client: %s", exc)
        raise DatabaseError("Unable to initialize user-scoped Supabase client.") from exc


def get_supabase_anon_client(settings: Optional[Settings] = None) -> Client:
    """Return a public/anon Supabase client (respects RLS)."""
    cfg = settings or get_settings()
    url = _validate_supabase_url(cfg)
    anon_key = cfg.supabase_anon_key.strip()
    if not anon_key:
        raise ConfigurationError(
            "SUPABASE_ANON_KEY is not configured. Set it in backend/.env."
        )
    return _cached_anon_client(url, anon_key)
