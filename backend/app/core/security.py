"""Authentication and Supabase JWT verification utilities (JWKS ES256/RS256 + legacy HS256)."""

import logging
from functools import lru_cache
from typing import Optional
from uuid import UUID

import jwt
from fastapi import Depends, Header, status
from jwt import PyJWKClient, PyJWKClientConnectionError, PyJWKClientError
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.database import get_supabase_anon_client
from app.core.exceptions import AppException, ConfigurationError, UnauthorizedError

logger = logging.getLogger(__name__)

ASYMMETRIC_ALGORITHMS = ("ES256", "RS256")
SYMMETRIC_ALGORITHMS = ("HS256",)
EXPECTED_AUDIENCE = "authenticated"
JWKS_CACHE_LIFESPAN_SECONDS = 300
JWKS_TIMEOUT_SECONDS = 5


class AuthenticatedUser(BaseModel):
    """Verified user identity extracted from a Supabase JWT."""

    user_id: UUID
    access_token: str
    email: Optional[str] = None


@lru_cache(maxsize=4)
def _get_jwks_client(jwks_url: str) -> PyJWKClient:
    """Return a cached PyJWKClient for a Supabase project's JWKS endpoint."""
    return PyJWKClient(
        jwks_url,
        cache_keys=True,
        lifespan=JWKS_CACHE_LIFESPAN_SECONDS,
        timeout=JWKS_TIMEOUT_SECONDS,
    )


def _decode_with_jwks(token: str, settings: Settings) -> dict:
    """Verify an asymmetric ES256/RS256 Supabase JWT using the project's JWKS."""
    supabase_url = settings.supabase_url.strip().rstrip("/")
    if not supabase_url:
        raise ConfigurationError(
            "SUPABASE_URL is required to verify asymmetric JWTs via JWKS."
        )

    jwks_url = f"{supabase_url}/auth/v1/.well-known/jwks.json"
    expected_issuer = f"{supabase_url}/auth/v1"

    try:
        header = jwt.get_unverified_header(token)
    except jwt.InvalidTokenError as exc:
        raise UnauthorizedError("Malformed access token header.") from exc

    if not header.get("kid"):
        raise UnauthorizedError("Access token missing key identifier (kid).")

    jwks_client = _get_jwks_client(jwks_url)
    try:
        signing_key = jwks_client.get_signing_key_from_jwt(token)
    except PyJWKClientConnectionError as exc:
        logger.warning("Unable to reach Supabase JWKS endpoint.")
        raise AppException(
            message="Authentication key service is temporarily unavailable.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="jwks_unavailable",
        ) from exc
    except PyJWKClientError as exc:
        logger.warning("Signing key lookup failed for token kid.")
        raise UnauthorizedError("Unknown or invalid token signing key.") from exc

    try:
        return jwt.decode(
            token,
            signing_key.key,
            algorithms=list(ASYMMETRIC_ALGORITHMS),
            audience=EXPECTED_AUDIENCE,
            issuer=expected_issuer,
            options={"require": ["exp", "sub"], "verify_exp": True, "verify_aud": True, "verify_iss": True},
        )
    except jwt.ExpiredSignatureError as exc:
        raise UnauthorizedError("Access token has expired.") from exc
    except jwt.InvalidIssuerError as exc:
        raise UnauthorizedError("Invalid token issuer.") from exc
    except jwt.InvalidAudienceError as exc:
        raise UnauthorizedError("Invalid token audience.") from exc
    except jwt.InvalidTokenError as exc:
        raise UnauthorizedError("Invalid access token.") from exc


def _decode_with_hs256(token: str, settings: Settings) -> dict:
    """Verify a legacy symmetric HS256 Supabase JWT using SUPABASE_JWT_SECRET."""
    jwt_secret = settings.supabase_jwt_secret.strip()
    if not jwt_secret:
        raise ConfigurationError(
            "SUPABASE_JWT_SECRET is required to verify HS256 tokens."
        )

    supabase_url = settings.supabase_url.strip().rstrip("/")
    expected_issuer = f"{supabase_url}/auth/v1" if supabase_url else None

    try:
        return jwt.decode(
            token,
            jwt_secret,
            algorithms=list(SYMMETRIC_ALGORITHMS),
            audience=EXPECTED_AUDIENCE,
            issuer=expected_issuer,
            options={
                "require": ["exp", "sub"],
                "verify_exp": True,
                "verify_aud": True,
                "verify_iss": bool(expected_issuer),
            },
        )
    except jwt.ExpiredSignatureError as exc:
        raise UnauthorizedError("Access token has expired.") from exc
    except jwt.InvalidIssuerError as exc:
        raise UnauthorizedError("Invalid token issuer.") from exc
    except jwt.InvalidAudienceError as exc:
        raise UnauthorizedError("Invalid token audience.") from exc
    except jwt.InvalidTokenError as exc:
        raise UnauthorizedError("Invalid access token.") from exc


def verify_supabase_jwt(token: str, settings: Settings) -> AuthenticatedUser:
    """Verify a Supabase access token (ES256/RS256 via JWKS or legacy HS256)."""
    if not token or not token.strip():
        raise UnauthorizedError("Missing access token.")

    try:
        header = jwt.get_unverified_header(token)
    except jwt.InvalidTokenError as exc:
        raise UnauthorizedError("Invalid access token.") from exc

    alg = header.get("alg")
    if alg in ASYMMETRIC_ALGORITHMS:
        if settings.supabase_url.strip():
            payload = _decode_with_jwks(token, settings)
        elif settings.is_supabase_configured:
            return _verify_via_supabase_auth(token, settings)
        else:
            raise ConfigurationError(
                "SUPABASE_URL is required to verify asymmetric Supabase JWTs."
            )
    elif alg in SYMMETRIC_ALGORITHMS:
        if settings.supabase_jwt_secret.strip():
            payload = _decode_with_hs256(token, settings)
        elif settings.is_supabase_configured:
            return _verify_via_supabase_auth(token, settings)
        else:
            raise ConfigurationError(
                "SUPABASE_JWT_SECRET or Supabase credentials are required."
            )
    else:
        raise UnauthorizedError("Unsupported token signing algorithm.")

    sub = payload.get("sub")
    if not sub:
        raise UnauthorizedError("Token missing subject claim.")

    try:
        user_id = UUID(str(sub))
    except ValueError as exc:
        raise UnauthorizedError("Invalid subject claim in token.") from exc

    return AuthenticatedUser(
        user_id=user_id,
        access_token=token,
        email=payload.get("email"),
    )


def _verify_via_supabase_auth(token: str, settings: Settings) -> AuthenticatedUser:
    """Fallback verification via Supabase Auth get_user() when local keys are absent."""
    try:
        client = get_supabase_anon_client(settings)
        user_resp = client.auth.get_user(token)
        if not user_resp or not user_resp.user:
            raise UnauthorizedError("Invalid or expired access token.")
        return AuthenticatedUser(
            user_id=UUID(str(user_resp.user.id)),
            access_token=token,
            email=getattr(user_resp.user, "email", None),
        )
    except UnauthorizedError:
        raise
    except Exception as exc:
        logger.warning("Supabase Auth fallback verification failed.")
        raise UnauthorizedError("Invalid or expired access token.") from exc


def get_current_user(
    authorization: Optional[str] = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> AuthenticatedUser:
    """FastAPI dependency that extracts and verifies the Bearer JWT."""
    if not authorization:
        raise UnauthorizedError("Missing Authorization header.")

    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise UnauthorizedError("Authorization header must use Bearer scheme.")

    return verify_supabase_jwt(token.strip(), settings)
