"""Tests for Supabase JWT verification (ES256/RS256 via JWKS and legacy HS256)."""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from jwt import PyJWKClientConnectionError, PyJWKClientError

from app.core.config import Settings
from app.core.exceptions import AppException, UnauthorizedError
from app.core.security import _get_jwks_client, verify_supabase_jwt

SUPABASE_URL = "https://example.supabase.co"
ISSUER = f"{SUPABASE_URL}/auth/v1"


def _generate_ec_keypair():
    private_key = ec.generate_private_key(ec.SECP256R1())
    return private_key, private_key.public_key()


def _generate_rsa_keypair():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private_key, private_key.public_key()


def _base_claims(user_id: str, *, offset_seconds: int = 300, iss: str = ISSUER, aud: str = "authenticated") -> dict:
    now = int(time.time())
    return {
        "sub": user_id,
        "aud": aud,
        "iss": iss,
        "iat": now,
        "exp": now + offset_seconds,
        "email": "tester@example.com",
    }


def test_valid_es256_token_via_jwks() -> None:
    _get_jwks_client.cache_clear()
    priv, pub = _generate_ec_keypair()
    user_id = str(uuid4())
    token = jwt.encode(
        _base_claims(user_id),
        priv,
        algorithm="ES256",
        headers={"kid": "ec-kid-1"},
    )

    mock_jwks = MagicMock()
    mock_jwks.get_signing_key_from_jwt.return_value = SimpleNamespace(key=pub)
    settings = Settings(supabase_url=SUPABASE_URL)

    with patch("app.core.security._get_jwks_client", return_value=mock_jwks) as mock_get_client:
        verified = verify_supabase_jwt(token, settings)
        assert str(verified.user_id) == user_id
        assert verified.email == "tester@example.com"
        mock_get_client.assert_called_once_with(f"{SUPABASE_URL}/auth/v1/.well-known/jwks.json")


def test_valid_rs256_token_via_jwks() -> None:
    _get_jwks_client.cache_clear()
    priv, pub = _generate_rsa_keypair()
    user_id = str(uuid4())
    token = jwt.encode(
        _base_claims(user_id),
        priv,
        algorithm="RS256",
        headers={"kid": "rsa-kid-1"},
    )

    mock_jwks = MagicMock()
    mock_jwks.get_signing_key_from_jwt.return_value = SimpleNamespace(key=pub)
    settings = Settings(supabase_url=SUPABASE_URL)

    with patch("app.core.security._get_jwks_client", return_value=mock_jwks):
        verified = verify_supabase_jwt(token, settings)
        assert str(verified.user_id) == user_id


def test_valid_legacy_hs256_token() -> None:
    secret = "legacy-hs256-secret-with-32-plus-bytes"
    user_id = str(uuid4())
    token = jwt.encode(_base_claims(user_id), secret, algorithm="HS256")
    settings = Settings(supabase_url=SUPABASE_URL, supabase_jwt_secret=secret)

    verified = verify_supabase_jwt(token, settings)
    assert str(verified.user_id) == user_id


def test_expired_token_rejected() -> None:
    priv, pub = _generate_ec_keypair()
    token = jwt.encode(
        _base_claims(str(uuid4()), offset_seconds=-60),
        priv,
        algorithm="ES256",
        headers={"kid": "ec-kid-1"},
    )
    mock_jwks = MagicMock()
    mock_jwks.get_signing_key_from_jwt.return_value = SimpleNamespace(key=pub)
    settings = Settings(supabase_url=SUPABASE_URL)

    with patch("app.core.security._get_jwks_client", return_value=mock_jwks):
        with pytest.raises(UnauthorizedError, match="expired"):
            verify_supabase_jwt(token, settings)


def test_invalid_signature_rejected() -> None:
    priv1, _pub1 = _generate_ec_keypair()
    _priv2, pub2 = _generate_ec_keypair()
    token = jwt.encode(
        _base_claims(str(uuid4())),
        priv1,
        algorithm="ES256",
        headers={"kid": "ec-kid-1"},
    )
    mock_jwks = MagicMock()
    mock_jwks.get_signing_key_from_jwt.return_value = SimpleNamespace(key=pub2)
    settings = Settings(supabase_url=SUPABASE_URL)

    with patch("app.core.security._get_jwks_client", return_value=mock_jwks):
        with pytest.raises(UnauthorizedError):
            verify_supabase_jwt(token, settings)


def test_unknown_kid_rejected() -> None:
    priv, _pub = _generate_ec_keypair()
    token = jwt.encode(
        _base_claims(str(uuid4())),
        priv,
        algorithm="ES256",
        headers={"kid": "unknown-kid"},
    )
    mock_jwks = MagicMock()
    mock_jwks.get_signing_key_from_jwt.side_effect = PyJWKClientError("Unable to find a signing key")
    settings = Settings(supabase_url=SUPABASE_URL)

    with patch("app.core.security._get_jwks_client", return_value=mock_jwks):
        with pytest.raises(UnauthorizedError, match="signing key"):
            verify_supabase_jwt(token, settings)


def test_unsupported_algorithm_rejected() -> None:
    # HS512 and alg=none must both be rejected
    token_hs512 = jwt.encode(
        _base_claims(str(uuid4())),
        "some-secret-that-is-long-enough-for-hs512-algorithm-testing-1234567890",
        algorithm="HS512",
    )
    settings = Settings(supabase_url=SUPABASE_URL, supabase_jwt_secret="some-secret")
    with pytest.raises(UnauthorizedError, match="Unsupported"):
        verify_supabase_jwt(token_hs512, settings)

    none_token = jwt.encode(_base_claims(str(uuid4())), None, algorithm="none")
    with pytest.raises(UnauthorizedError, match="Unsupported"):
        verify_supabase_jwt(none_token, settings)


def test_jwks_unavailable_returns_503() -> None:
    priv, _pub = _generate_ec_keypair()
    token = jwt.encode(
        _base_claims(str(uuid4())),
        priv,
        algorithm="ES256",
        headers={"kid": "ec-kid-1"},
    )
    mock_jwks = MagicMock()
    mock_jwks.get_signing_key_from_jwt.side_effect = PyJWKClientConnectionError("timeout")
    settings = Settings(supabase_url=SUPABASE_URL)

    with patch("app.core.security._get_jwks_client", return_value=mock_jwks):
        with pytest.raises(AppException) as exc_info:
            verify_supabase_jwt(token, settings)
        assert exc_info.value.status_code == 503
        assert exc_info.value.error_code == "jwks_unavailable"


def test_incorrect_issuer_and_audience_rejected() -> None:
    priv, pub = _generate_ec_keypair()
    mock_jwks = MagicMock()
    mock_jwks.get_signing_key_from_jwt.return_value = SimpleNamespace(key=pub)
    settings = Settings(supabase_url=SUPABASE_URL)

    bad_iss_token = jwt.encode(
        _base_claims(str(uuid4()), iss="https://evil.example.com/auth/v1"),
        priv,
        algorithm="ES256",
        headers={"kid": "ec-kid-1"},
    )
    bad_aud_token = jwt.encode(
        _base_claims(str(uuid4()), aud="wrong-audience"),
        priv,
        algorithm="ES256",
        headers={"kid": "ec-kid-1"},
    )

    with patch("app.core.security._get_jwks_client", return_value=mock_jwks):
        with pytest.raises(UnauthorizedError, match="issuer"):
            verify_supabase_jwt(bad_iss_token, settings)
        with pytest.raises(UnauthorizedError, match="audience"):
            verify_supabase_jwt(bad_aud_token, settings)
