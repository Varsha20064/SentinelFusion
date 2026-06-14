"""Unit tests for the JWT authentication and security module.

Tests cover token creation, verification, revocation, and password hashing.
"""

import time
from datetime import timedelta

import pytest

from app.core.security import (
    TokenCreationError,
    TokenExpiredError,
    TokenMalformedError,
    TokenRevokedError,
    clear_revoked_tokens,
    create_access_token,
    create_refresh_token,
    hash_password,
    is_token_revoked,
    revoke_token,
    verify_password,
    verify_token,
)


@pytest.fixture(autouse=True)
def cleanup_revoked_tokens():
    """Clear revoked tokens before and after each test."""
    clear_revoked_tokens()
    yield
    clear_revoked_tokens()


class TestCreateAccessToken:
    """Tests for create_access_token function."""

    def test_creates_valid_token(self):
        """Token can be created and decoded successfully."""
        token = create_access_token(subject="user-123", role="analyst")
        payload = verify_token(token)
        assert payload.sub == "user-123"
        assert payload.role == "analyst"
        assert payload.jti is not None
        assert payload.exp is not None
        assert payload.iat is not None

    def test_default_expiry_is_60_minutes(self):
        """Default token expiry should be 60 minutes (configurable via settings)."""
        token = create_access_token(subject="user-123", role="admin")
        payload = verify_token(token)
        # Check that expiry is roughly 60 minutes from issued time
        delta = payload.exp - payload.iat
        assert timedelta(minutes=59) <= delta <= timedelta(minutes=61)

    def test_custom_expiry_within_range(self):
        """Custom expiry within 15min-24h range succeeds."""
        token = create_access_token(
            subject="user-123",
            role="viewer",
            expires_delta=timedelta(hours=2),
        )
        payload = verify_token(token)
        delta = payload.exp - payload.iat
        assert timedelta(hours=1, minutes=59) <= delta <= timedelta(hours=2, minutes=1)

    def test_rejects_expiry_below_15_minutes(self):
        """Token creation with TTL below 15 minutes raises error."""
        with pytest.raises(TokenCreationError):
            create_access_token(
                subject="user-123",
                role="admin",
                expires_delta=timedelta(minutes=10),
            )

    def test_rejects_expiry_above_24_hours(self):
        """Token creation with TTL above 24 hours raises error."""
        with pytest.raises(TokenCreationError):
            create_access_token(
                subject="user-123",
                role="admin",
                expires_delta=timedelta(hours=25),
            )

    def test_minimum_ttl_boundary(self):
        """Token creation at exactly 15 minutes succeeds."""
        token = create_access_token(
            subject="user-123",
            role="admin",
            expires_delta=timedelta(minutes=15),
        )
        payload = verify_token(token)
        assert payload.sub == "user-123"

    def test_maximum_ttl_boundary(self):
        """Token creation at exactly 24 hours succeeds."""
        token = create_access_token(
            subject="user-123",
            role="admin",
            expires_delta=timedelta(hours=24),
        )
        payload = verify_token(token)
        assert payload.sub == "user-123"

    def test_unique_jti_per_token(self):
        """Each token has a unique JTI."""
        token1 = create_access_token(subject="user-123", role="admin")
        token2 = create_access_token(subject="user-123", role="admin")
        payload1 = verify_token(token1)
        payload2 = verify_token(token2)
        assert payload1.jti != payload2.jti


class TestCreateRefreshToken:
    """Tests for create_refresh_token function."""

    def test_creates_valid_refresh_token(self):
        """Refresh token can be created and decoded."""
        token = create_refresh_token(subject="user-456")
        payload = verify_token(token)
        assert payload.sub == "user-456"
        assert payload.jti is not None

    def test_refresh_token_has_7_day_expiry(self):
        """Refresh token expires in 7 days."""
        token = create_refresh_token(subject="user-456")
        payload = verify_token(token)
        delta = payload.exp - payload.iat
        assert timedelta(days=6, hours=23) <= delta <= timedelta(days=7, hours=1)


class TestVerifyToken:
    """Tests for verify_token function."""

    def test_valid_token_verification(self):
        """Valid token returns correct payload."""
        token = create_access_token(subject="user-789", role="analyst")
        payload = verify_token(token)
        assert payload.sub == "user-789"
        assert payload.role == "analyst"

    def test_expired_token_raises_error(self):
        """Expired token raises TokenExpiredError."""
        # Create a token that has already expired using jose directly
        from datetime import datetime, timezone

        from jose import jwt

        from app.core.config import settings

        now = datetime.now(timezone.utc)
        payload = {
            "sub": "user-123",
            "role": "admin",
            "exp": now - timedelta(seconds=10),
            "iat": now - timedelta(minutes=61),
            "jti": "test-jti",
        }
        expired_token = jwt.encode(
            payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm
        )

        with pytest.raises(TokenExpiredError):
            verify_token(expired_token)

    def test_malformed_token_raises_error(self):
        """Completely invalid token raises TokenMalformedError."""
        with pytest.raises(TokenMalformedError):
            verify_token("not-a-valid-token")

    def test_tampered_token_raises_error(self):
        """Token with altered payload raises TokenMalformedError."""
        token = create_access_token(subject="user-123", role="admin")
        # Tamper with the token by modifying a character
        tampered = token[:-5] + "XXXXX"
        with pytest.raises(TokenMalformedError):
            verify_token(tampered)

    def test_revoked_token_raises_error(self):
        """Revoked token raises TokenRevokedError."""
        token = create_access_token(subject="user-123", role="admin")
        payload = verify_token(token)
        revoke_token(payload.jti)

        with pytest.raises(TokenRevokedError):
            verify_token(token)

    def test_token_missing_required_claims(self):
        """Token without required claims raises TokenMalformedError."""
        from jose import jwt

        from app.core.config import settings

        # Token missing 'sub' claim
        payload = {
            "role": "admin",
            "exp": time.time() + 3600,
            "iat": time.time(),
            "jti": "test-jti",
        }
        token = jwt.encode(
            payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm
        )

        with pytest.raises(TokenMalformedError):
            verify_token(token)


class TestTokenRevocation:
    """Tests for token revocation functions."""

    def test_revoke_token(self):
        """Revoking a JTI makes it revoked."""
        assert not is_token_revoked("test-jti-1")
        revoke_token("test-jti-1")
        assert is_token_revoked("test-jti-1")

    def test_unrevoked_token_not_revoked(self):
        """Non-revoked JTI returns False."""
        assert not is_token_revoked("never-revoked")

    def test_revoke_multiple_tokens(self):
        """Multiple tokens can be revoked independently."""
        revoke_token("jti-a")
        revoke_token("jti-b")
        assert is_token_revoked("jti-a")
        assert is_token_revoked("jti-b")
        assert not is_token_revoked("jti-c")

    def test_clear_revoked_tokens(self):
        """Clearing revoked tokens removes all entries."""
        revoke_token("jti-x")
        assert is_token_revoked("jti-x")
        clear_revoked_tokens()
        assert not is_token_revoked("jti-x")


class TestPasswordHashing:
    """Tests for password hashing functions."""

    def test_hash_password_produces_bcrypt_hash(self):
        """Hashed password starts with bcrypt prefix."""
        hashed = hash_password("my-secret-password")
        assert hashed.startswith("$2b$") or hashed.startswith("$2a$")

    def test_verify_correct_password(self):
        """Correct password verifies successfully."""
        hashed = hash_password("correct-password")
        assert verify_password("correct-password", hashed) is True

    def test_verify_incorrect_password(self):
        """Incorrect password fails verification."""
        hashed = hash_password("correct-password")
        assert verify_password("wrong-password", hashed) is False

    def test_different_hashes_for_same_password(self):
        """Same password produces different hashes (due to salt)."""
        hash1 = hash_password("same-password")
        hash2 = hash_password("same-password")
        assert hash1 != hash2

    def test_verify_each_hash_independently(self):
        """Both hashes of the same password verify correctly."""
        hash1 = hash_password("test-pass")
        hash2 = hash_password("test-pass")
        assert verify_password("test-pass", hash1) is True
        assert verify_password("test-pass", hash2) is True

    def test_empty_password_handling(self):
        """Empty password can be hashed and verified."""
        hashed = hash_password("")
        assert verify_password("", hashed) is True
        assert verify_password("not-empty", hashed) is False
