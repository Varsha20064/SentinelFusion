"""JWT authentication and password hashing utilities.

Provides token creation/verification, password hashing with bcrypt,
and in-memory token revocation support for the SentinelFusion API.

Requirements traced: 14.1, 14.2
"""

import uuid
from datetime import datetime, timedelta, timezone

from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

from app.core.config import settings

# Password hashing context using bcrypt
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# In-memory set of revoked JTIs (can be upgraded to Redis later)
_revoked_tokens: set[str] = set()


class TokenPayload(BaseModel):
    """Decoded JWT token payload."""

    sub: str  # subject (user_id)
    role: str  # user role
    exp: datetime  # expiration time
    iat: datetime  # issued at
    jti: str  # unique token ID


class TokenCreationError(Exception):
    """Raised when token creation fails."""

    pass


class TokenVerificationError(Exception):
    """Raised when token verification fails."""

    pass


class TokenExpiredError(TokenVerificationError):
    """Raised when a token has expired."""

    pass


class TokenRevokedError(TokenVerificationError):
    """Raised when a token has been revoked."""

    pass


class TokenMalformedError(TokenVerificationError):
    """Raised when a token is malformed or invalid."""

    pass


def create_access_token(
    subject: str,
    role: str,
    expires_delta: timedelta | None = None,
) -> str:
    """Create a JWT access token.

    Args:
        subject: The subject claim (typically user_id as string).
        role: The user's role (admin, analyst, viewer).
        expires_delta: Optional custom expiration delta.
            Must be between 15 minutes and 24 hours.
            Defaults to settings.jwt_access_token_expire_minutes (60 min).

    Returns:
        Encoded JWT token string.

    Raises:
        TokenCreationError: If expires_delta is outside allowed range.
    """
    now = datetime.now(timezone.utc)

    if expires_delta is None:
        expires_delta = timedelta(minutes=settings.jwt_access_token_expire_minutes)

    # Enforce configurable TTL between 15 minutes and 24 hours
    min_ttl = timedelta(minutes=15)
    max_ttl = timedelta(hours=24)
    if expires_delta < min_ttl or expires_delta > max_ttl:
        raise TokenCreationError(
            f"Token TTL must be between 15 minutes and 24 hours, "
            f"got {expires_delta}"
        )

    expire = now + expires_delta
    jti = str(uuid.uuid4())

    payload = {
        "sub": subject,
        "role": role,
        "exp": expire,
        "iat": now,
        "jti": jti,
    }

    encoded_jwt = jwt.encode(
        payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )
    return encoded_jwt


def create_refresh_token(subject: str) -> str:
    """Create a longer-lived refresh token.

    Refresh tokens have a 7-day expiry and contain only the subject claim.

    Args:
        subject: The subject claim (typically user_id as string).

    Returns:
        Encoded JWT refresh token string.
    """
    now = datetime.now(timezone.utc)
    expire = now + timedelta(days=7)
    jti = str(uuid.uuid4())

    payload = {
        "sub": subject,
        "exp": expire,
        "iat": now,
        "jti": jti,
        "type": "refresh",
    }

    encoded_jwt = jwt.encode(
        payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )
    return encoded_jwt


def verify_token(token: str) -> TokenPayload:
    """Decode and validate a JWT token.

    Checks signature, expiration, and revocation status.

    Args:
        token: The encoded JWT token string.

    Returns:
        TokenPayload with decoded claims.

    Raises:
        TokenExpiredError: If the token has expired.
        TokenRevokedError: If the token's JTI has been revoked.
        TokenMalformedError: If the token is invalid or malformed.
    """
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
        )
    except JWTError as e:
        error_msg = str(e).lower()
        if "expired" in error_msg:
            raise TokenExpiredError("Token has expired") from e
        raise TokenMalformedError(f"Token is malformed or invalid: {e}") from e

    # Validate required claims
    required_claims = ["sub", "exp", "iat", "jti"]
    for claim in required_claims:
        if claim not in payload:
            raise TokenMalformedError(f"Token is missing required claim: {claim}")

    jti = payload["jti"]

    # Check revocation
    if is_token_revoked(jti):
        raise TokenRevokedError("Token has been revoked")

    # Parse role with default for refresh tokens
    role = payload.get("role", "")

    return TokenPayload(
        sub=payload["sub"],
        role=role,
        exp=datetime.fromtimestamp(payload["exp"], tz=timezone.utc),
        iat=datetime.fromtimestamp(payload["iat"], tz=timezone.utc),
        jti=jti,
    )


def hash_password(password: str) -> str:
    """Hash a password using bcrypt.

    Args:
        password: Plain text password to hash.

    Returns:
        Bcrypt hashed password string.
    """
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain password against a bcrypt hash.

    Args:
        plain_password: The plain text password to verify.
        hashed_password: The bcrypt hash to verify against.

    Returns:
        True if the password matches the hash, False otherwise.
    """
    return pwd_context.verify(plain_password, hashed_password)


def revoke_token(jti: str) -> None:
    """Revoke a token by adding its JTI to the revoked set.

    Args:
        jti: The unique token identifier to revoke.
    """
    _revoked_tokens.add(jti)


def is_token_revoked(jti: str) -> bool:
    """Check if a token's JTI has been revoked.

    Args:
        jti: The unique token identifier to check.

    Returns:
        True if the token has been revoked, False otherwise.
    """
    return jti in _revoked_tokens


def clear_revoked_tokens() -> None:
    """Clear the revoked tokens set. Useful for testing."""
    _revoked_tokens.clear()
