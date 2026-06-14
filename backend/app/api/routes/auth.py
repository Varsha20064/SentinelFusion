"""Authentication API routes for SentinelFusion.

Provides endpoints for user login, token refresh, logout, and
current user profile retrieval. Integrates IP-based rate limiting
to protect against brute-force attacks.

Requirements traced: 14.3, 14.5
"""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_active_user, oauth2_scheme
from app.core.config import settings
from app.core.database import get_db
from app.core.rate_limiter import rate_limiter
from app.core.security import (
    TokenVerificationError,
    create_access_token,
    create_refresh_token,
    revoke_token,
    verify_password,
    verify_token,
)
from app.models.user import User
from app.schemas.auth import LoginRequest, RefreshTokenRequest, TokenResponse

router = APIRouter()


def _get_client_ip(request: Request) -> str:
    """Extract the client IP address from the request.

    Checks X-Forwarded-For header for proxied requests, then falls back
    to the direct client host.

    Args:
        request: The incoming FastAPI request.

    Returns:
        The client IP address as a string.
    """
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        # Take the first IP in the chain (original client)
        return forwarded_for.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate user",
    description="Validate credentials and return access + refresh tokens.",
)
async def login(
    request: Request,
    login_data: LoginRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Authenticate a user with username and password.

    Validates credentials against the database, tracks failed attempts
    per IP, and blocks IPs after too many failures.

    Args:
        request: The incoming HTTP request (used for IP extraction).
        login_data: The login credentials (username, password).
        db: Async database session.

    Returns:
        TokenResponse with access_token, refresh_token, and expiry info.

    Raises:
        HTTPException 429: If the IP is rate-limited due to too many failures.
        HTTPException 401: If the credentials are invalid.
    """
    client_ip = _get_client_ip(request)

    # Check if IP is blocked
    if rate_limiter.check_rate_limit(client_ip):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts. Please try again later.",
        )

    # Look up the user by username
    result = await db.execute(
        select(User).where(User.username == login_data.username)
    )
    user = result.scalar_one_or_none()

    # Validate credentials
    if user is None or not verify_password(login_data.password, user.password_hash):
        rate_limiter.record_failed_attempt(client_ip)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Successful login: clear rate limit tracking for this IP
    rate_limiter.clear_attempts(client_ip)

    # Update last login timestamp
    user.last_login = datetime.now(timezone.utc)
    await db.commit()

    # Generate tokens
    user_id_str = str(user.user_id)
    access_token = create_access_token(subject=user_id_str, role=user.role)
    refresh_token = create_refresh_token(subject=user_id_str)

    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=settings.jwt_access_token_expire_minutes * 60,
    )


@router.post(
    "/refresh",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Refresh access token",
    description="Exchange a valid refresh token for a new access token.",
)
async def refresh_token(
    refresh_data: RefreshTokenRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Issue a new access token using a valid refresh token.

    Validates the refresh token, looks up the associated user,
    and generates a new access token.

    Args:
        refresh_data: The refresh token request body.
        db: Async database session.

    Returns:
        TokenResponse with new access_token and the same refresh_token.

    Raises:
        HTTPException 401: If the refresh token is invalid or expired.
    """
    try:
        payload = verify_token(refresh_data.refresh_token)
    except TokenVerificationError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Look up the user to ensure they still exist
    result = await db.execute(
        select(User).where(User.user_id == payload.sub)
    )
    user = result.scalar_one_or_none()

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Generate new access token
    user_id_str = str(user.user_id)
    new_access_token = create_access_token(subject=user_id_str, role=user.role)

    return TokenResponse(
        access_token=new_access_token,
        refresh_token=refresh_data.refresh_token,
        token_type="bearer",
        expires_in=settings.jwt_access_token_expire_minutes * 60,
    )


@router.post(
    "/logout",
    status_code=status.HTTP_200_OK,
    summary="Logout user",
    description="Revoke the current access token.",
)
async def logout(
    token: str = Depends(oauth2_scheme),
) -> dict[str, str]:
    """Revoke the current user's access token.

    Adds the token's JTI to the revoked tokens set, effectively
    invalidating it for future requests.

    Args:
        token: The Bearer token extracted from the Authorization header.

    Returns:
        Confirmation message.

    Raises:
        HTTPException 401: If the token is invalid.
    """
    try:
        payload = verify_token(token)
    except TokenVerificationError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Revoke the token by its JTI
    revoke_token(payload.jti)

    return {"message": "Successfully logged out"}


@router.get(
    "/me",
    status_code=status.HTTP_200_OK,
    summary="Get current user profile",
    description="Return the authenticated user's profile information.",
)
async def get_me(
    current_user: User = Depends(get_current_active_user),
) -> dict:
    """Return the current authenticated user's profile.

    Args:
        current_user: The authenticated user from the JWT token.

    Returns:
        Dictionary with user_id, username, and role.
    """
    return {
        "user_id": str(current_user.user_id),
        "username": current_user.username,
        "role": current_user.role,
    }
