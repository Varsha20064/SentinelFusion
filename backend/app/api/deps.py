"""FastAPI dependencies for authentication and authorization.

Provides reusable dependencies for extracting and validating JWT tokens
from request headers, and loading the associated user from the database.

Requirements traced: 14.1, 14.2
"""

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.security import (
    TokenExpiredError,
    TokenMalformedError,
    TokenPayload,
    TokenRevokedError,
    verify_token,
)
from app.models.user import User

# OAuth2 scheme extracting Bearer token from Authorization header
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")


async def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    """Extract and validate JWT from Authorization header, load user from DB.

    Args:
        token: Bearer token extracted from the Authorization header.
        db: Async database session.

    Returns:
        The authenticated User model instance.

    Raises:
        HTTPException 401: For expired, malformed, or revoked tokens,
            or if the user is not found in the database.
    """
    try:
        payload: TokenPayload = verify_token(token)
    except TokenExpiredError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except TokenRevokedError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has been revoked",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except TokenMalformedError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token is malformed or invalid",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Load user from database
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

    return user


async def get_current_active_user(
    current_user: User = Depends(get_current_user),
) -> User:
    """Verify the current user is still active.

    This dependency builds on get_current_user to add an additional
    check that the user account is still valid and active.

    Args:
        current_user: The authenticated user from get_current_user.

    Returns:
        The active User model instance.

    Raises:
        HTTPException 401: If the user account is inactive or disabled.
    """
    # Currently, all users with a valid record are considered active.
    # This dependency exists to support future account deactivation logic.
    # If the user exists in the DB and their token is valid, they are active.
    if current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is inactive",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return current_user
