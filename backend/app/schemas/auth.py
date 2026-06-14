"""Pydantic schemas for authentication and authorization.

Defines request/response models for the auth API endpoints.
"""

from datetime import datetime

from pydantic import BaseModel, Field


class TokenPayload(BaseModel):
    """Decoded JWT token payload claims."""

    sub: str = Field(..., description="Subject claim (user_id)")
    role: str = Field(..., description="User role (admin, analyst, viewer)")
    exp: datetime = Field(..., description="Expiration time")
    iat: datetime = Field(..., description="Issued at time")
    jti: str = Field(..., description="Unique token identifier")


class TokenResponse(BaseModel):
    """Response model for successful authentication."""

    access_token: str = Field(..., description="JWT access token")
    refresh_token: str = Field(..., description="JWT refresh token")
    token_type: str = Field(default="bearer", description="Token type")
    expires_in: int = Field(
        ..., description="Token expiration time in seconds"
    )


class LoginRequest(BaseModel):
    """Request model for user login."""

    username: str = Field(
        ..., min_length=1, max_length=100, description="Username"
    )
    password: str = Field(
        ..., min_length=1, description="User password"
    )


class RefreshTokenRequest(BaseModel):
    """Request model for token refresh."""

    refresh_token: str = Field(..., description="Valid refresh token")
