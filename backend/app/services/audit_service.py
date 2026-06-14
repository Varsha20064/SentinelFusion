"""Audit logging service for tracking sensitive analyst actions.

Provides functions to record audit entries for security-relevant operations
such as alert acknowledgment, entity merges, and pipeline configuration changes.
Audit log entries are retained for a minimum of 90 days per requirement 14.4.

Requirements traced: 14.4
"""

import logging
from typing import Any
from uuid import UUID

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.user import AuditLog

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Action type constants
# ---------------------------------------------------------------------------
# These constants define the recognized sensitive actions that are audited.
# Endpoints performing these actions must call record_audit_event.

ALERT_ACKNOWLEDGED = "alert_acknowledged"
ALERT_DISMISSED = "alert_dismissed"
ENTITY_MERGED = "entity_merged"
PIPELINE_CREATED = "pipeline_created"
PIPELINE_UPDATED = "pipeline_updated"
PIPELINE_DISABLED = "pipeline_disabled"
USER_CREATED = "user_created"
USER_ROLE_CHANGED = "user_role_changed"

# Convenience collection of all defined action types for validation
ALL_ACTION_TYPES: frozenset[str] = frozenset(
    [
        ALERT_ACKNOWLEDGED,
        ALERT_DISMISSED,
        ENTITY_MERGED,
        PIPELINE_CREATED,
        PIPELINE_UPDATED,
        PIPELINE_DISABLED,
        USER_CREATED,
        USER_ROLE_CHANGED,
    ]
)


# ---------------------------------------------------------------------------
# Helper: extract client IP from request
# ---------------------------------------------------------------------------


def extract_client_ip(request: Request) -> str | None:
    """Extract the client IP address from a FastAPI Request object.

    Checks the X-Forwarded-For header first (for proxied requests), falling
    back to the direct client host reported by the ASGI scope.

    Args:
        request: The incoming FastAPI Request.

    Returns:
        The client IP address as a string, or None if it cannot be determined.
    """
    # Check X-Forwarded-For header (first IP is the original client)
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        # X-Forwarded-For may contain a comma-separated list of IPs
        client_ip = forwarded_for.split(",")[0].strip()
        if client_ip:
            return client_ip

    # Fall back to the direct client address from the ASGI scope
    if request.client and request.client.host:
        return request.client.host

    return None


# ---------------------------------------------------------------------------
# Core audit recording function
# ---------------------------------------------------------------------------


async def record_audit_event(
    db: AsyncSession,
    user_id: UUID,
    action_type: str,
    affected_resources: dict[str, Any],
    ip_address: str | None = None,
) -> AuditLog:
    """Record an audit log entry for a sensitive action.

    Creates a new AuditLog row capturing the analyst identity, action type,
    affected resources, optional IP address, and server-side timestamp.

    Args:
        db: An active async database session.
        user_id: The UUID of the user performing the action.
        action_type: One of the defined action type constants (e.g.,
            ALERT_ACKNOWLEDGED, ENTITY_MERGED). While any string up to
            100 characters is accepted by the database, callers should
            use the constants defined in this module for consistency.
        affected_resources: A JSON-serializable dictionary describing
            the resources affected by the action. For example:
            {"alert_id": "...", "notes": "..."} for alert acknowledgment,
            {"entity_ids": [...], "merged_into": "..."} for entity merge.
        ip_address: The client IP address, or None if unavailable. Use
            extract_client_ip(request) to obtain this from a route handler.

    Returns:
        The newly created AuditLog model instance (already flushed with
        server-generated log_id and performed_at values).

    Raises:
        sqlalchemy.exc.SQLAlchemyError: If the database write fails.
    """
    if action_type not in ALL_ACTION_TYPES:
        logger.warning(
            "Unrecognized audit action type '%s' for user %s. "
            "Consider adding it to ALL_ACTION_TYPES.",
            action_type,
            user_id,
        )

    audit_entry = AuditLog(
        user_id=user_id,
        action_type=action_type,
        affected_resources=affected_resources,
        ip_address=ip_address,
    )

    db.add(audit_entry)
    await db.flush()
    await db.refresh(audit_entry)

    logger.info(
        "Audit event recorded: user=%s action=%s resources=%s ip=%s",
        user_id,
        action_type,
        affected_resources,
        ip_address,
    )

    return audit_entry
