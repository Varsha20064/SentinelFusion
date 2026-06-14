"""Role-Based Access Control (RBAC) for SentinelFusion.

Defines user roles, permissions, and FastAPI dependencies for enforcing
role-based access to API endpoints.

Role Hierarchy:
  - Admin: Full access (user management, pipeline config, intelligence data)
  - Analyst: Read/write intelligence data, alert acknowledgment, entity operations
  - Viewer: Read-only access to dashboards and intelligence data

Requirements traced: 14.3, 14.5
"""

from enum import Enum

from fastapi import Depends, HTTPException, status

from app.api.deps import get_current_active_user
from app.models.user import User


class UserRole(str, Enum):
    """Enumeration of user roles in the system."""

    ADMIN = "admin"
    ANALYST = "analyst"
    VIEWER = "viewer"


class Permission(str, Enum):
    """Enumeration of permissions for common operations."""

    # User management
    MANAGE_USERS = "manage_users"

    # Pipeline management
    MANAGE_PIPELINES = "manage_pipelines"

    # Intelligence data operations
    READ_INTELLIGENCE = "read_intelligence"
    WRITE_INTELLIGENCE = "write_intelligence"

    # Entity operations
    READ_ENTITIES = "read_entities"
    WRITE_ENTITIES = "write_entities"
    MERGE_ENTITIES = "merge_entities"

    # Alert operations
    READ_ALERTS = "read_alerts"
    ACKNOWLEDGE_ALERTS = "acknowledge_alerts"
    MANAGE_ALERT_RULES = "manage_alert_rules"

    # Dashboard
    VIEW_DASHBOARD = "view_dashboard"

    # Graph operations
    READ_GRAPH = "read_graph"
    EXPORT_GRAPH = "export_graph"

    # Threat scoring
    READ_THREAT_SCORES = "read_threat_scores"
    CONFIGURE_SCORING = "configure_scoring"


# Role-to-permission mapping
ROLE_PERMISSIONS: dict[UserRole, set[Permission]] = {
    UserRole.ADMIN: set(Permission),  # Admin has all permissions
    UserRole.ANALYST: {
        Permission.READ_INTELLIGENCE,
        Permission.WRITE_INTELLIGENCE,
        Permission.READ_ENTITIES,
        Permission.WRITE_ENTITIES,
        Permission.MERGE_ENTITIES,
        Permission.READ_ALERTS,
        Permission.ACKNOWLEDGE_ALERTS,
        Permission.VIEW_DASHBOARD,
        Permission.READ_GRAPH,
        Permission.EXPORT_GRAPH,
        Permission.READ_THREAT_SCORES,
    },
    UserRole.VIEWER: {
        Permission.READ_INTELLIGENCE,
        Permission.READ_ENTITIES,
        Permission.READ_ALERTS,
        Permission.VIEW_DASHBOARD,
        Permission.READ_GRAPH,
        Permission.READ_THREAT_SCORES,
    },
}


class RoleChecker:
    """FastAPI dependency that checks if the current user has one of the allowed roles.

    Usage as a dependency:
        @router.get("/admin-only")
        async def admin_endpoint(
            user: User = Depends(RoleChecker([UserRole.ADMIN]))
        ):
            ...

    Or using the convenience factory:
        @router.get("/analysts-and-admins")
        async def analyst_endpoint(
            user: User = Depends(require_role(UserRole.ADMIN, UserRole.ANALYST))
        ):
            ...
    """

    def __init__(self, allowed_roles: list[UserRole]) -> None:
        """Initialize the role checker with allowed roles.

        Args:
            allowed_roles: List of roles that are permitted access.
        """
        self.allowed_roles = allowed_roles

    async def __call__(
        self, current_user: User = Depends(get_current_active_user)
    ) -> User:
        """Check if the current user's role is in the allowed roles.

        Args:
            current_user: The authenticated user from the JWT token.

        Returns:
            The authenticated User if their role is allowed.

        Raises:
            HTTPException 403: If the user's role is not in the allowed roles.
        """
        user_role = current_user.role
        if user_role not in [role.value for role in self.allowed_roles]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions. "
                f"Required role(s): {[r.value for r in self.allowed_roles]}. "
                f"Your role: {user_role}.",
            )
        return current_user


def require_role(*roles: UserRole) -> RoleChecker:
    """Factory function to create a RoleChecker dependency.

    Convenience function for creating role-checking dependencies inline.

    Args:
        *roles: One or more UserRole values that are permitted access.

    Returns:
        A RoleChecker instance configured with the specified roles.

    Example:
        @router.get("/protected")
        async def protected_endpoint(
            user: User = Depends(require_role(UserRole.ADMIN, UserRole.ANALYST))
        ):
            return {"message": "Access granted"}
    """
    return RoleChecker(allowed_roles=list(roles))


def has_permission(user: User, permission: Permission) -> bool:
    """Check if a user has a specific permission based on their role.

    Args:
        user: The user to check permissions for.
        permission: The permission to verify.

    Returns:
        True if the user's role grants the specified permission.
    """
    try:
        user_role = UserRole(user.role)
    except ValueError:
        return False
    return permission in ROLE_PERMISSIONS.get(user_role, set())
