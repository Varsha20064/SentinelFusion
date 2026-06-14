"""Unit tests for the audit service module.

Tests verify that:
- The audit service is importable from both the module and the services package
- Action type constants are defined correctly
- extract_client_ip handles various header/client scenarios
- record_audit_event creates audit entries with correct attributes
"""

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.audit_service import (
    ALERT_ACKNOWLEDGED,
    ALERT_DISMISSED,
    ALL_ACTION_TYPES,
    ENTITY_MERGED,
    PIPELINE_CREATED,
    PIPELINE_DISABLED,
    PIPELINE_UPDATED,
    USER_CREATED,
    USER_ROLE_CHANGED,
    extract_client_ip,
    record_audit_event,
)


# ---------------------------------------------------------------------------
# Tests for action type constants
# ---------------------------------------------------------------------------


class TestActionTypeConstants:
    """Verify action type constants are correctly defined."""

    def test_all_action_types_contains_eight_entries(self):
        assert len(ALL_ACTION_TYPES) == 8

    def test_alert_acknowledged_value(self):
        assert ALERT_ACKNOWLEDGED == "alert_acknowledged"

    def test_alert_dismissed_value(self):
        assert ALERT_DISMISSED == "alert_dismissed"

    def test_entity_merged_value(self):
        assert ENTITY_MERGED == "entity_merged"

    def test_pipeline_created_value(self):
        assert PIPELINE_CREATED == "pipeline_created"

    def test_pipeline_updated_value(self):
        assert PIPELINE_UPDATED == "pipeline_updated"

    def test_pipeline_disabled_value(self):
        assert PIPELINE_DISABLED == "pipeline_disabled"

    def test_user_created_value(self):
        assert USER_CREATED == "user_created"

    def test_user_role_changed_value(self):
        assert USER_ROLE_CHANGED == "user_role_changed"

    def test_all_constants_in_all_action_types(self):
        expected = {
            ALERT_ACKNOWLEDGED,
            ALERT_DISMISSED,
            ENTITY_MERGED,
            PIPELINE_CREATED,
            PIPELINE_UPDATED,
            PIPELINE_DISABLED,
            USER_CREATED,
            USER_ROLE_CHANGED,
        }
        assert ALL_ACTION_TYPES == expected

    def test_all_action_types_is_frozenset(self):
        assert isinstance(ALL_ACTION_TYPES, frozenset)


# ---------------------------------------------------------------------------
# Tests for extract_client_ip
# ---------------------------------------------------------------------------


class TestExtractClientIp:
    """Verify IP extraction from FastAPI Request objects."""

    def _make_request(self, headers=None, client_host=None):
        """Create a mock Request object."""
        request = MagicMock()
        request.headers = headers or {}
        if client_host is not None:
            request.client = MagicMock()
            request.client.host = client_host
        else:
            request.client = None
        return request

    def test_extracts_from_x_forwarded_for_single_ip(self):
        request = self._make_request(
            headers={"x-forwarded-for": "192.168.1.100"},
            client_host="10.0.0.1",
        )
        assert extract_client_ip(request) == "192.168.1.100"

    def test_extracts_first_ip_from_x_forwarded_for_chain(self):
        request = self._make_request(
            headers={"x-forwarded-for": "203.0.113.50, 70.41.3.18, 150.172.238.178"},
            client_host="10.0.0.1",
        )
        assert extract_client_ip(request) == "203.0.113.50"

    def test_falls_back_to_client_host(self):
        request = self._make_request(headers={}, client_host="127.0.0.1")
        assert extract_client_ip(request) == "127.0.0.1"

    def test_returns_none_when_no_ip_available(self):
        request = self._make_request(headers={}, client_host=None)
        assert extract_client_ip(request) is None

    def test_returns_none_when_client_host_is_empty(self):
        request = MagicMock()
        request.headers = {}
        request.client = MagicMock()
        request.client.host = ""
        # Empty string is falsy, should return None
        assert extract_client_ip(request) is None

    def test_ignores_empty_x_forwarded_for(self):
        request = self._make_request(
            headers={"x-forwarded-for": ""},
            client_host="10.0.0.5",
        )
        assert extract_client_ip(request) == "10.0.0.5"


# ---------------------------------------------------------------------------
# Tests for record_audit_event
# ---------------------------------------------------------------------------


class TestRecordAuditEvent:
    """Verify audit event recording behavior."""

    @pytest.mark.asyncio
    async def test_creates_audit_log_entry(self):
        """record_audit_event should add an AuditLog to the session."""
        user_id = uuid.uuid4()
        affected = {"alert_id": str(uuid.uuid4()), "notes": "Test note"}

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()
        mock_db.refresh = AsyncMock()

        result = await record_audit_event(
            db=mock_db,
            user_id=user_id,
            action_type=ALERT_ACKNOWLEDGED,
            affected_resources=affected,
            ip_address="192.168.1.1",
        )

        # Verify the entry was added to the session
        mock_db.add.assert_called_once()
        mock_db.flush.assert_awaited_once()
        mock_db.refresh.assert_awaited_once()

        # Verify the AuditLog attributes
        assert result.user_id == user_id
        assert result.action_type == ALERT_ACKNOWLEDGED
        assert result.affected_resources == affected
        assert result.ip_address == "192.168.1.1"

    @pytest.mark.asyncio
    async def test_accepts_none_ip_address(self):
        """record_audit_event should work without an IP address."""
        user_id = uuid.uuid4()
        affected = {"entity_ids": [str(uuid.uuid4())]}

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()
        mock_db.refresh = AsyncMock()

        result = await record_audit_event(
            db=mock_db,
            user_id=user_id,
            action_type=ENTITY_MERGED,
            affected_resources=affected,
            ip_address=None,
        )

        assert result.ip_address is None
        assert result.action_type == ENTITY_MERGED

    @pytest.mark.asyncio
    async def test_logs_warning_for_unrecognized_action_type(self):
        """Unrecognized action types should produce a warning but still record."""
        user_id = uuid.uuid4()
        affected = {"custom_resource": "value"}

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()
        mock_db.refresh = AsyncMock()

        with patch("app.services.audit_service.logger") as mock_logger:
            result = await record_audit_event(
                db=mock_db,
                user_id=user_id,
                action_type="custom_unknown_action",
                affected_resources=affected,
            )
            mock_logger.warning.assert_called_once()

        # Still recorded despite the warning
        assert result.action_type == "custom_unknown_action"
        mock_db.add.assert_called_once()


# ---------------------------------------------------------------------------
# Tests for package-level imports
# ---------------------------------------------------------------------------


class TestPackageImports:
    """Verify the audit service is accessible from the services package."""

    def test_import_from_services_package(self):
        """All exports should be available from app.services."""
        from app.services import (
            ALL_ACTION_TYPES,
            ALERT_ACKNOWLEDGED,
            ALERT_DISMISSED,
            ENTITY_MERGED,
            PIPELINE_CREATED,
            PIPELINE_DISABLED,
            PIPELINE_UPDATED,
            USER_CREATED,
            USER_ROLE_CHANGED,
            extract_client_ip,
            record_audit_event,
        )

        # Verify they are the same objects (not copies)
        from app.services.audit_service import (
            record_audit_event as direct_record,
        )

        assert record_audit_event is direct_record
