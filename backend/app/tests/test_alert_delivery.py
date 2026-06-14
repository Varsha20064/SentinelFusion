"""Unit tests for AlertDeliveryService, WebSocket/email/webhook channels.

Tests cover:
- WebSocket delivery within 5-second timeout
- Optional email and webhook notification channel delivery
- Alert acknowledgment with audit trail recording
- Alert dismissal with audit trail recording
- Notes length validation (max 5000 chars)
- Rule evaluation failure handling (log, skip, retry next cycle)

Requirements traced: 10.3, 10.6, 10.7
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.models.alert import Alert, AlertAuditTrail
from app.services.alerts.alert_delivery import (
    MAX_DELIVERY_SECONDS,
    MAX_NOTES_LENGTH,
    AlertDeliveryService,
    EmailChannel,
    NotificationChannel,
    WebhookChannel,
    WebSocketChannel,
)


# ============================================================
# Helper utilities
# ============================================================


def _run(coro):
    """Run an async coroutine synchronously for test compatibility."""
    return asyncio.run(coro)


def _make_alert(
    alert_id: uuid.UUID | None = None,
    severity: str = "high",
    title: str = "Test alert title",
    summary: str = "Test alert summary",
    trigger_type: str = "threat_score_threshold",
    source_event_id: str | None = "event_001",
    entity_references: list | None = None,
    created_at: datetime | None = None,
    acknowledged_at: datetime | None = None,
    acknowledged_by: uuid.UUID | None = None,
    escalated: bool = False,
    notes: str | None = None,
) -> Alert:
    """Create a test Alert instance with specified attributes."""
    alert = Alert(
        alert_id=alert_id or uuid.uuid4(),
        severity=severity,
        title=title,
        summary=summary,
        trigger_type=trigger_type,
        source_event_id=source_event_id,
        entity_references=entity_references or [],
        created_at=created_at or datetime.now(timezone.utc),
        acknowledged_at=acknowledged_at,
        acknowledged_by=acknowledged_by,
        escalated=escalated,
        notes=notes,
    )
    return alert


def _make_mock_db(alert: Alert | None = None):
    """Create a mock async database session.

    Args:
        alert: Alert to return from scalar_one_or_none queries.
    """
    mock_db = AsyncMock()

    # Mock execute -> result -> scalar_one_or_none chain
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = alert
    mock_db.execute = AsyncMock(return_value=mock_result)
    mock_db.add = MagicMock()
    mock_db.flush = AsyncMock()
    mock_db.refresh = AsyncMock()

    return mock_db


# ============================================================
# Constants tests
# ============================================================


class TestConstants:
    """Tests for module constants."""

    def test_max_notes_length(self):
        """MAX_NOTES_LENGTH is 5000 chars per Requirement 10.6."""
        assert MAX_NOTES_LENGTH == 5000

    def test_max_delivery_seconds(self):
        """MAX_DELIVERY_SECONDS is 5 per Requirement 10.3."""
        assert MAX_DELIVERY_SECONDS == 5


# ============================================================
# WebSocketChannel tests
# ============================================================


class TestWebSocketChannel:
    """Tests for WebSocket delivery channel."""

    def test_send_succeeds_with_connection_manager(self):
        """WebSocket delivery succeeds when connection manager is available."""
        mock_manager = AsyncMock()
        mock_manager.broadcast = AsyncMock()
        channel = WebSocketChannel(connection_manager=mock_manager)

        alert_data = {"alert_id": str(uuid.uuid4()), "severity": "high"}
        result = _run(channel.send(alert_data))

        assert result is True
        mock_manager.broadcast.assert_awaited_once()

    def test_send_succeeds_without_connection_manager(self):
        """WebSocket delivery returns True even without manager (graceful)."""
        channel = WebSocketChannel(connection_manager=None)
        alert_data = {"alert_id": str(uuid.uuid4()), "severity": "high"}
        result = _run(channel.send(alert_data))

        # No manager means nothing to broadcast to, but doesn't error
        assert result is True

    def test_send_timeout_returns_false(self):
        """WebSocket delivery returns False when exceeding 5-second timeout."""

        async def slow_broadcast(*args, **kwargs):
            await asyncio.sleep(10)  # Exceeds MAX_DELIVERY_SECONDS

        mock_manager = AsyncMock()
        mock_manager.broadcast = slow_broadcast
        channel = WebSocketChannel(connection_manager=mock_manager)

        alert_data = {"alert_id": str(uuid.uuid4()), "severity": "critical"}
        result = _run(channel.send(alert_data))

        assert result is False

    def test_send_exception_returns_false(self):
        """WebSocket delivery returns False on connection manager exception."""
        mock_manager = AsyncMock()
        mock_manager.broadcast = AsyncMock(side_effect=RuntimeError("connection lost"))
        channel = WebSocketChannel(connection_manager=mock_manager)

        alert_data = {"alert_id": str(uuid.uuid4()), "severity": "medium"}
        result = _run(channel.send(alert_data))

        assert result is False


# ============================================================
# EmailChannel tests
# ============================================================


class TestEmailChannel:
    """Tests for email notification channel."""

    def test_send_without_config_returns_false(self):
        """Email channel returns False when not configured."""
        channel = EmailChannel(smtp_config=None)
        alert_data = {"alert_id": str(uuid.uuid4()), "severity": "high"}
        result = _run(channel.send(alert_data))
        assert result is False

    def test_send_with_config_returns_true(self):
        """Email channel returns True when configured."""
        channel = EmailChannel(smtp_config={"host": "smtp.example.com", "port": 587})
        alert_data = {"alert_id": str(uuid.uuid4()), "severity": "high"}
        result = _run(channel.send(alert_data))
        assert result is True


# ============================================================
# WebhookChannel tests
# ============================================================


class TestWebhookChannel:
    """Tests for webhook notification channel."""

    def test_send_without_url_returns_false(self):
        """Webhook channel returns False when URL is not configured."""
        channel = WebhookChannel(webhook_url=None)
        alert_data = {"alert_id": str(uuid.uuid4()), "severity": "high"}
        result = _run(channel.send(alert_data))
        assert result is False

    def test_send_with_url_returns_true(self):
        """Webhook channel returns True when URL is configured."""
        channel = WebhookChannel(webhook_url="https://hooks.example.com/alert")
        alert_data = {"alert_id": str(uuid.uuid4()), "severity": "high"}
        result = _run(channel.send(alert_data))
        assert result is True

    def test_custom_headers_accepted(self):
        """Webhook channel accepts custom headers."""
        channel = WebhookChannel(
            webhook_url="https://hooks.example.com/alert",
            headers={"Authorization": "Bearer token123"},
        )
        assert channel._headers == {"Authorization": "Bearer token123"}


# ============================================================
# AlertDeliveryService - deliver_alert tests
# ============================================================


class TestAlertDeliveryServiceDeliver:
    """Tests for alert delivery functionality."""

    def test_deliver_alert_calls_websocket(self):
        """deliver_alert sends alert via WebSocket channel."""
        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=True)
        service = AlertDeliveryService(websocket_channel=mock_ws)

        alert = _make_alert()
        mock_db = _make_mock_db()

        _run(service.deliver_alert(alert, mock_db))

        mock_ws.send.assert_awaited_once()
        call_data = mock_ws.send.call_args[0][0]
        assert call_data["alert_id"] == str(alert.alert_id)

    def test_deliver_alert_calls_additional_channels(self):
        """deliver_alert sends to all configured notification channels."""
        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=True)

        mock_email = AsyncMock(spec=NotificationChannel)
        mock_email.send = AsyncMock(return_value=True)

        mock_webhook = AsyncMock(spec=NotificationChannel)
        mock_webhook.send = AsyncMock(return_value=True)

        service = AlertDeliveryService(
            websocket_channel=mock_ws,
            notification_channels=[mock_email, mock_webhook],
        )

        alert = _make_alert()
        mock_db = _make_mock_db()

        _run(service.deliver_alert(alert, mock_db))

        mock_ws.send.assert_awaited_once()
        mock_email.send.assert_awaited_once()
        mock_webhook.send.assert_awaited_once()

    def test_deliver_alert_continues_on_channel_failure(self):
        """deliver_alert continues even if a notification channel fails."""
        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=True)

        mock_failing = AsyncMock(spec=NotificationChannel)
        mock_failing.send = AsyncMock(side_effect=RuntimeError("fail"))

        mock_ok = AsyncMock(spec=NotificationChannel)
        mock_ok.send = AsyncMock(return_value=True)

        service = AlertDeliveryService(
            websocket_channel=mock_ws,
            notification_channels=[mock_failing, mock_ok],
        )

        alert = _make_alert()
        mock_db = _make_mock_db()

        # Should not raise
        _run(service.deliver_alert(alert, mock_db))

        mock_ok.send.assert_awaited_once()

    def test_deliver_alert_handles_websocket_failure(self):
        """deliver_alert handles WebSocket delivery failure gracefully."""
        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=False)
        service = AlertDeliveryService(websocket_channel=mock_ws)

        alert = _make_alert()
        mock_db = _make_mock_db()

        # Should not raise even if WebSocket fails
        _run(service.deliver_alert(alert, mock_db))


# ============================================================
# AlertDeliveryService - acknowledge_alert tests
# ============================================================


class TestAlertDeliveryServiceAcknowledge:
    """Tests for alert acknowledgment functionality."""

    def test_acknowledge_sets_acknowledged_fields(self):
        """acknowledge_alert sets acknowledged_at and acknowledged_by."""
        alert_id = uuid.uuid4()
        analyst_id = uuid.uuid4()
        alert = _make_alert(alert_id=alert_id)

        mock_db = _make_mock_db(alert)

        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=True)
        service = AlertDeliveryService(websocket_channel=mock_ws)

        result = _run(service.acknowledge_alert(alert_id, analyst_id, "Test note", mock_db))

        assert result.acknowledged_at is not None
        assert result.acknowledged_by == analyst_id

    def test_acknowledge_records_audit_trail(self):
        """acknowledge_alert creates AlertAuditTrail with action='acknowledged'."""
        alert_id = uuid.uuid4()
        analyst_id = uuid.uuid4()
        alert = _make_alert(alert_id=alert_id)

        mock_db = _make_mock_db(alert)
        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=True)
        service = AlertDeliveryService(websocket_channel=mock_ws)

        _run(service.acknowledge_alert(alert_id, analyst_id, "Investigating", mock_db))

        # Check that db.add was called with an AlertAuditTrail entry
        add_calls = mock_db.add.call_args_list
        audit_entries = [
            call[0][0] for call in add_calls
            if isinstance(call[0][0], AlertAuditTrail)
        ]
        assert len(audit_entries) == 1
        audit = audit_entries[0]
        assert audit.action == "acknowledged"
        assert audit.analyst_id == analyst_id
        assert audit.notes == "Investigating"
        assert audit.alert_id == alert_id

    def test_acknowledge_truncates_notes_over_5000_chars(self):
        """acknowledge_alert truncates notes exceeding 5000 characters."""
        alert_id = uuid.uuid4()
        analyst_id = uuid.uuid4()
        alert = _make_alert(alert_id=alert_id)

        long_notes = "x" * 6000  # Exceeds MAX_NOTES_LENGTH

        mock_db = _make_mock_db(alert)
        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=True)
        service = AlertDeliveryService(websocket_channel=mock_ws)

        _run(service.acknowledge_alert(alert_id, analyst_id, long_notes, mock_db))

        # Verify the audit trail notes are truncated
        add_calls = mock_db.add.call_args_list
        audit_entries = [
            call[0][0] for call in add_calls
            if isinstance(call[0][0], AlertAuditTrail)
        ]
        assert len(audit_entries) == 1
        assert len(audit_entries[0].notes) == MAX_NOTES_LENGTH

    def test_acknowledge_with_none_notes(self):
        """acknowledge_alert works with None notes."""
        alert_id = uuid.uuid4()
        analyst_id = uuid.uuid4()
        alert = _make_alert(alert_id=alert_id)

        mock_db = _make_mock_db(alert)
        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=True)
        service = AlertDeliveryService(websocket_channel=mock_ws)

        result = _run(service.acknowledge_alert(alert_id, analyst_id, None, mock_db))

        assert result.acknowledged_at is not None
        assert result.acknowledged_by == analyst_id

    def test_acknowledge_nonexistent_alert_raises_error(self):
        """acknowledge_alert raises ValueError for non-existent alert."""
        alert_id = uuid.uuid4()
        analyst_id = uuid.uuid4()

        mock_db = _make_mock_db(alert=None)  # No alert found
        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=True)
        service = AlertDeliveryService(websocket_channel=mock_ws)

        with pytest.raises(ValueError, match="not found"):
            _run(service.acknowledge_alert(alert_id, analyst_id, "note", mock_db))

    def test_acknowledge_broadcasts_status_change(self):
        """acknowledge_alert broadcasts status change via WebSocket."""
        alert_id = uuid.uuid4()
        analyst_id = uuid.uuid4()
        alert = _make_alert(alert_id=alert_id)

        mock_db = _make_mock_db(alert)
        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=True)
        service = AlertDeliveryService(websocket_channel=mock_ws)

        _run(service.acknowledge_alert(alert_id, analyst_id, None, mock_db))

        # WebSocket send should be called for the status change broadcast
        assert mock_ws.send.await_count >= 1


# ============================================================
# AlertDeliveryService - dismiss_alert tests
# ============================================================


class TestAlertDeliveryServiceDismiss:
    """Tests for alert dismissal functionality."""

    def test_dismiss_records_audit_trail(self):
        """dismiss_alert creates AlertAuditTrail with action='dismissed'."""
        alert_id = uuid.uuid4()
        analyst_id = uuid.uuid4()
        alert = _make_alert(alert_id=alert_id)

        mock_db = _make_mock_db(alert)
        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=True)
        service = AlertDeliveryService(websocket_channel=mock_ws)

        _run(service.dismiss_alert(alert_id, analyst_id, "False positive", mock_db))

        # Check audit trail
        add_calls = mock_db.add.call_args_list
        audit_entries = [
            call[0][0] for call in add_calls
            if isinstance(call[0][0], AlertAuditTrail)
        ]
        assert len(audit_entries) == 1
        audit = audit_entries[0]
        assert audit.action == "dismissed"
        assert audit.analyst_id == analyst_id
        assert audit.notes == "False positive"

    def test_dismiss_truncates_long_notes(self):
        """dismiss_alert truncates notes exceeding 5000 characters."""
        alert_id = uuid.uuid4()
        analyst_id = uuid.uuid4()
        alert = _make_alert(alert_id=alert_id)

        long_notes = "y" * 7000

        mock_db = _make_mock_db(alert)
        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=True)
        service = AlertDeliveryService(websocket_channel=mock_ws)

        _run(service.dismiss_alert(alert_id, analyst_id, long_notes, mock_db))

        add_calls = mock_db.add.call_args_list
        audit_entries = [
            call[0][0] for call in add_calls
            if isinstance(call[0][0], AlertAuditTrail)
        ]
        assert len(audit_entries) == 1
        assert len(audit_entries[0].notes) == MAX_NOTES_LENGTH

    def test_dismiss_nonexistent_alert_raises_error(self):
        """dismiss_alert raises ValueError for non-existent alert."""
        alert_id = uuid.uuid4()
        analyst_id = uuid.uuid4()

        mock_db = _make_mock_db(alert=None)
        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=True)
        service = AlertDeliveryService(websocket_channel=mock_ws)

        with pytest.raises(ValueError, match="not found"):
            _run(service.dismiss_alert(alert_id, analyst_id, None, mock_db))

    def test_dismiss_with_none_notes(self):
        """dismiss_alert works with None notes."""
        alert_id = uuid.uuid4()
        analyst_id = uuid.uuid4()
        alert = _make_alert(alert_id=alert_id)

        mock_db = _make_mock_db(alert)
        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=True)
        service = AlertDeliveryService(websocket_channel=mock_ws)

        result = _run(service.dismiss_alert(alert_id, analyst_id, None, mock_db))
        assert result is not None

    def test_dismiss_broadcasts_status_change(self):
        """dismiss_alert broadcasts status change via WebSocket."""
        alert_id = uuid.uuid4()
        analyst_id = uuid.uuid4()
        alert = _make_alert(alert_id=alert_id)

        mock_db = _make_mock_db(alert)
        mock_ws = AsyncMock(spec=WebSocketChannel)
        mock_ws.send = AsyncMock(return_value=True)
        service = AlertDeliveryService(websocket_channel=mock_ws)

        _run(service.dismiss_alert(alert_id, analyst_id, None, mock_db))

        assert mock_ws.send.await_count >= 1


# ============================================================
# AlertDeliveryService - rule evaluation failure handling tests
# ============================================================


class TestAlertDeliveryServiceRuleFailure:
    """Tests for rule evaluation failure handling (Req 10.7)."""

    def test_handle_rule_evaluation_failure_does_not_raise(self):
        """handle_rule_evaluation_failure logs error without raising."""
        service = AlertDeliveryService()

        # Should not raise
        _run(
            service.handle_rule_evaluation_failure(
                rule_id="rule_123",
                error=RuntimeError("database timeout"),
                cycle_id="cycle_001",
            )
        )

    def test_handle_rule_evaluation_failure_without_cycle_id(self):
        """handle_rule_evaluation_failure works without cycle_id."""
        service = AlertDeliveryService()

        _run(
            service.handle_rule_evaluation_failure(
                rule_id="rule_456",
                error=ValueError("invalid condition"),
            )
        )

    def test_handle_rule_evaluation_failure_logs_error(self):
        """handle_rule_evaluation_failure logs the failure details."""
        service = AlertDeliveryService()

        with patch("app.services.alerts.alert_delivery.logger") as mock_logger:
            _run(
                service.handle_rule_evaluation_failure(
                    rule_id="rule_789",
                    error=RuntimeError("connection refused"),
                    cycle_id="cycle_002",
                )
            )

            mock_logger.error.assert_called_once()
            call_args = mock_logger.error.call_args[0]
            assert "rule_789" in call_args[0] % call_args[1:]
            assert "cycle_002" in call_args[0] % call_args[1:]


# ============================================================
# AlertDeliveryService - serialization tests
# ============================================================


class TestAlertSerialization:
    """Tests for alert serialization."""

    def test_serialize_alert_includes_all_fields(self):
        """_serialize_alert includes all required alert fields."""
        alert_id = uuid.uuid4()
        entity_ref = uuid.uuid4()
        now = datetime.now(timezone.utc)
        alert = _make_alert(
            alert_id=alert_id,
            severity="critical",
            title="Critical Alert",
            summary="Something bad happened",
            trigger_type="dark_vessel",
            source_event_id="evt_100",
            entity_references=[entity_ref],
            created_at=now,
        )

        service = AlertDeliveryService()
        data = service._serialize_alert(alert)

        assert data["alert_id"] == str(alert_id)
        assert data["severity"] == "critical"
        assert data["title"] == "Critical Alert"
        assert data["summary"] == "Something bad happened"
        assert data["trigger_type"] == "dark_vessel"
        assert data["source_event_id"] == "evt_100"
        assert str(entity_ref) in data["entity_references"]
        assert data["created_at"] == now.isoformat()
        assert data["acknowledged_at"] is None
        assert data["acknowledged_by"] is None
        assert data["escalated"] is False

    def test_serialize_alert_with_acknowledged_fields(self):
        """_serialize_alert includes acknowledged fields when set."""
        analyst_id = uuid.uuid4()
        now = datetime.now(timezone.utc)
        alert = _make_alert(
            acknowledged_at=now,
            acknowledged_by=analyst_id,
        )

        service = AlertDeliveryService()
        data = service._serialize_alert(alert)

        assert data["acknowledged_at"] == now.isoformat()
        assert data["acknowledged_by"] == str(analyst_id)


# ============================================================
# Integration-style test: default service creation
# ============================================================


class TestAlertDeliveryServiceInit:
    """Tests for AlertDeliveryService initialization."""

    def test_default_initialization(self):
        """AlertDeliveryService can be initialized with defaults."""
        service = AlertDeliveryService()
        assert service._websocket_channel is not None
        assert service._notification_channels == []

    def test_custom_channels(self):
        """AlertDeliveryService accepts custom notification channels."""
        ws = WebSocketChannel()
        email = EmailChannel(smtp_config={"host": "smtp.test.com"})
        webhook = WebhookChannel(webhook_url="https://hooks.test.com")

        service = AlertDeliveryService(
            websocket_channel=ws,
            notification_channels=[email, webhook],
        )

        assert service._websocket_channel is ws
        assert len(service._notification_channels) == 2
