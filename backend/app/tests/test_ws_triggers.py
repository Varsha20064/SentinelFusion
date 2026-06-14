"""Unit tests for WebSocket notification triggers.

Tests the WebSocketNotificationTrigger class methods:
- notify_alert_created: broadcasts new alerts to the alerts channel
- notify_alert_acknowledged: propagates acknowledgment within 5 seconds
- notify_entity_updated: broadcasts entity changes to entities channel
- notify_graph_updated: broadcasts graph changes to graph channel
- emit_pg_notify: sends PostgreSQL NOTIFY for cross-process distribution
- Integration helpers: on_alert_created, on_alert_acknowledged, etc.

Requirements traced: 11.6, 11.8
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest


def _run(coro):
    """Run an async coroutine synchronously for test compatibility."""
    return asyncio.run(coro)


class MockConnectionManager:
    """Mock ConnectionManager that records broadcast calls."""

    def __init__(self):
        self.broadcasts: list[tuple[str, dict]] = []
        self.broadcast_delay: float = 0.0
        self.broadcast_error: Exception | None = None

    async def broadcast(self, channel, message):
        if self.broadcast_error:
            raise self.broadcast_error
        if self.broadcast_delay > 0:
            await asyncio.sleep(self.broadcast_delay)
        self.broadcasts.append((channel if isinstance(channel, str) else channel.value, message))


class MockAlert:
    """Mock Alert model for testing."""

    def __init__(
        self,
        alert_id=None,
        severity="high",
        title="Test alert",
        summary="Test summary",
        trigger_type="threat_score_threshold",
        source_event_id=None,
        entity_references=None,
        created_at=None,
    ):
        self.alert_id = alert_id or uuid4()
        self.severity = severity
        self.title = title
        self.summary = summary
        self.trigger_type = trigger_type
        self.source_event_id = source_event_id
        self.entity_references = entity_references or []
        self.created_at = created_at or datetime.now(timezone.utc)


class MockAsyncSession:
    """Mock AsyncSession for testing pg_notify."""

    def __init__(self):
        self.executed_statements: list[tuple] = []
        self.execute_error: Exception | None = None

    async def execute(self, stmt, params=None):
        if self.execute_error:
            raise self.execute_error
        self.executed_statements.append((stmt, params))
        return MagicMock()


# ============================================================
# notify_alert_created Tests
# ============================================================


class TestNotifyAlertCreated:
    """Tests for notify_alert_created method."""

    def test_broadcasts_to_alerts_channel(self):
        """notify_alert_created broadcasts to the alerts channel."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            alert = MockAlert(severity="critical", title="High threat detected")
            await trigger.notify_alert_created(alert)

            assert len(mgr.broadcasts) == 1
            channel, message = mgr.broadcasts[0]
            assert channel == "alerts"
            assert message["type"] == "alert_created"
            assert message["data"]["severity"] == "critical"
            assert message["data"]["title"] == "High threat detected"
            assert "timestamp" in message

        _run(_test())

    def test_serializes_alert_fields(self):
        """notify_alert_created includes all required alert fields."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            entity_ref = uuid4()
            alert = MockAlert(
                severity="medium",
                title="New relationship",
                summary="Discovered new connection",
                trigger_type="new_relationship",
                source_event_id="evt-001",
                entity_references=[entity_ref],
            )
            await trigger.notify_alert_created(alert)

            data = mgr.broadcasts[0][1]["data"]
            assert data["alert_id"] == str(alert.alert_id)
            assert data["severity"] == "medium"
            assert data["title"] == "New relationship"
            assert data["summary"] == "Discovered new connection"
            assert data["trigger_type"] == "new_relationship"
            assert data["source_event_id"] == "evt-001"
            assert str(entity_ref) in data["entity_references"]
            assert data["created_at"] is not None

        _run(_test())

    def test_handles_broadcast_error_gracefully(self):
        """notify_alert_created logs error but does not raise on broadcast failure."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            mgr.broadcast_error = ConnectionError("WebSocket down")
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            alert = MockAlert()
            # Should not raise
            await trigger.notify_alert_created(alert)

        _run(_test())

    def test_handles_alert_with_no_entity_references(self):
        """notify_alert_created works when entity_references is None."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            alert = MockAlert(entity_references=None)
            await trigger.notify_alert_created(alert)

            data = mgr.broadcasts[0][1]["data"]
            assert data["entity_references"] == []

        _run(_test())


# ============================================================
# notify_alert_acknowledged Tests
# ============================================================


class TestNotifyAlertAcknowledged:
    """Tests for notify_alert_acknowledged method."""

    def test_broadcasts_acknowledgment(self):
        """notify_alert_acknowledged broadcasts to the alerts channel."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            alert_id = uuid4()
            analyst_id = uuid4()
            await trigger.notify_alert_acknowledged(alert_id, analyst_id)

            assert len(mgr.broadcasts) == 1
            channel, message = mgr.broadcasts[0]
            assert channel == "alerts"
            assert message["type"] == "alert_acknowledged"
            assert message["data"]["alert_id"] == str(alert_id)
            assert message["data"]["analyst_id"] == str(analyst_id)
            assert "acknowledged_at" in message["data"]
            assert "timestamp" in message

        _run(_test())

    def test_propagation_within_5_seconds(self):
        """notify_alert_acknowledged completes within 5 seconds (fast broadcast)."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            mgr.broadcast_delay = 0.01  # Fast broadcast
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            alert_id = uuid4()
            analyst_id = uuid4()

            start = asyncio.get_event_loop().time()
            await trigger.notify_alert_acknowledged(alert_id, analyst_id)
            elapsed = asyncio.get_event_loop().time() - start

            assert elapsed < 5.0
            assert len(mgr.broadcasts) == 1

        _run(_test())

    def test_propagation_timeout_handling(self):
        """notify_alert_acknowledged handles timeout if broadcast takes >5 seconds."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            mgr.broadcast_delay = 10.0  # Exceeds 5-second limit
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            alert_id = uuid4()
            analyst_id = uuid4()

            # Should not raise; logs error and returns
            await trigger.notify_alert_acknowledged(alert_id, analyst_id)

        _run(_test())

    def test_handles_broadcast_error_gracefully(self):
        """notify_alert_acknowledged does not raise on broadcast failure."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            mgr.broadcast_error = RuntimeError("Connection lost")
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            alert_id = uuid4()
            analyst_id = uuid4()
            # Should not raise
            await trigger.notify_alert_acknowledged(alert_id, analyst_id)

        _run(_test())


# ============================================================
# notify_entity_updated Tests
# ============================================================


class TestNotifyEntityUpdated:
    """Tests for notify_entity_updated method."""

    def test_broadcasts_to_entities_channel(self):
        """notify_entity_updated broadcasts to the entities channel."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            entity_id = uuid4()
            changes = {"primary_name": "Updated Name", "threat_score": 85}
            await trigger.notify_entity_updated(entity_id, changes)

            assert len(mgr.broadcasts) == 1
            channel, message = mgr.broadcasts[0]
            assert channel == "entities"
            assert message["type"] == "entity_updated"
            assert message["data"]["entity_id"] == str(entity_id)
            assert message["data"]["changes"] == changes
            assert "timestamp" in message

        _run(_test())

    def test_broadcasts_empty_changes(self):
        """notify_entity_updated works with empty changes dict."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            entity_id = uuid4()
            await trigger.notify_entity_updated(entity_id, {})

            data = mgr.broadcasts[0][1]["data"]
            assert data["changes"] == {}

        _run(_test())

    def test_handles_broadcast_error_gracefully(self):
        """notify_entity_updated does not raise on broadcast failure."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            mgr.broadcast_error = OSError("Network error")
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            entity_id = uuid4()
            # Should not raise
            await trigger.notify_entity_updated(entity_id, {"field": "value"})

        _run(_test())


# ============================================================
# notify_graph_updated Tests
# ============================================================


class TestNotifyGraphUpdated:
    """Tests for notify_graph_updated method."""

    def test_broadcasts_node_change(self):
        """notify_graph_updated broadcasts node change to graph channel."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            entity_id = uuid4()
            await trigger.notify_graph_updated(entity_id)

            assert len(mgr.broadcasts) == 1
            channel, message = mgr.broadcasts[0]
            assert channel == "graph"
            assert message["type"] == "graph_updated"
            assert message["data"]["entity_id"] == str(entity_id)
            assert message["data"]["change_type"] == "node"
            assert "relationship" not in message["data"]

        _run(_test())

    def test_broadcasts_edge_change(self):
        """notify_graph_updated broadcasts edge change with relationship data."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            entity_id = uuid4()
            target_id = uuid4()
            rel_data = {
                "target_entity_id": str(target_id),
                "relationship_type": "associated_with",
                "action": "created",
            }
            await trigger.notify_graph_updated(entity_id, relationship_data=rel_data)

            message = mgr.broadcasts[0][1]
            assert message["data"]["change_type"] == "edge"
            assert message["data"]["relationship"] == rel_data

        _run(_test())

    def test_handles_broadcast_error_gracefully(self):
        """notify_graph_updated does not raise on broadcast failure."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            mgr.broadcast_error = RuntimeError("Failed")
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            # Should not raise
            await trigger.notify_graph_updated(uuid4())

        _run(_test())


# ============================================================
# emit_pg_notify Tests
# ============================================================


class TestEmitPgNotify:
    """Tests for emit_pg_notify method."""

    def test_sends_notify_on_valid_channel(self):
        """emit_pg_notify executes pg_notify with correct channel and payload."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            db = MockAsyncSession()
            payload = {"event": "alert_created", "alert_id": "test-123"}

            await trigger.emit_pg_notify("sentinel_alerts", payload, db)

            assert len(db.executed_statements) == 1
            stmt, params = db.executed_statements[0]
            assert params["channel"] == "sentinel_alerts"
            parsed_payload = json.loads(params["payload"])
            assert parsed_payload["event"] == "alert_created"
            assert parsed_payload["alert_id"] == "test-123"

        _run(_test())

    def test_supports_all_valid_channels(self):
        """emit_pg_notify works for all three notification channels."""
        from app.services.notifications.ws_triggers import (
            PG_CHANNEL_ALERTS,
            PG_CHANNEL_ENTITIES,
            PG_CHANNEL_GRAPH,
            WebSocketNotificationTrigger,
        )

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            for channel in [PG_CHANNEL_ALERTS, PG_CHANNEL_ENTITIES, PG_CHANNEL_GRAPH]:
                db = MockAsyncSession()
                await trigger.emit_pg_notify(channel, {"event": "test"}, db)
                assert len(db.executed_statements) == 1

        _run(_test())

    def test_raises_on_invalid_channel(self):
        """emit_pg_notify raises ValueError for unrecognized channels."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)
            db = MockAsyncSession()

            with pytest.raises(ValueError, match="Invalid notification channel"):
                await trigger.emit_pg_notify("invalid_channel", {"event": "test"}, db)

        _run(_test())

    def test_raises_on_db_error(self):
        """emit_pg_notify propagates database errors."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)
            db = MockAsyncSession()
            db.execute_error = RuntimeError("DB connection lost")

            with pytest.raises(RuntimeError, match="DB connection lost"):
                await trigger.emit_pg_notify("sentinel_alerts", {"test": True}, db)

        _run(_test())

    def test_serializes_uuid_in_payload(self):
        """emit_pg_notify properly serializes UUID values in payload."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)
            db = MockAsyncSession()

            test_uuid = uuid4()
            payload = {"entity_id": str(test_uuid), "score": 95}
            await trigger.emit_pg_notify("sentinel_entities", payload, db)

            stmt, params = db.executed_statements[0]
            parsed = json.loads(params["payload"])
            assert parsed["entity_id"] == str(test_uuid)

        _run(_test())


# ============================================================
# Integration Helper Tests
# ============================================================


class TestIntegrationHelpers:
    """Tests for the on_* integration helper methods."""

    def test_on_alert_created_broadcasts_and_notifies(self):
        """on_alert_created broadcasts via WebSocket and emits pg_notify."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)
            db = MockAsyncSession()

            alert = MockAlert(severity="high")
            await trigger.on_alert_created(alert, db=db)

            # Should broadcast via WebSocket
            assert len(mgr.broadcasts) == 1
            assert mgr.broadcasts[0][1]["type"] == "alert_created"

            # Should emit pg_notify
            assert len(db.executed_statements) == 1

        _run(_test())

    def test_on_alert_created_without_db(self):
        """on_alert_created only broadcasts if no db session provided."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)

            alert = MockAlert()
            await trigger.on_alert_created(alert, db=None)

            # Should still broadcast via WebSocket
            assert len(mgr.broadcasts) == 1

        _run(_test())

    def test_on_alert_acknowledged_broadcasts_and_notifies(self):
        """on_alert_acknowledged propagates and emits pg_notify."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)
            db = MockAsyncSession()

            alert_id = uuid4()
            analyst_id = uuid4()
            await trigger.on_alert_acknowledged(alert_id, analyst_id, db=db)

            # Should broadcast acknowledgment
            assert len(mgr.broadcasts) == 1
            assert mgr.broadcasts[0][1]["type"] == "alert_acknowledged"

            # Should emit pg_notify
            assert len(db.executed_statements) == 1

        _run(_test())

    def test_on_entity_updated_broadcasts_and_notifies(self):
        """on_entity_updated broadcasts entity change and emits pg_notify."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)
            db = MockAsyncSession()

            entity_id = uuid4()
            changes = {"primary_name": "New Name"}
            await trigger.on_entity_updated(entity_id, changes, db=db)

            assert len(mgr.broadcasts) == 1
            assert mgr.broadcasts[0][0] == "entities"
            assert mgr.broadcasts[0][1]["type"] == "entity_updated"

            assert len(db.executed_statements) == 1
            _, params = db.executed_statements[0]
            parsed = json.loads(params["payload"])
            assert parsed["event"] == "entity_updated"
            assert "primary_name" in parsed["changed_fields"]

        _run(_test())

    def test_on_graph_updated_node_change(self):
        """on_graph_updated broadcasts node change and emits pg_notify."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)
            db = MockAsyncSession()

            entity_id = uuid4()
            await trigger.on_graph_updated(entity_id, db=db)

            assert len(mgr.broadcasts) == 1
            assert mgr.broadcasts[0][0] == "graph"
            assert mgr.broadcasts[0][1]["data"]["change_type"] == "node"

            assert len(db.executed_statements) == 1
            _, params = db.executed_statements[0]
            parsed = json.loads(params["payload"])
            assert parsed["change_type"] == "node"

        _run(_test())

    def test_on_graph_updated_edge_change(self):
        """on_graph_updated broadcasts edge change with relationship data."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        async def _test():
            mgr = MockConnectionManager()
            trigger = WebSocketNotificationTrigger(connection_manager=mgr)
            db = MockAsyncSession()

            entity_id = uuid4()
            rel_data = {
                "target_entity_id": str(uuid4()),
                "relationship_type": "located_at",
                "action": "reinforced",
            }
            await trigger.on_graph_updated(entity_id, relationship_data=rel_data, db=db)

            message = mgr.broadcasts[0][1]
            assert message["data"]["change_type"] == "edge"

            _, params = db.executed_statements[0]
            parsed = json.loads(params["payload"])
            assert parsed["change_type"] == "edge"
            assert parsed["relationship_type"] == "located_at"

        _run(_test())


# ============================================================
# Default Connection Manager Fallback Tests
# ============================================================


class TestDefaultConnectionManager:
    """Tests for falling back to global connection manager."""

    def test_uses_provided_connection_manager(self):
        """When connection_manager is provided, it is used directly."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        mgr = MockConnectionManager()
        trigger = WebSocketNotificationTrigger(connection_manager=mgr)
        assert trigger.connection_manager is mgr

    def test_falls_back_to_global_manager(self):
        """When no connection_manager is provided, falls back to global."""
        from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

        trigger = WebSocketNotificationTrigger(connection_manager=None)

        mock_global_mgr = MockConnectionManager()
        with patch("app.api.websocket.manager", mock_global_mgr):
            # The property should import and return the global manager
            result = trigger.connection_manager
            assert result is mock_global_mgr
