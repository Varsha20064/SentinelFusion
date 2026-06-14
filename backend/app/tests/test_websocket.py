"""Unit tests for the WebSocket server module.

Tests the ConnectionManager class, authentication logic, and WebSocket
endpoint handler behavior in isolation (without actual WebSocket connections).

Requirements traced: 11.6, 11.7
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ============================================================
# Helpers
# ============================================================


def _run(coro):
    """Run an async coroutine synchronously for test compatibility."""
    return asyncio.run(coro)


class MockWebSocket:
    """Mock WebSocket for testing connection management."""

    def __init__(self, query_params: dict | None = None):
        self.query_params = query_params or {}
        self.accepted = False
        self.closed = False
        self.close_code = None
        self.sent_messages: list[str] = []

    async def accept(self):
        self.accepted = True

    async def close(self, code: int = 1000):
        self.closed = True
        self.close_code = code

    async def send_text(self, data: str):
        self.sent_messages.append(data)

    async def receive_text(self) -> str:
        raise Exception("WebSocketDisconnect")


# ============================================================
# ConnectionManager Tests
# ============================================================


class TestConnectionManager:
    """Tests for the ConnectionManager class."""

    def _make_manager(self):
        """Create a fresh ConnectionManager for each test."""
        from app.api.websocket import ConnectionManager

        return ConnectionManager()

    def test_initial_state(self):
        """ConnectionManager starts with no active connections."""
        from app.api.websocket import Channel

        mgr = self._make_manager()
        assert mgr.get_connection_count() == 0
        assert mgr.get_connection_count(Channel.ALERTS) == 0
        assert mgr.get_connection_count(Channel.ENTITIES) == 0
        assert mgr.get_connection_count(Channel.GRAPH) == 0

    def test_connect_adds_to_channel(self):
        """connect() accepts WebSocket and registers it in the correct channel."""
        from app.api.websocket import Channel

        mgr = self._make_manager()
        ws = MockWebSocket()

        conn_info = _run(mgr.connect(ws, Channel.ALERTS, "user-123"))

        assert ws.accepted is True
        assert mgr.get_connection_count(Channel.ALERTS) == 1
        assert mgr.get_connection_count(Channel.ENTITIES) == 0
        assert conn_info.user_id == "user-123"
        assert conn_info.channel == Channel.ALERTS

        # Should have sent connection confirmation
        assert len(ws.sent_messages) == 1
        msg = json.loads(ws.sent_messages[0])
        assert msg["type"] == "connection_established"
        assert msg["channel"] == "alerts"

    def test_connect_multiple_channels(self):
        """Multiple connections can exist on different channels."""
        from app.api.websocket import Channel

        async def _test():
            mgr = self._make_manager()
            ws1 = MockWebSocket()
            ws2 = MockWebSocket()
            ws3 = MockWebSocket()

            await mgr.connect(ws1, Channel.ALERTS, "user-1")
            await mgr.connect(ws2, Channel.ENTITIES, "user-2")
            await mgr.connect(ws3, Channel.GRAPH, "user-3")

            assert mgr.get_connection_count() == 3
            assert mgr.get_connection_count(Channel.ALERTS) == 1
            assert mgr.get_connection_count(Channel.ENTITIES) == 1
            assert mgr.get_connection_count(Channel.GRAPH) == 1

        _run(_test())

    def test_disconnect_removes_from_channel(self):
        """disconnect() removes the WebSocket from its channel."""
        from app.api.websocket import Channel

        async def _test():
            mgr = self._make_manager()
            ws = MockWebSocket()
            await mgr.connect(ws, Channel.ALERTS, "user-123")
            assert mgr.get_connection_count(Channel.ALERTS) == 1

            await mgr.disconnect(ws, Channel.ALERTS)
            assert mgr.get_connection_count(Channel.ALERTS) == 0

        _run(_test())

    def test_disconnect_only_removes_target(self):
        """disconnect() only removes the specified connection, not others."""
        from app.api.websocket import Channel

        async def _test():
            mgr = self._make_manager()
            ws1 = MockWebSocket()
            ws2 = MockWebSocket()

            await mgr.connect(ws1, Channel.ALERTS, "user-1")
            await mgr.connect(ws2, Channel.ALERTS, "user-2")
            assert mgr.get_connection_count(Channel.ALERTS) == 2

            await mgr.disconnect(ws1, Channel.ALERTS)
            assert mgr.get_connection_count(Channel.ALERTS) == 1

        _run(_test())

    def test_broadcast_sends_to_all_on_channel(self):
        """broadcast() sends the message to all connections on the target channel."""
        from app.api.websocket import Channel

        async def _test():
            mgr = self._make_manager()
            ws1 = MockWebSocket()
            ws2 = MockWebSocket()
            ws_other = MockWebSocket()

            await mgr.connect(ws1, Channel.ALERTS, "user-1")
            await mgr.connect(ws2, Channel.ALERTS, "user-2")
            await mgr.connect(ws_other, Channel.ENTITIES, "user-3")

            test_msg = {"type": "new_alert", "data": {"alert_id": "abc"}}
            await mgr.broadcast(Channel.ALERTS, test_msg)

            # Both alert channel connections should receive the message
            # (index 1 because index 0 is the connection_established message)
            assert len(ws1.sent_messages) == 2
            assert len(ws2.sent_messages) == 2
            # The entities channel connection should NOT receive it
            assert len(ws_other.sent_messages) == 1  # Only connection_established

            # Verify the broadcast message content
            received_1 = json.loads(ws1.sent_messages[1])
            received_2 = json.loads(ws2.sent_messages[1])
            assert received_1 == test_msg
            assert received_2 == test_msg

        _run(_test())

    def test_broadcast_with_string_channel(self):
        """broadcast() accepts string channel names for compatibility."""
        from app.api.websocket import Channel

        async def _test():
            mgr = self._make_manager()
            ws = MockWebSocket()
            await mgr.connect(ws, Channel.ALERTS, "user-1")

            test_msg = {"type": "test", "data": "hello"}
            await mgr.broadcast("alerts", test_msg)

            assert len(ws.sent_messages) == 2  # connection_established + broadcast
            received = json.loads(ws.sent_messages[1])
            assert received == test_msg

        _run(_test())

    def test_broadcast_unknown_channel_does_not_error(self):
        """broadcast() with an unknown channel name logs a warning but doesn't crash."""
        mgr = self._make_manager()
        # Should not raise
        _run(mgr.broadcast("nonexistent_channel", {"type": "test"}))

    def test_broadcast_cleans_dead_connections(self):
        """broadcast() removes connections that fail to receive messages."""
        from app.api.websocket import Channel

        async def _test():
            mgr = self._make_manager()
            ws_good = MockWebSocket()
            ws_dead = MockWebSocket()

            await mgr.connect(ws_good, Channel.ALERTS, "user-1")
            await mgr.connect(ws_dead, Channel.ALERTS, "user-2")
            assert mgr.get_connection_count(Channel.ALERTS) == 2

            # Make ws_dead raise on send
            async def broken_send(data):
                raise ConnectionError("Connection reset")

            ws_dead.send_text = broken_send

            await mgr.broadcast(Channel.ALERTS, {"type": "test"})

            # Dead connection should be cleaned up
            assert mgr.get_connection_count(Channel.ALERTS) == 1

        _run(_test())

    def test_send_personal(self):
        """send_personal() sends a message to a specific WebSocket."""
        mgr = self._make_manager()
        ws = MockWebSocket()
        test_msg = {"type": "personal", "data": "hello"}

        _run(mgr.send_personal(ws, test_msg))

        assert len(ws.sent_messages) == 1
        received = json.loads(ws.sent_messages[0])
        assert received == test_msg

    def test_broadcast_to_all(self):
        """broadcast_to_all() sends a message to connections on all channels."""
        from app.api.websocket import Channel

        async def _test():
            mgr = self._make_manager()
            ws1 = MockWebSocket()
            ws2 = MockWebSocket()
            ws3 = MockWebSocket()

            await mgr.connect(ws1, Channel.ALERTS, "user-1")
            await mgr.connect(ws2, Channel.ENTITIES, "user-2")
            await mgr.connect(ws3, Channel.GRAPH, "user-3")

            test_msg = {"type": "system", "message": "maintenance"}
            await mgr.broadcast_to_all(test_msg)

            # Each should have connection_established + the broadcast
            for ws in [ws1, ws2, ws3]:
                assert len(ws.sent_messages) == 2
                received = json.loads(ws.sent_messages[1])
                assert received == test_msg

        _run(_test())


# ============================================================
# Authentication Tests
# ============================================================


class TestAuthentication:
    """Tests for WebSocket JWT authentication."""

    def test_authenticate_with_valid_token(self):
        """authenticate() succeeds with a valid JWT token in query params."""
        from app.api.websocket import ConnectionManager

        async def _test():
            mgr = ConnectionManager()
            ws = MockWebSocket(query_params={"token": "valid-token-123"})

            mock_payload = MagicMock()
            mock_payload.sub = "user-456"
            mock_payload.role = "analyst"

            with patch("app.api.websocket.verify_token", return_value=mock_payload):
                payload = await mgr.authenticate(ws)
                assert payload.sub == "user-456"

        _run(_test())

    def test_authenticate_missing_token(self):
        """authenticate() raises TokenVerificationError if no token in query params."""
        from app.api.websocket import ConnectionManager
        from app.core.security import TokenVerificationError

        async def _test():
            mgr = ConnectionManager()
            ws = MockWebSocket(query_params={})

            with pytest.raises(TokenVerificationError, match="Missing authentication token"):
                await mgr.authenticate(ws)

        _run(_test())

    def test_authenticate_invalid_token(self):
        """authenticate() raises TokenVerificationError for invalid/expired tokens."""
        from app.api.websocket import ConnectionManager
        from app.core.security import TokenVerificationError

        async def _test():
            mgr = ConnectionManager()
            ws = MockWebSocket(query_params={"token": "expired-token"})

            with patch(
                "app.api.websocket.verify_token",
                side_effect=TokenVerificationError("Token expired"),
            ):
                with pytest.raises(TokenVerificationError):
                    await mgr.authenticate(ws)

        _run(_test())


# ============================================================
# PostgresNotifyListener Tests
# ============================================================


class TestPostgresNotifyListener:
    """Tests for the PostgreSQL LISTEN/NOTIFY listener."""

    def _make_listener(self):
        """Create a listener with a mock connection manager."""
        from app.api.websocket import ConnectionManager, PostgresNotifyListener

        mgr = ConnectionManager()
        listener = PostgresNotifyListener(
            connection_manager=mgr,
            database_url="postgresql://test:test@localhost/test",
        )
        return listener, mgr

    def test_initial_state(self):
        """Listener starts in stopped state."""
        listener, _ = self._make_listener()
        assert listener.is_running is False

    def test_pg_channel_mapping(self):
        """PG_CHANNEL_MAP maps PostgreSQL channels to WebSocket channels."""
        from app.api.websocket import Channel, PostgresNotifyListener

        assert PostgresNotifyListener.PG_CHANNEL_MAP["sentinel_alerts"] == Channel.ALERTS
        assert PostgresNotifyListener.PG_CHANNEL_MAP["sentinel_entities"] == Channel.ENTITIES
        assert PostgresNotifyListener.PG_CHANNEL_MAP["sentinel_graph"] == Channel.GRAPH

    def test_notification_handler_valid_json(self):
        """_notification_handler parses JSON payload and schedules broadcast."""
        from app.api.websocket import Channel, ConnectionManager, PostgresNotifyListener

        async def _test():
            mgr = ConnectionManager()
            listener = PostgresNotifyListener(mgr, "postgresql://test:test@localhost/test")

            # Connect a WebSocket to receive the broadcast
            ws = MockWebSocket()
            await mgr.connect(ws, Channel.ALERTS, "user-1")

            # Simulate a notification
            payload = json.dumps({"alert_id": "test-123", "severity": "high"})
            listener._notification_handler(None, 1234, "sentinel_alerts", payload)

            # Allow the scheduled task to run
            await asyncio.sleep(0.1)

            # Should have connection_established + the broadcast
            assert len(ws.sent_messages) >= 2
            broadcast_msg = json.loads(ws.sent_messages[1])
            assert broadcast_msg["alert_id"] == "test-123"
            assert broadcast_msg["severity"] == "high"
            assert broadcast_msg["_source"] == "pg_notify"
            assert broadcast_msg["_channel"] == "sentinel_alerts"

        _run(_test())

    def test_notification_handler_invalid_json(self):
        """_notification_handler handles non-JSON payloads gracefully."""
        from app.api.websocket import Channel, ConnectionManager, PostgresNotifyListener

        async def _test():
            mgr = ConnectionManager()
            listener = PostgresNotifyListener(mgr, "postgresql://test:test@localhost/test")

            ws = MockWebSocket()
            await mgr.connect(ws, Channel.ALERTS, "user-1")

            # Simulate a notification with invalid JSON
            listener._notification_handler(None, 1234, "sentinel_alerts", "not-json")

            await asyncio.sleep(0.1)

            # Should still broadcast with raw payload
            assert len(ws.sent_messages) >= 2
            broadcast_msg = json.loads(ws.sent_messages[1])
            assert broadcast_msg["raw"] == "not-json"

        _run(_test())

    def test_notification_handler_unknown_channel(self):
        """_notification_handler ignores notifications from unknown channels."""
        from app.api.websocket import Channel, ConnectionManager, PostgresNotifyListener

        async def _test():
            mgr = ConnectionManager()
            listener = PostgresNotifyListener(mgr, "postgresql://test:test@localhost/test")

            ws = MockWebSocket()
            await mgr.connect(ws, Channel.ALERTS, "user-1")

            # Simulate notification on unknown channel
            listener._notification_handler(None, 1234, "unknown_channel", '{"test": true}')

            await asyncio.sleep(0.1)

            # Should only have the connection_established message
            assert len(ws.sent_messages) == 1

        _run(_test())

    def test_stop_when_not_running(self):
        """stop() is safe to call even when listener is not running."""
        listener, _ = self._make_listener()

        # Should not raise
        _run(listener.stop())
        assert listener.is_running is False


# ============================================================
# WebSocket Endpoint Handler Tests
# ============================================================


class TestWebSocketEndpointHandler:
    """Tests for the _handle_ws_connection handler function."""

    def test_unauthenticated_connection_rejected(self):
        """Connections without valid JWT are closed with policy violation code."""
        from app.api.websocket import Channel, _handle_ws_connection, manager
        from app.core.security import TokenVerificationError

        async def _test():
            ws = MockWebSocket(query_params={})

            with patch.object(
                manager,
                "authenticate",
                side_effect=TokenVerificationError("Missing token"),
            ):
                await _handle_ws_connection(ws, Channel.ALERTS)

            assert ws.closed is True
            assert ws.close_code == 1008  # WS_1008_POLICY_VIOLATION

        _run(_test())

    def test_authenticated_connection_accepted(self):
        """Connections with valid JWT are accepted and registered."""
        from app.api.websocket import Channel, ConnectionManager, _handle_ws_connection

        async def _test():
            # Use a fresh manager for this test
            test_manager = ConnectionManager()
            mock_payload = MagicMock()
            mock_payload.sub = "user-789"

            ws = MockWebSocket(query_params={"token": "valid"})

            with patch("app.api.websocket.manager", test_manager):
                with patch.object(test_manager, "authenticate", return_value=mock_payload):
                    await _handle_ws_connection(ws, Channel.ALERTS)

            # Connection was accepted (then disconnected via exception in receive_text)
            assert ws.accepted is True

        _run(_test())


# ============================================================
# Channel Enum Tests
# ============================================================


class TestChannelEnum:
    """Tests for the Channel enum."""

    def test_channel_values(self):
        """Channel enum has expected values."""
        from app.api.websocket import Channel

        assert Channel.ALERTS.value == "alerts"
        assert Channel.ENTITIES.value == "entities"
        assert Channel.GRAPH.value == "graph"

    def test_channel_from_string(self):
        """Channel can be created from string value."""
        from app.api.websocket import Channel

        assert Channel("alerts") == Channel.ALERTS
        assert Channel("entities") == Channel.ENTITIES
        assert Channel("graph") == Channel.GRAPH
