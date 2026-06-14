"""WebSocket server for real-time push updates to the SentinelFusion dashboard.

Provides WebSocket endpoints for three channels:
- /ws/alerts: Real-time alert stream
- /ws/entities: Entity update stream
- /ws/graph: Graph change stream

Uses PostgreSQL LISTEN/NOTIFY for cross-process event distribution and pushes
events through WebSocket within 10 seconds of data persistence.

JWT authentication is required on WebSocket connect (token passed via query params).

Requirements traced: 11.6, 11.7
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status

from app.core.security import (
    TokenPayload,
    TokenVerificationError,
    verify_token,
)

# WebSocket close codes (defined here to avoid dependency on mocked status module)
WS_1008_POLICY_VIOLATION = 1008

logger = logging.getLogger(__name__)

router = APIRouter()


class Channel(str, Enum):
    """Available WebSocket channels."""

    ALERTS = "alerts"
    ENTITIES = "entities"
    GRAPH = "graph"


@dataclass
class ConnectionInfo:
    """Metadata for an active WebSocket connection."""

    websocket: WebSocket
    user_id: str
    channel: Channel
    connected_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class ConnectionManager:
    """Manages active WebSocket connections per channel.

    Provides methods to:
    - Authenticate and register new connections
    - Remove disconnected connections
    - Broadcast messages to all connections on a channel
    - Send messages to specific connections
    - Track connection status

    Thread-safe for use with asyncio concurrency.
    """

    def __init__(self) -> None:
        """Initialize the connection manager with empty channel registries."""
        # Map of channel -> list of active ConnectionInfo
        self._connections: dict[Channel, list[ConnectionInfo]] = {
            Channel.ALERTS: [],
            Channel.ENTITIES: [],
            Channel.GRAPH: [],
        }
        # Lock for thread-safe connection management
        self._lock = asyncio.Lock()

    @property
    def active_connections(self) -> dict[Channel, list[ConnectionInfo]]:
        """Get the current connection registry (read-only snapshot)."""
        return self._connections

    def get_connection_count(self, channel: Channel | None = None) -> int:
        """Get the number of active connections, optionally filtered by channel.

        Args:
            channel: If specified, count connections for this channel only.
                If None, count all connections across all channels.

        Returns:
            Number of active connections.
        """
        if channel is not None:
            return len(self._connections[channel])
        return sum(len(conns) for conns in self._connections.values())

    async def authenticate(self, websocket: WebSocket) -> TokenPayload:
        """Authenticate a WebSocket connection using JWT.

        Extracts the token from query parameters (key: 'token').
        Validates the token using the same verification logic as REST endpoints.

        Args:
            websocket: The WebSocket connection to authenticate.

        Returns:
            TokenPayload with decoded user claims.

        Raises:
            TokenVerificationError: If the token is missing, expired, or invalid.
        """
        token = websocket.query_params.get("token")
        if not token:
            raise TokenVerificationError("Missing authentication token in query params")

        # verify_token raises specific exceptions for expired/revoked/malformed tokens
        payload = verify_token(token)
        return payload

    async def connect(
        self, websocket: WebSocket, channel: Channel, user_id: str
    ) -> ConnectionInfo:
        """Accept and register a new WebSocket connection.

        Accepts the WebSocket handshake, registers the connection in the
        appropriate channel registry, and sends a confirmation message.

        Args:
            websocket: The WebSocket connection to register.
            channel: The channel to subscribe this connection to.
            user_id: The authenticated user's ID.

        Returns:
            ConnectionInfo for the newly registered connection.
        """
        await websocket.accept()

        conn_info = ConnectionInfo(
            websocket=websocket,
            user_id=user_id,
            channel=channel,
        )

        async with self._lock:
            self._connections[channel].append(conn_info)

        logger.info(
            "WebSocket connected: user=%s channel=%s total_connections=%d",
            user_id,
            channel.value,
            self.get_connection_count(channel),
        )

        # Send connection confirmation
        await self.send_personal(
            websocket,
            {
                "type": "connection_established",
                "channel": channel.value,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )

        return conn_info

    async def disconnect(self, websocket: WebSocket, channel: Channel) -> None:
        """Remove a WebSocket connection from the channel registry.

        Gracefully handles the case where the connection is already removed.

        Args:
            websocket: The WebSocket connection to remove.
            channel: The channel the connection was registered on.
        """
        async with self._lock:
            self._connections[channel] = [
                conn
                for conn in self._connections[channel]
                if conn.websocket is not websocket
            ]

        logger.info(
            "WebSocket disconnected: channel=%s remaining_connections=%d",
            channel.value,
            self.get_connection_count(channel),
        )

    async def broadcast(self, channel: Channel | str, message: dict[str, Any]) -> None:
        """Send a message to all active connections on a channel.

        Failed sends (e.g., due to broken connections) are logged but
        do not prevent delivery to other connections. Dead connections
        are cleaned up automatically.

        Args:
            channel: The channel to broadcast on (Channel enum or string).
            message: The message payload to send as JSON.
        """
        # Support both Channel enum and string for compatibility
        if isinstance(channel, str):
            try:
                channel = Channel(channel)
            except ValueError:
                logger.warning("Unknown channel for broadcast: %s", channel)
                return

        dead_connections: list[WebSocket] = []
        message_json = json.dumps(message, default=str)

        async with self._lock:
            connections = list(self._connections[channel])

        for conn_info in connections:
            try:
                await conn_info.websocket.send_text(message_json)
            except Exception as exc:
                logger.debug(
                    "Failed to send to WebSocket (user=%s, channel=%s): %s",
                    conn_info.user_id,
                    channel.value,
                    exc,
                )
                dead_connections.append(conn_info.websocket)

        # Clean up dead connections
        if dead_connections:
            async with self._lock:
                self._connections[channel] = [
                    conn
                    for conn in self._connections[channel]
                    if conn.websocket not in dead_connections
                ]
            logger.info(
                "Cleaned up %d dead connections on channel %s",
                len(dead_connections),
                channel.value,
            )

    async def send_personal(
        self, websocket: WebSocket, message: dict[str, Any]
    ) -> None:
        """Send a message to a specific WebSocket connection.

        Args:
            websocket: The target WebSocket connection.
            message: The message payload to send as JSON.

        Raises:
            Exception: If the send fails (connection broken, etc.).
        """
        message_json = json.dumps(message, default=str)
        await websocket.send_text(message_json)

    async def broadcast_to_all(self, message: dict[str, Any]) -> None:
        """Send a message to all connections on all channels.

        Useful for system-wide notifications.

        Args:
            message: The message payload to send.
        """
        for channel in Channel:
            await self.broadcast(channel, message)


# Global connection manager instance
manager = ConnectionManager()


class PostgresNotifyListener:
    """Listens for PostgreSQL NOTIFY events and pushes them to WebSocket channels.

    Uses asyncpg's LISTEN/NOTIFY mechanism to detect data changes in PostgreSQL
    and forwards them through the WebSocket connection manager within 10 seconds.

    The listener subscribes to the following PostgreSQL notification channels:
    - sentinel_alerts: Alert creation and status changes
    - sentinel_entities: Entity creation and updates
    - sentinel_graph: Knowledge graph changes

    Requirements traced: 11.6
    """

    # Map PostgreSQL notification channels to WebSocket channels
    PG_CHANNEL_MAP: dict[str, Channel] = {
        "sentinel_alerts": Channel.ALERTS,
        "sentinel_entities": Channel.ENTITIES,
        "sentinel_graph": Channel.GRAPH,
    }

    def __init__(self, connection_manager: ConnectionManager, database_url: str = "") -> None:
        """Initialize the PostgreSQL NOTIFY listener.

        Args:
            connection_manager: The WebSocket connection manager to push events to.
            database_url: PostgreSQL connection URL (asyncpg format).
                If empty, uses the application's configured database URL.
        """
        self._manager = connection_manager
        self._database_url = database_url
        self._connection = None
        self._running = False
        self._task: asyncio.Task | None = None

    @property
    def is_running(self) -> bool:
        """Check if the listener is currently active."""
        return self._running

    async def start(self) -> None:
        """Start listening for PostgreSQL NOTIFY events.

        Establishes a dedicated asyncpg connection and subscribes to
        notification channels. Runs as a background task.
        """
        if self._running:
            logger.warning("PostgresNotifyListener is already running")
            return

        self._running = True
        self._task = asyncio.create_task(self._listen_loop())
        logger.info("PostgresNotifyListener started")

    async def stop(self) -> None:
        """Stop listening for PostgreSQL NOTIFY events.

        Cancels the background listener task and closes the database connection.
        """
        self._running = False

        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        if self._connection is not None:
            try:
                await self._connection.close()
            except Exception:
                pass
            self._connection = None

        logger.info("PostgresNotifyListener stopped")

    async def _listen_loop(self) -> None:
        """Main listener loop that connects and listens for NOTIFY events.

        Automatically reconnects on connection loss with a 5-second delay.
        """
        while self._running:
            try:
                await self._connect_and_listen()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error(
                    "PostgresNotifyListener connection error: %s. Reconnecting in 5s...",
                    exc,
                )
                await asyncio.sleep(5)

    async def _connect_and_listen(self) -> None:
        """Connect to PostgreSQL and listen for notifications.

        Uses asyncpg for low-level LISTEN/NOTIFY support. Converts
        the SQLAlchemy-style URL to asyncpg format if needed.
        """
        try:
            import asyncpg
        except ImportError:
            logger.error(
                "asyncpg is required for PostgreSQL LISTEN/NOTIFY. "
                "Install with: pip install asyncpg"
            )
            self._running = False
            return

        # Convert SQLAlchemy URL to asyncpg format
        dsn = self._database_url
        if dsn.startswith("postgresql+asyncpg://"):
            dsn = dsn.replace("postgresql+asyncpg://", "postgresql://")

        self._connection = await asyncpg.connect(dsn)

        # Register notification handler
        for pg_channel in self.PG_CHANNEL_MAP:
            await self._connection.add_listener(pg_channel, self._notification_handler)
            await self._connection.execute(f"LISTEN {pg_channel}")

        logger.info(
            "PostgresNotifyListener subscribed to channels: %s",
            list(self.PG_CHANNEL_MAP.keys()),
        )

        # Keep connection alive
        try:
            while self._running:
                await asyncio.sleep(1)
        finally:
            for pg_channel in self.PG_CHANNEL_MAP:
                try:
                    await self._connection.remove_listener(pg_channel, self._notification_handler)
                except Exception:
                    pass

    def _notification_handler(
        self, connection: Any, pid: int, channel: str, payload: str
    ) -> None:
        """Handle a PostgreSQL NOTIFY event.

        Parses the notification payload and schedules a WebSocket broadcast.

        Args:
            connection: The asyncpg connection that received the notification.
            pid: Process ID of the notifying backend.
            channel: The PostgreSQL notification channel name.
            payload: The notification payload (JSON string).
        """
        ws_channel = self.PG_CHANNEL_MAP.get(channel)
        if ws_channel is None:
            logger.warning("Received notification on unknown channel: %s", channel)
            return

        try:
            message = json.loads(payload) if payload else {}
        except json.JSONDecodeError:
            message = {"raw": payload}

        # Add metadata
        message["_source"] = "pg_notify"
        message["_channel"] = channel
        message["_timestamp"] = datetime.now(timezone.utc).isoformat()

        # Schedule broadcast on the event loop (non-blocking from callback)
        asyncio.create_task(self._manager.broadcast(ws_channel, message))

    async def send_notification(self, channel: str, payload: dict[str, Any]) -> None:
        """Send a NOTIFY event to PostgreSQL (utility for triggering from code).

        Args:
            channel: The PostgreSQL notification channel name.
            payload: The payload to serialize and send.
        """
        if self._connection is None:
            logger.warning("Cannot send notification: no active connection")
            return

        payload_json = json.dumps(payload, default=str)
        await self._connection.execute(
            f"SELECT pg_notify($1, $2)", channel, payload_json
        )


# --- WebSocket Route Handlers ---


async def _handle_ws_connection(
    websocket: WebSocket,
    channel: Channel,
) -> None:
    """Common WebSocket connection handler with authentication and message loop.

    Authenticates the connection via JWT token in query params, registers
    the connection on the specified channel, and maintains the connection
    with heartbeat support until the client disconnects.

    Args:
        websocket: The incoming WebSocket connection.
        channel: The channel this connection subscribes to.
    """
    # Authenticate
    try:
        token_payload = await manager.authenticate(websocket)
    except TokenVerificationError as exc:
        logger.warning(
            "WebSocket authentication failed for channel %s: %s",
            channel.value,
            exc,
        )
        await websocket.close(code=WS_1008_POLICY_VIOLATION)
        return

    user_id = token_payload.sub

    # Connect and register
    try:
        await manager.connect(websocket, channel, user_id)
    except Exception as exc:
        logger.error(
            "Failed to establish WebSocket connection for user %s: %s",
            user_id,
            exc,
        )
        return

    # Message loop - keep connection alive
    try:
        while True:
            # Wait for client messages (ping/pong, subscription updates)
            data = await websocket.receive_text()

            try:
                message = json.loads(data)
            except (json.JSONDecodeError, TypeError):
                await manager.send_personal(
                    websocket,
                    {"type": "error", "message": "Invalid JSON"},
                )
                continue

            # Handle client messages
            msg_type = message.get("type", "")

            if msg_type == "ping":
                await manager.send_personal(
                    websocket,
                    {"type": "pong", "timestamp": datetime.now(timezone.utc).isoformat()},
                )
            elif msg_type == "subscribe":
                # Acknowledge subscription (already subscribed via endpoint)
                await manager.send_personal(
                    websocket,
                    {
                        "type": "subscribed",
                        "channel": channel.value,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )
            else:
                await manager.send_personal(
                    websocket,
                    {"type": "echo", "received": message},
                )

    except Exception as exc:
        # Handle both WebSocketDisconnect and general exceptions gracefully
        exc_name = type(exc).__name__
        if exc_name == "WebSocketDisconnect":
            logger.debug(
                "WebSocket client disconnected: user=%s channel=%s",
                user_id,
                channel.value,
            )
        else:
            logger.error(
                "WebSocket error for user %s on channel %s: %s",
                user_id,
                channel.value,
                exc,
            )
    finally:
        await manager.disconnect(websocket, channel)


@router.websocket("/ws/alerts")
async def websocket_alerts(websocket: WebSocket) -> None:
    """WebSocket endpoint for real-time alert stream.

    Connects authenticated users to the alerts channel to receive:
    - New alert notifications
    - Alert status changes (acknowledged, dismissed)
    - Alert escalation events

    Authentication: Pass JWT token as query parameter: /ws/alerts?token=<jwt>

    Requirements traced: 11.6
    """
    await _handle_ws_connection(websocket, Channel.ALERTS)


@router.websocket("/ws/entities")
async def websocket_entities(websocket: WebSocket) -> None:
    """WebSocket endpoint for entity update stream.

    Connects authenticated users to the entities channel to receive:
    - New entity creation events
    - Entity attribute updates
    - Entity resolution/merge events
    - Threat score changes

    Authentication: Pass JWT token as query parameter: /ws/entities?token=<jwt>

    Requirements traced: 11.6
    """
    await _handle_ws_connection(websocket, Channel.ENTITIES)


@router.websocket("/ws/graph")
async def websocket_graph(websocket: WebSocket) -> None:
    """WebSocket endpoint for graph change stream.

    Connects authenticated users to the graph channel to receive:
    - New node additions to the knowledge graph
    - New relationship edges
    - Relationship reinforcement events
    - Graph staleness updates

    Authentication: Pass JWT token as query parameter: /ws/graph?token=<jwt>

    Requirements traced: 11.6
    """
    await _handle_ws_connection(websocket, Channel.GRAPH)
