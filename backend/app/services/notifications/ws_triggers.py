"""WebSocket notification triggers for real-time event distribution.

Creates notification triggers that fire on alert creation, entity updates,
and graph changes. Integrates with:
- ConnectionManager for WebSocket broadcast to connected sessions
- PostgreSQL NOTIFY for cross-process event distribution

Alert status propagation (acknowledged/dismissed) is propagated to all
connected sessions within 5 seconds.

Requirements traced: 11.6, 11.8
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)

# Maximum time (seconds) for propagating alert status to all sessions (Req 11.8)
MAX_PROPAGATION_SECONDS = 5

# PostgreSQL notification channel names (must match PostgresNotifyListener mapping)
PG_CHANNEL_ALERTS = "sentinel_alerts"
PG_CHANNEL_ENTITIES = "sentinel_entities"
PG_CHANNEL_GRAPH = "sentinel_graph"


class WebSocketNotificationTrigger:
    """Triggers WebSocket notifications and PostgreSQL NOTIFY events.

    Provides methods to notify connected dashboard sessions about:
    - New alert creation
    - Alert acknowledgment (propagated to all sessions within 5 seconds)
    - Entity updates
    - Knowledge graph changes (node/edge additions and updates)

    Also integrates with PostgreSQL NOTIFY for cross-process event
    distribution, enabling multiple backend instances to broadcast
    events to their respective WebSocket connections.

    Requirements traced: 11.6, 11.8
    """

    def __init__(self, connection_manager: Any = None) -> None:
        """Initialize the WebSocketNotificationTrigger.

        Args:
            connection_manager: The WebSocket ConnectionManager instance.
                If None, uses the global manager from app.api.websocket.
        """
        self._connection_manager = connection_manager

    @property
    def connection_manager(self) -> Any:
        """Get the connection manager, falling back to the global instance."""
        if self._connection_manager is not None:
            return self._connection_manager
        # Lazy import to avoid circular dependencies at module level
        from app.api.websocket import manager

        return manager

    async def notify_alert_created(self, alert: Any) -> None:
        """Broadcast a new alert to the alerts WebSocket channel.

        Sends a message of type 'alert_created' to all connected sessions
        subscribed to the alerts channel. The notification includes the
        alert's ID, severity, title, summary, trigger type, entity
        references, and creation timestamp.

        Args:
            alert: An Alert model instance (from app.models.alert).
                Must have at minimum: alert_id, severity, title, summary,
                trigger_type, created_at. Optional: entity_references,
                source_event_id.

        Requirements traced: 11.6
        """
        alert_data = self._serialize_alert(alert)
        message = {
            "type": "alert_created",
            "data": alert_data,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        try:
            await self.connection_manager.broadcast("alerts", message)
            logger.info(
                "Broadcast alert_created: alert_id=%s severity=%s",
                alert_data.get("alert_id"),
                alert_data.get("severity"),
            )
        except Exception as exc:
            logger.error(
                "Failed to broadcast alert_created for alert_id=%s: %s",
                getattr(alert, "alert_id", "unknown"),
                exc,
            )

    async def notify_alert_acknowledged(
        self, alert_id: UUID, analyst_id: UUID
    ) -> None:
        """Propagate alert acknowledgment to all connected sessions within 5 seconds.

        Sends a message of type 'alert_acknowledged' to all connected sessions
        on the alerts channel. The acknowledgment must reach all sessions
        within 5 seconds per Requirement 11.8.

        Args:
            alert_id: UUID of the acknowledged alert.
            analyst_id: UUID of the analyst who acknowledged the alert.

        Requirements traced: 11.8
        """
        message = {
            "type": "alert_acknowledged",
            "data": {
                "alert_id": str(alert_id),
                "analyst_id": str(analyst_id),
                "acknowledged_at": datetime.now(timezone.utc).isoformat(),
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        try:
            # Use asyncio.wait_for to enforce 5-second propagation deadline
            await asyncio.wait_for(
                self.connection_manager.broadcast("alerts", message),
                timeout=MAX_PROPAGATION_SECONDS,
            )
            logger.info(
                "Propagated alert_acknowledged: alert_id=%s analyst_id=%s",
                alert_id,
                analyst_id,
            )
        except asyncio.TimeoutError:
            logger.error(
                "Alert acknowledgment propagation timed out (>%ds) for alert_id=%s",
                MAX_PROPAGATION_SECONDS,
                alert_id,
            )
        except Exception as exc:
            logger.error(
                "Failed to propagate alert_acknowledged for alert_id=%s: %s",
                alert_id,
                exc,
            )

    async def notify_entity_updated(
        self, entity_id: UUID, changes: dict[str, Any]
    ) -> None:
        """Broadcast an entity update to the entities WebSocket channel.

        Sends a message of type 'entity_updated' to all connected sessions
        subscribed to the entities channel. Includes the entity ID and
        a dictionary of changes (field names to new values).

        Args:
            entity_id: UUID of the updated canonical entity.
            changes: Dictionary of field names to their new values.
                Example: {"primary_name": "New Name", "threat_score": 75}

        Requirements traced: 11.6
        """
        message = {
            "type": "entity_updated",
            "data": {
                "entity_id": str(entity_id),
                "changes": changes,
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        try:
            await self.connection_manager.broadcast("entities", message)
            logger.info(
                "Broadcast entity_updated: entity_id=%s fields=%s",
                entity_id,
                list(changes.keys()),
            )
        except Exception as exc:
            logger.error(
                "Failed to broadcast entity_updated for entity_id=%s: %s",
                entity_id,
                exc,
            )

    async def notify_graph_updated(
        self, entity_id: UUID, relationship_data: dict[str, Any] | None = None
    ) -> None:
        """Broadcast a knowledge graph change to the graph WebSocket channel.

        Sends a message of type 'graph_updated' to all connected sessions
        subscribed to the graph channel. Supports both node updates
        (entity node created/updated) and edge updates (new relationship
        or relationship reinforcement).

        Args:
            entity_id: UUID of the primary entity involved in the graph change.
            relationship_data: Optional dictionary with relationship details.
                If provided, indicates an edge change. Should include keys:
                - target_entity_id: UUID string of the related entity
                - relationship_type: Type of relationship
                - action: 'created' or 'reinforced'
                If None, indicates a node-level change.

        Requirements traced: 11.6
        """
        data: dict[str, Any] = {
            "entity_id": str(entity_id),
            "change_type": "edge" if relationship_data else "node",
        }

        if relationship_data is not None:
            data["relationship"] = relationship_data

        message = {
            "type": "graph_updated",
            "data": data,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        try:
            await self.connection_manager.broadcast("graph", message)
            logger.info(
                "Broadcast graph_updated: entity_id=%s change_type=%s",
                entity_id,
                data["change_type"],
            )
        except Exception as exc:
            logger.error(
                "Failed to broadcast graph_updated for entity_id=%s: %s",
                entity_id,
                exc,
            )

    async def emit_pg_notify(
        self, channel: str, payload: dict[str, Any], db: AsyncSession
    ) -> None:
        """Send a PostgreSQL NOTIFY event for cross-process event distribution.

        Uses the database session to execute a pg_notify() call, which
        enables other backend processes (connected via PostgresNotifyListener)
        to receive the event and forward it to their WebSocket clients.

        This is essential for multi-process/multi-instance deployments where
        a single ConnectionManager only serves its own process's WebSocket
        connections.

        Args:
            channel: PostgreSQL notification channel name. Must be one of:
                - 'sentinel_alerts': For alert events
                - 'sentinel_entities': For entity events
                - 'sentinel_graph': For graph events
            payload: Dictionary payload to serialize as JSON and send with
                the notification. Should include event type and relevant data.
            db: Async SQLAlchemy session for executing the NOTIFY command.

        Raises:
            ValueError: If channel is not a recognized notification channel.

        Requirements traced: 11.6
        """
        valid_channels = {PG_CHANNEL_ALERTS, PG_CHANNEL_ENTITIES, PG_CHANNEL_GRAPH}
        if channel not in valid_channels:
            raise ValueError(
                f"Invalid notification channel: {channel}. "
                f"Must be one of: {sorted(valid_channels)}"
            )

        payload_json = json.dumps(payload, default=str)

        try:
            await db.execute(
                text("SELECT pg_notify(:channel, :payload)"),
                {"channel": channel, "payload": payload_json},
            )
            logger.debug(
                "Emitted pg_notify on channel=%s payload_size=%d bytes",
                channel,
                len(payload_json),
            )
        except Exception as exc:
            logger.error(
                "Failed to emit pg_notify on channel=%s: %s",
                channel,
                exc,
            )
            raise

    # ------------------------------------------------------------------
    # Integration helpers: convenience methods for wiring into services
    # ------------------------------------------------------------------

    async def on_alert_created(self, alert: Any, db: AsyncSession | None = None) -> None:
        """Combined trigger: broadcast via WebSocket and emit pg_notify.

        Convenience method for integration into AlertGenerator.create_alert().
        Broadcasts the new alert locally and emits a PostgreSQL NOTIFY for
        cross-process distribution.

        Args:
            alert: The Alert model instance.
            db: Optional async session for pg_notify. If None, only
                local WebSocket broadcast is performed.
        """
        await self.notify_alert_created(alert)

        if db is not None:
            await self.emit_pg_notify(
                PG_CHANNEL_ALERTS,
                {
                    "event": "alert_created",
                    "alert_id": str(getattr(alert, "alert_id", "")),
                    "severity": getattr(alert, "severity", ""),
                    "trigger_type": getattr(alert, "trigger_type", ""),
                },
                db,
            )

    async def on_alert_acknowledged(
        self, alert_id: UUID, analyst_id: UUID, db: AsyncSession | None = None
    ) -> None:
        """Combined trigger: propagate acknowledgment and emit pg_notify.

        Convenience method for integration into AlertDeliveryService.
        Propagates acknowledgment to all local sessions and emits a
        PostgreSQL NOTIFY for cross-process distribution.

        Args:
            alert_id: UUID of the acknowledged alert.
            analyst_id: UUID of the acknowledging analyst.
            db: Optional async session for pg_notify.
        """
        await self.notify_alert_acknowledged(alert_id, analyst_id)

        if db is not None:
            await self.emit_pg_notify(
                PG_CHANNEL_ALERTS,
                {
                    "event": "alert_acknowledged",
                    "alert_id": str(alert_id),
                    "analyst_id": str(analyst_id),
                },
                db,
            )

    async def on_entity_updated(
        self,
        entity_id: UUID,
        changes: dict[str, Any],
        db: AsyncSession | None = None,
    ) -> None:
        """Combined trigger: broadcast entity update and emit pg_notify.

        Convenience method for integration into EntityResolver service.
        Broadcasts the entity change locally and emits a PostgreSQL NOTIFY.

        Args:
            entity_id: UUID of the updated entity.
            changes: Dictionary of changes.
            db: Optional async session for pg_notify.
        """
        await self.notify_entity_updated(entity_id, changes)

        if db is not None:
            await self.emit_pg_notify(
                PG_CHANNEL_ENTITIES,
                {
                    "event": "entity_updated",
                    "entity_id": str(entity_id),
                    "changed_fields": list(changes.keys()),
                },
                db,
            )

    async def on_graph_updated(
        self,
        entity_id: UUID,
        relationship_data: dict[str, Any] | None = None,
        db: AsyncSession | None = None,
    ) -> None:
        """Combined trigger: broadcast graph change and emit pg_notify.

        Convenience method for integration into KnowledgeGraphBuilder.
        Broadcasts the graph change locally and emits a PostgreSQL NOTIFY.

        Args:
            entity_id: UUID of the entity involved.
            relationship_data: Optional relationship details.
            db: Optional async session for pg_notify.
        """
        await self.notify_graph_updated(entity_id, relationship_data)

        if db is not None:
            pg_payload: dict[str, Any] = {
                "event": "graph_updated",
                "entity_id": str(entity_id),
                "change_type": "edge" if relationship_data else "node",
            }
            if relationship_data:
                pg_payload["relationship_type"] = relationship_data.get(
                    "relationship_type", ""
                )

            await self.emit_pg_notify(PG_CHANNEL_GRAPH, pg_payload, db)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _serialize_alert(alert: Any) -> dict[str, Any]:
        """Serialize an Alert model instance to a dictionary.

        Args:
            alert: The Alert model instance.

        Returns:
            Dictionary representation suitable for WebSocket delivery.
        """
        return {
            "alert_id": str(getattr(alert, "alert_id", "")),
            "severity": getattr(alert, "severity", ""),
            "title": getattr(alert, "title", ""),
            "summary": getattr(alert, "summary", ""),
            "trigger_type": getattr(alert, "trigger_type", ""),
            "source_event_id": getattr(alert, "source_event_id", None),
            "entity_references": [
                str(ref) for ref in (getattr(alert, "entity_references", None) or [])
            ],
            "created_at": (
                alert.created_at.isoformat()
                if hasattr(alert, "created_at") and alert.created_at
                else None
            ),
        }
