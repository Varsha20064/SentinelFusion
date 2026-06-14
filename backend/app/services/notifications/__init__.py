"""Notifications service package for WebSocket and PostgreSQL NOTIFY triggers.

Provides WebSocketNotificationTrigger for broadcasting real-time events
to connected dashboard sessions via WebSocket channels and cross-process
distribution via PostgreSQL NOTIFY.

Requirements traced: 11.6, 11.8
"""

from app.services.notifications.ws_triggers import WebSocketNotificationTrigger

__all__ = ["WebSocketNotificationTrigger"]
