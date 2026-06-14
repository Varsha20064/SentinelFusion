"""Threat threshold notification for the Alert_Generator.

Implements threshold-based notification that creates critical alerts
when entity threat scores exceed the configurable critical threshold.
Includes retry logic and timeout enforcement.

Requirements traced: 8.6, 8.8
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from app.core.config import settings

logger = logging.getLogger(__name__)

# Notification must be sent within 5 seconds of score computation (Req 8.6)
NOTIFICATION_TIMEOUT_SECONDS = 5

# Retry up to 3 attempts at 30-second intervals if Alert_Generator unreachable (Req 8.8)
MAX_NOTIFICATION_RETRIES = 3
RETRY_INTERVAL_SECONDS = 30


class ThresholdNotifier:
    """Notifies the Alert_Generator when threat scores exceed critical threshold.

    When a score computation completes and the score is at or above the
    configurable critical threshold (default 80), this class creates
    a critical alert and notifies the Alert_Generator within 5 seconds.

    If the Alert_Generator is unreachable (e.g., database write fails),
    the notification is retried up to 3 times at 30-second intervals.
    On retry exhaustion, the delivery failure is logged.

    Args:
        critical_threshold: The score threshold that triggers notification.
            Defaults to settings.threat_score_critical_threshold (80).
    """

    def __init__(
        self,
        critical_threshold: int | None = None,
    ) -> None:
        """Initialize the ThresholdNotifier.

        Args:
            critical_threshold: Override for the critical threshold.
                If None, uses settings.threat_score_critical_threshold.
        """
        self.critical_threshold = (
            critical_threshold
            if critical_threshold is not None
            else settings.threat_score_critical_threshold
        )

    async def check_and_notify(
        self,
        entity_id: uuid.UUID,
        score: int,
        db=None,
    ) -> bool:
        """Check if score exceeds threshold and notify Alert_Generator.

        If the score is at or above the critical threshold, sends a
        notification to the Alert_Generator within 5 seconds.

        Args:
            entity_id: UUID of the entity whose score was computed.
            score: The computed threat score (0-100).
            db: Async database session for creating the alert.

        Returns:
            True if score was below threshold (no notification needed)
            or if notification was sent successfully.
            False if notification was required but all attempts failed.

        Requirements traced: 8.6
        """
        if score < self.critical_threshold:
            logger.debug(
                "Score %d for entity %s is below threshold %d; no notification needed",
                score,
                entity_id,
                self.critical_threshold,
            )
            return True

        logger.info(
            "Score %d for entity %s exceeds critical threshold %d; "
            "sending notification to Alert_Generator",
            score,
            entity_id,
            self.critical_threshold,
        )

        try:
            result = await asyncio.wait_for(
                self._send_notification(entity_id, score, db),
                timeout=NOTIFICATION_TIMEOUT_SECONDS,
            )
            return result
        except asyncio.TimeoutError:
            logger.error(
                "Threshold notification timed out for entity %s (score=%d, "
                "timeout=%ds)",
                entity_id,
                score,
                NOTIFICATION_TIMEOUT_SECONDS,
            )
            return False

    async def _send_notification(
        self,
        entity_id: uuid.UUID,
        score: int,
        db=None,
    ) -> bool:
        """Create a critical alert for the Alert_Generator with retry logic.

        Creates an Alert record with severity='critical' and
        trigger_type='threat_score_threshold'. Retries up to 3 times
        at 30-second intervals if the operation fails.

        Args:
            entity_id: UUID of the entity that triggered the threshold.
            score: The computed threat score.
            db: Async database session for creating the alert.

        Returns:
            True if alert was created successfully, False on retry exhaustion.

        Requirements traced: 8.8
        """
        for attempt in range(1, MAX_NOTIFICATION_RETRIES + 1):
            try:
                await self._create_alert(entity_id, score, db)
                logger.info(
                    "Threshold notification sent successfully for entity %s "
                    "(score=%d, attempt=%d/%d)",
                    entity_id,
                    score,
                    attempt,
                    MAX_NOTIFICATION_RETRIES,
                )
                return True
            except Exception as exc:
                logger.warning(
                    "Threshold notification attempt %d/%d failed for entity %s: %s",
                    attempt,
                    MAX_NOTIFICATION_RETRIES,
                    entity_id,
                    exc,
                )
                if attempt < MAX_NOTIFICATION_RETRIES:
                    await asyncio.sleep(RETRY_INTERVAL_SECONDS)

        # All retries exhausted - log delivery failure
        logger.error(
            "DELIVERY FAILURE: Threshold notification for entity %s "
            "(score=%d) failed after %d attempts. Alert_Generator unreachable.",
            entity_id,
            score,
            MAX_NOTIFICATION_RETRIES,
        )
        return False

    async def _create_alert(
        self,
        entity_id: uuid.UUID,
        score: int,
        db=None,
    ) -> None:
        """Create a critical alert record in the database.

        Args:
            entity_id: UUID of the entity.
            score: The threat score that triggered the alert.
            db: Async database session.

        Raises:
            Exception: If the alert creation fails (triggers retry logic).
        """
        from app.models.alert import Alert

        alert = Alert(
            severity="critical",
            title=f"Threat score threshold exceeded: entity {entity_id} scored {score}",
            summary=(
                f"Entity {entity_id} has reached a threat score of {score}, "
                f"which exceeds the critical threshold of {self.critical_threshold}. "
                f"Immediate analyst review recommended."
            ),
            trigger_type="threat_score_threshold",
            source_event_id=f"threat_score_{entity_id}_{datetime.now(timezone.utc).isoformat()}",
            entity_references=[entity_id],
            created_at=datetime.now(timezone.utc),
        )

        if db is not None:
            db.add(alert)
            await db.flush()
        else:
            raise RuntimeError(
                "No database session provided for alert creation"
            )
