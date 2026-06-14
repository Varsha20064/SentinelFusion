"""Alert grouping and escalation service for SentinelFusion.

Provides:
- AlertGrouper: Groups alerts sharing same source event ID within a
  configurable time window into composite alerts.
- AlertEscalator: Escalates unacknowledged alerts by increasing severity
  after a configurable period.

Requirements traced: 10.4, 10.5
"""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.alert import Alert
from app.services.alerts.alert_generator import AlertSeverity

logger = logging.getLogger(__name__)

# Severity progression order (low → medium → high → critical → critical)
SEVERITY_PROGRESSION: dict[str, str] = {
    AlertSeverity.LOW.value: AlertSeverity.MEDIUM.value,
    AlertSeverity.MEDIUM.value: AlertSeverity.HIGH.value,
    AlertSeverity.HIGH.value: AlertSeverity.CRITICAL.value,
    AlertSeverity.CRITICAL.value: AlertSeverity.CRITICAL.value,
}

# Default configuration values
DEFAULT_GROUPING_WINDOW_SECONDS = 60
DEFAULT_ESCALATION_PERIOD_MINUTES = 30


class AlertGrouper:
    """Groups alerts sharing the same source event ID within a time window.

    When multiple alerts are triggered by entities sharing the same
    source_event_id within a configurable window (default 60 seconds),
    they are grouped into a single composite alert containing all
    contributing triggers.

    Requirements traced: 10.4
    """

    async def group_alerts(
        self,
        alerts: list[Alert],
        window_seconds: int = DEFAULT_GROUPING_WINDOW_SECONDS,
        db: AsyncSession | None = None,
    ) -> list[Alert]:
        """Group alerts by source_event_id within a time window.

        Alerts sharing the same source_event_id and created within
        `window_seconds` of each other are grouped into a composite alert.
        Alerts without a source_event_id are not grouped.

        Args:
            alerts: List of Alert model instances to consider for grouping.
            window_seconds: Time window in seconds for grouping (default 60).
            db: Async database session for persisting composite alerts.

        Returns:
            List of composite Alert instances created. Returns empty list
            if no grouping occurred.

        Requirements traced: 10.4
        """
        if not alerts:
            return []

        # Group alerts by source_event_id
        event_groups: dict[str, list[Alert]] = defaultdict(list)
        for alert in alerts:
            if alert.source_event_id:
                event_groups[alert.source_event_id].append(alert)

        composite_alerts: list[Alert] = []

        for source_event_id, group in event_groups.items():
            if len(group) < 2:
                # Single alert doesn't need grouping
                continue

            # Sort by created_at to check time window
            group.sort(key=lambda a: a.created_at)

            # Find clusters within the time window
            window = timedelta(seconds=window_seconds)
            clusters = self._find_time_clusters(group, window)

            for cluster in clusters:
                if len(cluster) < 2:
                    continue

                composite = await self._create_composite_alert(
                    cluster, source_event_id, db
                )
                if composite is not None:
                    composite_alerts.append(composite)

        if composite_alerts:
            logger.info(
                "Grouped %d alert clusters into %d composite alerts",
                sum(1 for _ in event_groups.values()),
                len(composite_alerts),
            )

        return composite_alerts

    def _find_time_clusters(
        self,
        sorted_alerts: list[Alert],
        window: timedelta,
    ) -> list[list[Alert]]:
        """Find clusters of alerts within the given time window.

        Alerts are clustered if each subsequent alert falls within
        `window` of the first alert in the cluster.

        Args:
            sorted_alerts: Alerts sorted by created_at ascending.
            window: Maximum time window for a cluster.

        Returns:
            List of alert clusters (each cluster is a list of alerts).
        """
        if not sorted_alerts:
            return []

        clusters: list[list[Alert]] = []
        current_cluster: list[Alert] = [sorted_alerts[0]]

        for alert in sorted_alerts[1:]:
            cluster_start = current_cluster[0].created_at
            if alert.created_at - cluster_start <= window:
                current_cluster.append(alert)
            else:
                clusters.append(current_cluster)
                current_cluster = [alert]

        clusters.append(current_cluster)
        return clusters

    async def _create_composite_alert(
        self,
        cluster: list[Alert],
        source_event_id: str,
        db: AsyncSession | None = None,
    ) -> Alert | None:
        """Create a composite alert from a cluster of related alerts.

        The composite alert has the highest severity from the cluster,
        a summary listing all contributing triggers, and references
        all entities from the constituent alerts.

        Args:
            cluster: List of alerts to combine into a composite.
            source_event_id: The shared source event ID.
            db: Async database session for persistence.

        Returns:
            The created composite Alert, or None if creation fails.
        """
        # Determine highest severity in the cluster
        severity_order = [
            AlertSeverity.CRITICAL.value,
            AlertSeverity.HIGH.value,
            AlertSeverity.MEDIUM.value,
            AlertSeverity.LOW.value,
        ]
        highest_severity = AlertSeverity.LOW.value
        for alert in cluster:
            if severity_order.index(alert.severity) < severity_order.index(
                highest_severity
            ):
                highest_severity = alert.severity

        # Collect all entity references
        all_entity_refs: list[uuid.UUID] = []
        trigger_types: set[str] = set()
        for alert in cluster:
            if alert.entity_references:
                all_entity_refs.extend(alert.entity_references)
            trigger_types.add(alert.trigger_type)

        # Deduplicate entity references
        all_entity_refs = list(dict.fromkeys(all_entity_refs))

        # Build title and summary
        title = (
            f"Composite alert: {len(cluster)} related alerts "
            f"for event {source_event_id[:50]}"
        )
        if len(title) > 200:
            title = title[:197] + "..."

        trigger_list = ", ".join(sorted(trigger_types))
        summary = (
            f"Grouped {len(cluster)} alerts triggered within 60-second window "
            f"for source event '{source_event_id}'. "
            f"Trigger types: {trigger_list}. "
            f"Highest severity: {highest_severity}. "
            f"Entities involved: {len(all_entity_refs)}."
        )
        if len(summary) > 2000:
            summary = summary[:1997] + "..."

        composite = Alert(
            severity=highest_severity,
            title=title,
            summary=summary,
            trigger_type=cluster[0].trigger_type,
            source_event_id=source_event_id,
            entity_references=all_entity_refs,
            created_at=datetime.now(timezone.utc),
        )

        if db is not None:
            try:
                db.add(composite)
                await db.flush()

                # Link constituent alerts to the composite
                for alert in cluster:
                    alert.composite_alert_id = composite.alert_id

                await db.flush()

                logger.info(
                    "Created composite alert %s grouping %d alerts "
                    "for source_event_id='%s'",
                    composite.alert_id,
                    len(cluster),
                    source_event_id,
                )
            except Exception as exc:
                logger.error(
                    "Failed to persist composite alert for "
                    "source_event_id='%s': %s",
                    source_event_id,
                    exc,
                )
                return None

        return composite


class AlertEscalator:
    """Escalates unacknowledged alerts by increasing severity.

    Finds alerts that have not been acknowledged within the escalation
    period and increases their severity by one level:
    - Low → Medium
    - Medium → High
    - High → Critical
    - Critical → Critical (re-notify only, no severity change)

    Requirements traced: 10.5
    """

    def __init__(
        self,
        escalation_period_minutes: int = DEFAULT_ESCALATION_PERIOD_MINUTES,
    ) -> None:
        """Initialize the AlertEscalator.

        Args:
            escalation_period_minutes: Time in minutes after which
                unacknowledged alerts are escalated (default 30).
        """
        self.escalation_period_minutes = escalation_period_minutes

    async def check_and_escalate(self, db: AsyncSession) -> int:
        """Check for and escalate overdue unacknowledged alerts.

        Finds all alerts that:
        - Have not been acknowledged (acknowledged_at IS NULL)
        - Were created more than escalation_period minutes ago
        - Have not already been escalated in this cycle

        For each qualifying alert:
        - Increases severity by one level (Low→Medium→High→Critical)
        - Critical severity stays at Critical (re-notify only)
        - Sets escalated=True

        Args:
            db: Async database session.

        Returns:
            Count of alerts that were escalated.

        Requirements traced: 10.5
        """
        now = datetime.now(timezone.utc)
        escalation_threshold = now - timedelta(
            minutes=self.escalation_period_minutes
        )

        # Find unacknowledged alerts older than escalation period
        stmt = select(Alert).where(
            and_(
                Alert.acknowledged_at == None,  # noqa: E711
                Alert.created_at <= escalation_threshold,
                Alert.escalated == False,  # noqa: E712
            )
        )

        result = await db.execute(stmt)
        alerts_to_escalate = result.scalars().all()

        return await self._escalate_alerts(list(alerts_to_escalate), db)

    async def _escalate_alerts(
        self, alerts_to_escalate: list[Alert], db: AsyncSession
    ) -> int:
        """Escalate a list of alerts by increasing severity.

        For each alert:
        - Increases severity by one level (Low→Medium→High→Critical)
        - Critical severity stays at Critical (re-notify only)
        - Sets escalated=True

        Args:
            alerts_to_escalate: List of Alert instances to escalate.
            db: Async database session.

        Returns:
            Count of alerts that were escalated.
        """
        if not alerts_to_escalate:
            logger.debug("No alerts to escalate")
            return 0

        escalated_count = 0

        for alert in alerts_to_escalate:
            previous_severity = alert.severity
            new_severity = SEVERITY_PROGRESSION.get(
                alert.severity, AlertSeverity.CRITICAL.value
            )

            alert.severity = new_severity
            alert.escalated = True

            escalated_count += 1

            if previous_severity != new_severity:
                logger.info(
                    "Escalated alert %s: %s → %s",
                    alert.alert_id,
                    previous_severity,
                    new_severity,
                )
            else:
                logger.info(
                    "Re-notifying critical alert %s (already at max severity)",
                    alert.alert_id,
                )

        try:
            await db.flush()
            logger.info(
                "Escalation check complete: %d alerts escalated",
                escalated_count,
            )
        except Exception as exc:
            logger.error("Failed to persist escalation updates: %s", exc)
            raise

        return escalated_count
