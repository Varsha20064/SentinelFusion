"""Unit tests for the AlertGrouper and AlertEscalator services.

Tests cover:
- Alert grouping by source_event_id within 60-second window
- Severity escalation progression (Low→Medium→High→Critical)
- Critical alerts re-notify without severity change
- Celery Beat task configuration

Requirements traced: 10.4, 10.5
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.models.alert import Alert
from app.services.alerts.alert_escalation import (
    DEFAULT_ESCALATION_PERIOD_MINUTES,
    DEFAULT_GROUPING_WINDOW_SECONDS,
    SEVERITY_PROGRESSION,
    AlertEscalator,
    AlertGrouper,
)
from app.services.alerts.alert_generator import AlertSeverity


# ============================================================
# Helper utilities
# ============================================================


def _run(coro):
    """Run an async coroutine synchronously for test compatibility."""
    return asyncio.run(coro)


def _make_alert(
    severity: str = "medium",
    source_event_id: str | None = "event_001",
    trigger_type: str = "signal_loss",
    created_at: datetime | None = None,
    acknowledged_at: datetime | None = None,
    escalated: bool = False,
    entity_references: list | None = None,
) -> Alert:
    """Create a test Alert instance with specified attributes."""
    alert = Alert(
        alert_id=uuid.uuid4(),
        severity=severity,
        title="Test alert",
        summary="Test summary",
        trigger_type=trigger_type,
        source_event_id=source_event_id,
        entity_references=entity_references or [],
        created_at=created_at or datetime.now(timezone.utc),
        acknowledged_at=acknowledged_at,
        escalated=escalated,
    )
    return alert


# ============================================================
# SEVERITY_PROGRESSION constant tests
# ============================================================


class TestSeverityProgression:
    """Tests for the SEVERITY_PROGRESSION mapping."""

    def test_low_escalates_to_medium(self):
        """Low severity escalates to Medium."""
        assert SEVERITY_PROGRESSION["low"] == "medium"

    def test_medium_escalates_to_high(self):
        """Medium severity escalates to High."""
        assert SEVERITY_PROGRESSION["medium"] == "high"

    def test_high_escalates_to_critical(self):
        """High severity escalates to Critical."""
        assert SEVERITY_PROGRESSION["high"] == "critical"

    def test_critical_stays_critical(self):
        """Critical severity stays at Critical (no further escalation)."""
        assert SEVERITY_PROGRESSION["critical"] == "critical"

    def test_all_severities_have_progression(self):
        """All AlertSeverity values are in the progression map."""
        for severity in AlertSeverity:
            assert severity.value in SEVERITY_PROGRESSION


# ============================================================
# AlertGrouper tests
# ============================================================


class TestAlertGrouper:
    """Tests for AlertGrouper alert grouping logic."""

    def setup_method(self):
        self.grouper = AlertGrouper()

    def test_empty_alert_list_returns_empty(self):
        """Empty input returns empty output."""
        result = _run(self.grouper.group_alerts([]))
        assert result == []

    def test_single_alert_not_grouped(self):
        """A single alert is never grouped into a composite."""
        alert = _make_alert(source_event_id="event_001")
        result = _run(self.grouper.group_alerts([alert]))
        assert result == []

    def test_alerts_without_source_event_id_not_grouped(self):
        """Alerts without source_event_id are not eligible for grouping."""
        now = datetime.now(timezone.utc)
        alerts = [
            _make_alert(source_event_id=None, created_at=now),
            _make_alert(source_event_id=None, created_at=now + timedelta(seconds=5)),
        ]
        result = _run(self.grouper.group_alerts(alerts))
        assert result == []

    def test_alerts_same_event_id_within_window_grouped(self):
        """Alerts with same source_event_id within 60s window are grouped."""
        now = datetime.now(timezone.utc)
        alerts = [
            _make_alert(
                source_event_id="event_X",
                created_at=now,
                severity="low",
            ),
            _make_alert(
                source_event_id="event_X",
                created_at=now + timedelta(seconds=30),
                severity="medium",
            ),
            _make_alert(
                source_event_id="event_X",
                created_at=now + timedelta(seconds=55),
                severity="high",
            ),
        ]
        result = _run(self.grouper.group_alerts(alerts))
        assert len(result) == 1
        composite = result[0]
        # Composite should have highest severity
        assert composite.severity == "high"

    def test_alerts_same_event_id_outside_window_not_grouped(self):
        """Alerts with same source_event_id outside 60s window form separate clusters."""
        now = datetime.now(timezone.utc)
        alerts = [
            _make_alert(source_event_id="event_Y", created_at=now),
            _make_alert(
                source_event_id="event_Y",
                created_at=now + timedelta(seconds=120),
            ),
        ]
        result = _run(self.grouper.group_alerts(alerts))
        # Each cluster has only 1 alert, so no composite is created
        assert result == []

    def test_different_event_ids_not_grouped_together(self):
        """Alerts with different source_event_ids are grouped independently."""
        now = datetime.now(timezone.utc)
        alerts = [
            _make_alert(source_event_id="event_A", created_at=now),
            _make_alert(source_event_id="event_A", created_at=now + timedelta(seconds=10)),
            _make_alert(source_event_id="event_B", created_at=now),
            _make_alert(source_event_id="event_B", created_at=now + timedelta(seconds=20)),
        ]
        result = _run(self.grouper.group_alerts(alerts))
        assert len(result) == 2

    def test_composite_alert_has_correct_title(self):
        """Composite alert title mentions the count and event ID."""
        now = datetime.now(timezone.utc)
        alerts = [
            _make_alert(source_event_id="evt_123", created_at=now),
            _make_alert(source_event_id="evt_123", created_at=now + timedelta(seconds=5)),
        ]
        result = _run(self.grouper.group_alerts(alerts))
        assert len(result) == 1
        assert "2 related alerts" in result[0].title
        assert "evt_123" in result[0].title

    def test_composite_alert_collects_entity_references(self):
        """Composite alert collects all entity references from cluster."""
        now = datetime.now(timezone.utc)
        entity1 = uuid.uuid4()
        entity2 = uuid.uuid4()
        alerts = [
            _make_alert(
                source_event_id="evt_456",
                created_at=now,
                entity_references=[entity1],
            ),
            _make_alert(
                source_event_id="evt_456",
                created_at=now + timedelta(seconds=10),
                entity_references=[entity2],
            ),
        ]
        result = _run(self.grouper.group_alerts(alerts))
        assert len(result) == 1
        assert entity1 in result[0].entity_references
        assert entity2 in result[0].entity_references

    def test_custom_window_seconds(self):
        """Custom window_seconds parameter is respected."""
        now = datetime.now(timezone.utc)
        alerts = [
            _make_alert(source_event_id="evt_custom", created_at=now),
            _make_alert(
                source_event_id="evt_custom",
                created_at=now + timedelta(seconds=90),
            ),
        ]
        # Default 60s window: shouldn't group
        result = _run(self.grouper.group_alerts(alerts, window_seconds=60))
        assert result == []

        # Extended 120s window: should group
        result = _run(self.grouper.group_alerts(alerts, window_seconds=120))
        assert len(result) == 1

    def test_grouping_with_db_session(self):
        """Composite alerts are persisted when db session is provided."""
        now = datetime.now(timezone.utc)
        alerts = [
            _make_alert(source_event_id="evt_db", created_at=now),
            _make_alert(source_event_id="evt_db", created_at=now + timedelta(seconds=5)),
        ]

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()

        result = _run(self.grouper.group_alerts(alerts, db=mock_db))
        assert len(result) == 1
        # add() called for the composite alert
        assert mock_db.add.called
        # flush() called to persist composite and link alerts
        assert mock_db.flush.await_count >= 1

    def test_composite_gets_highest_severity(self):
        """Composite alert inherits the highest severity from cluster."""
        now = datetime.now(timezone.utc)
        alerts = [
            _make_alert(source_event_id="evt_sev", created_at=now, severity="low"),
            _make_alert(
                source_event_id="evt_sev",
                created_at=now + timedelta(seconds=5),
                severity="critical",
            ),
            _make_alert(
                source_event_id="evt_sev",
                created_at=now + timedelta(seconds=10),
                severity="medium",
            ),
        ]
        result = _run(self.grouper.group_alerts(alerts))
        assert len(result) == 1
        assert result[0].severity == "critical"

    def test_default_window_seconds_constant(self):
        """Default grouping window is 60 seconds."""
        assert DEFAULT_GROUPING_WINDOW_SECONDS == 60


# ============================================================
# AlertEscalator tests
# ============================================================


class TestAlertEscalator:
    """Tests for AlertEscalator escalation logic."""

    def test_default_escalation_period(self):
        """Default escalation period is 30 minutes."""
        escalator = AlertEscalator()
        assert escalator.escalation_period_minutes == DEFAULT_ESCALATION_PERIOD_MINUTES
        assert DEFAULT_ESCALATION_PERIOD_MINUTES == 30

    def test_custom_escalation_period(self):
        """Custom escalation period is accepted."""
        escalator = AlertEscalator(escalation_period_minutes=45)
        assert escalator.escalation_period_minutes == 45

    def test_escalate_low_to_medium(self):
        """Low severity alert escalates to Medium."""
        now = datetime.now(timezone.utc)
        old_time = now - timedelta(minutes=35)

        alert = _make_alert(
            severity="low",
            created_at=old_time,
            acknowledged_at=None,
            escalated=False,
        )

        mock_db = AsyncMock()
        mock_db.flush = AsyncMock()

        escalator = AlertEscalator(escalation_period_minutes=30)
        count = _run(escalator._escalate_alerts([alert], mock_db))

        assert count == 1
        assert alert.severity == "medium"
        assert alert.escalated is True

    def test_escalate_medium_to_high(self):
        """Medium severity alert escalates to High."""
        now = datetime.now(timezone.utc)
        old_time = now - timedelta(minutes=35)

        alert = _make_alert(
            severity="medium",
            created_at=old_time,
            acknowledged_at=None,
            escalated=False,
        )

        mock_db = AsyncMock()
        mock_db.flush = AsyncMock()

        escalator = AlertEscalator()
        count = _run(escalator._escalate_alerts([alert], mock_db))

        assert count == 1
        assert alert.severity == "high"
        assert alert.escalated is True

    def test_escalate_high_to_critical(self):
        """High severity alert escalates to Critical."""
        now = datetime.now(timezone.utc)
        old_time = now - timedelta(minutes=35)

        alert = _make_alert(
            severity="high",
            created_at=old_time,
            acknowledged_at=None,
            escalated=False,
        )

        mock_db = AsyncMock()
        mock_db.flush = AsyncMock()

        escalator = AlertEscalator()
        count = _run(escalator._escalate_alerts([alert], mock_db))

        assert count == 1
        assert alert.severity == "critical"
        assert alert.escalated is True

    def test_critical_stays_critical(self):
        """Critical severity stays at Critical (re-notify only)."""
        now = datetime.now(timezone.utc)
        old_time = now - timedelta(minutes=35)

        alert = _make_alert(
            severity="critical",
            created_at=old_time,
            acknowledged_at=None,
            escalated=False,
        )

        mock_db = AsyncMock()
        mock_db.flush = AsyncMock()

        escalator = AlertEscalator()
        count = _run(escalator._escalate_alerts([alert], mock_db))

        assert count == 1
        assert alert.severity == "critical"
        assert alert.escalated is True

    def test_empty_list_returns_zero(self):
        """When no alerts qualify, returns 0."""
        mock_db = AsyncMock()

        escalator = AlertEscalator()
        count = _run(escalator._escalate_alerts([], mock_db))

        assert count == 0

    def test_multiple_alerts_escalated(self):
        """Multiple qualifying alerts are all escalated."""
        now = datetime.now(timezone.utc)
        old_time = now - timedelta(minutes=40)

        alerts = [
            _make_alert(severity="low", created_at=old_time, escalated=False),
            _make_alert(severity="medium", created_at=old_time, escalated=False),
            _make_alert(severity="high", created_at=old_time, escalated=False),
        ]

        mock_db = AsyncMock()
        mock_db.flush = AsyncMock()

        escalator = AlertEscalator()
        count = _run(escalator._escalate_alerts(alerts, mock_db))

        assert count == 3
        assert alerts[0].severity == "medium"
        assert alerts[1].severity == "high"
        assert alerts[2].severity == "critical"
        assert all(a.escalated is True for a in alerts)

    def test_escalation_calls_db_flush(self):
        """Escalation flushes changes to the database."""
        alert = _make_alert(severity="low", escalated=False)

        mock_db = AsyncMock()
        mock_db.flush = AsyncMock()

        escalator = AlertEscalator()
        _run(escalator._escalate_alerts([alert], mock_db))

        mock_db.flush.assert_awaited_once()

    def test_check_and_escalate_method_exists(self):
        """check_and_escalate is an async method on AlertEscalator."""
        import inspect

        escalator = AlertEscalator()
        assert hasattr(escalator, 'check_and_escalate')
        assert inspect.iscoroutinefunction(escalator.check_and_escalate)

    def test_escalate_alerts_method_exists(self):
        """_escalate_alerts is an async method on AlertEscalator."""
        import inspect

        escalator = AlertEscalator()
        assert hasattr(escalator, '_escalate_alerts')
        assert inspect.iscoroutinefunction(escalator._escalate_alerts)


# ============================================================
# Alert Worker / Celery Beat configuration tests
# ============================================================


class TestAlertWorkerConfig:
    """Tests for alert worker Celery Beat configuration."""

    def test_task_queue_is_alerts(self):
        """Alert worker uses the 'alerts' queue."""
        from app.workers.alert_worker import TASK_QUEUE

        assert TASK_QUEUE == "alerts"

    def test_escalation_check_interval(self):
        """Escalation check runs every 5 minutes (300 seconds)."""
        from app.workers.alert_worker import ESCALATION_CHECK_INTERVAL_SECONDS

        assert ESCALATION_CHECK_INTERVAL_SECONDS == 300

    def test_task_name_defined(self):
        """Task name is properly defined."""
        from app.workers.alert_worker import TASK_NAME_CHECK_ESCALATION

        assert TASK_NAME_CHECK_ESCALATION == "app.workers.alert_worker.check_escalation_task"

    def test_task_implementation_callable(self):
        """Task implementation function is callable without Celery runtime."""
        from app.workers.alert_worker import _check_escalation_task_impl

        assert callable(_check_escalation_task_impl)
