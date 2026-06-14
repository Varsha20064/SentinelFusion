"""Unit tests for the AlertGenerator service.

Tests cover rule evaluation, alert creation, validation, and condition checking.

Requirements traced: 10.1, 10.2
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.alerts.alert_generator import (
    DEFAULT_RULES,
    MAX_SUMMARY_LENGTH,
    MAX_TITLE_LENGTH,
    AlertGenerator,
    AlertRule,
    AlertSeverity,
    AlertTriggerType,
    IntelligenceEvent,
    VALID_SEVERITIES,
    VALID_TRIGGER_TYPES,
)


# ============================================================
# Helper utilities
# ============================================================


def _run(coro):
    """Run an async coroutine synchronously for test compatibility."""
    return asyncio.run(coro)


# ============================================================
# IntelligenceEvent dataclass tests
# ============================================================


class TestIntelligenceEvent:
    """Tests for the IntelligenceEvent dataclass."""

    def test_create_with_defaults(self):
        """Event can be created with just event_type, defaults applied."""
        event = IntelligenceEvent(event_type="threat_score_threshold")
        assert event.event_type == "threat_score_threshold"
        assert event.entity_ids == []
        assert event.data == {}
        assert isinstance(event.timestamp, datetime)
        assert event.timestamp.tzinfo == timezone.utc

    def test_create_with_all_fields(self):
        """Event can be created with all fields specified."""
        entity_id = uuid.uuid4()
        ts = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        event = IntelligenceEvent(
            event_type="dark_vessel",
            entity_ids=[entity_id],
            data={"hours_silent": 12, "last_position": "45.0, -120.0"},
            timestamp=ts,
        )
        assert event.event_type == "dark_vessel"
        assert event.entity_ids == [entity_id]
        assert event.data["hours_silent"] == 12
        assert event.timestamp == ts


# ============================================================
# AlertRule dataclass tests
# ============================================================


class TestAlertRule:
    """Tests for the AlertRule dataclass."""

    def test_create_with_defaults(self):
        """AlertRule can be created with just required fields."""
        rule = AlertRule(rule_id="test_rule", rule_type="signal_loss")
        assert rule.rule_id == "test_rule"
        assert rule.rule_type == "signal_loss"
        assert rule.conditions == {}
        assert rule.severity == AlertSeverity.MEDIUM.value
        assert rule.enabled is True

    def test_create_with_custom_severity(self):
        """AlertRule respects custom severity."""
        rule = AlertRule(
            rule_id="custom",
            rule_type="dark_vessel",
            severity=AlertSeverity.HIGH.value,
        )
        assert rule.severity == "high"

    def test_disabled_rule(self):
        """AlertRule can be disabled."""
        rule = AlertRule(
            rule_id="disabled_rule",
            rule_type="signal_loss",
            enabled=False,
        )
        assert rule.enabled is False


# ============================================================
# AlertGenerator initialization tests
# ============================================================


class TestAlertGeneratorInit:
    """Tests for AlertGenerator initialization."""

    def test_default_rules_loaded(self):
        """AlertGenerator loads DEFAULT_RULES when no rules provided."""
        gen = AlertGenerator()
        assert len(gen.rules) == len(DEFAULT_RULES)
        # Verify all trigger types are covered
        rule_types = {r.rule_type for r in gen.rules}
        for trigger_type in AlertTriggerType:
            assert trigger_type.value in rule_types

    def test_custom_rules(self):
        """AlertGenerator accepts custom rules."""
        custom_rules = [
            AlertRule(rule_id="r1", rule_type="signal_loss", severity="low"),
        ]
        gen = AlertGenerator(rules=custom_rules)
        assert len(gen.rules) == 1
        assert gen.rules[0].rule_id == "r1"

    def test_empty_rules(self):
        """AlertGenerator works with empty rule list."""
        gen = AlertGenerator(rules=[])
        assert gen.rules == []


# ============================================================
# Default rules coverage tests
# ============================================================


class TestDefaultRules:
    """Tests to verify DEFAULT_RULES cover all trigger types."""

    def test_all_trigger_types_have_default_rule(self):
        """Each AlertTriggerType has at least one default rule."""
        default_types = {r.rule_type for r in DEFAULT_RULES}
        for trigger_type in AlertTriggerType:
            assert trigger_type.value in default_types, (
                f"Missing default rule for {trigger_type.value}"
            )

    def test_default_rules_all_enabled(self):
        """All default rules are enabled."""
        for rule in DEFAULT_RULES:
            assert rule.enabled is True

    def test_default_threat_threshold_is_80(self):
        """Default threat score threshold is 80."""
        rule = next(
            r for r in DEFAULT_RULES
            if r.rule_type == AlertTriggerType.THREAT_SCORE_THRESHOLD.value
        )
        assert rule.conditions["threshold"] == 80

    def test_default_dark_vessel_min_hours_is_6(self):
        """Default dark vessel min_hours_silent is 6."""
        rule = next(
            r for r in DEFAULT_RULES
            if r.rule_type == AlertTriggerType.DARK_VESSEL.value
        )
        assert rule.conditions["min_hours_silent"] == 6


# ============================================================
# AlertGenerator.create_alert validation tests
# ============================================================


class TestCreateAlertValidation:
    """Tests for create_alert input validation."""

    def setup_method(self):
        self.generator = AlertGenerator()

    def test_valid_alert_creation(self):
        """Valid inputs produce an alert object."""
        alert = _run(self.generator.create_alert(
            severity="critical",
            title="Test alert",
            summary="Test summary",
            trigger_type="threat_score_threshold",
            entity_references=[uuid.uuid4()],
        ))
        assert alert is not None
        assert alert.severity == "critical"
        assert alert.title == "Test alert"
        assert alert.summary == "Test summary"
        assert alert.trigger_type == "threat_score_threshold"

    def test_severity_case_insensitive(self):
        """Severity validation is case-insensitive."""
        alert = _run(self.generator.create_alert(
            severity="CRITICAL",
            title="Test",
            summary="Summary",
            trigger_type="signal_loss",
        ))
        assert alert.severity == "critical"

    def test_invalid_severity_raises(self):
        """Invalid severity raises ValueError."""
        with pytest.raises(ValueError, match="Invalid severity"):
            _run(self.generator.create_alert(
                severity="extreme",
                title="Test",
                summary="Summary",
                trigger_type="signal_loss",
            ))

    def test_title_exceeds_max_length(self):
        """Title exceeding 200 chars raises ValueError."""
        long_title = "x" * 201
        with pytest.raises(ValueError, match="Title exceeds maximum length"):
            _run(self.generator.create_alert(
                severity="low",
                title=long_title,
                summary="Summary",
                trigger_type="signal_loss",
            ))

    def test_title_at_max_length(self):
        """Title at exactly 200 chars is valid."""
        title = "x" * MAX_TITLE_LENGTH
        alert = _run(self.generator.create_alert(
            severity="low",
            title=title,
            summary="Summary",
            trigger_type="signal_loss",
        ))
        assert len(alert.title) == MAX_TITLE_LENGTH

    def test_summary_exceeds_max_length(self):
        """Summary exceeding 2000 chars raises ValueError."""
        long_summary = "y" * 2001
        with pytest.raises(ValueError, match="Summary exceeds maximum length"):
            _run(self.generator.create_alert(
                severity="low",
                title="Test",
                summary=long_summary,
                trigger_type="signal_loss",
            ))

    def test_summary_at_max_length(self):
        """Summary at exactly 2000 chars is valid."""
        summary = "y" * MAX_SUMMARY_LENGTH
        alert = _run(self.generator.create_alert(
            severity="low",
            title="Test",
            summary=summary,
            trigger_type="signal_loss",
        ))
        assert len(alert.summary) == MAX_SUMMARY_LENGTH

    def test_invalid_trigger_type_raises(self):
        """Invalid trigger_type raises ValueError."""
        with pytest.raises(ValueError, match="Invalid trigger_type"):
            _run(self.generator.create_alert(
                severity="low",
                title="Test",
                summary="Summary",
                trigger_type="invalid_type",
            ))

    def test_all_valid_severities_accepted(self):
        """All valid severity values are accepted."""
        for sev in VALID_SEVERITIES:
            alert = _run(self.generator.create_alert(
                severity=sev,
                title="Test",
                summary="Summary",
                trigger_type="signal_loss",
            ))
            assert alert.severity == sev

    def test_all_valid_trigger_types_accepted(self):
        """All valid trigger types are accepted."""
        for tt in VALID_TRIGGER_TYPES:
            alert = _run(self.generator.create_alert(
                severity="low",
                title="Test",
                summary="Summary",
                trigger_type=tt,
            ))
            assert alert.trigger_type == tt

    def test_entity_references_stored(self):
        """Entity references are stored on the alert."""
        ids = [uuid.uuid4(), uuid.uuid4()]
        alert = _run(self.generator.create_alert(
            severity="high",
            title="Test",
            summary="Summary",
            trigger_type="new_relationship",
            entity_references=ids,
        ))
        assert alert.entity_references == ids

    def test_empty_entity_references(self):
        """Alert can be created with no entity references."""
        alert = _run(self.generator.create_alert(
            severity="medium",
            title="Test",
            summary="Summary",
            trigger_type="signal_loss",
            entity_references=None,
        ))
        assert alert.entity_references == []

    def test_utc_timestamp_set(self):
        """Created alert has UTC timestamp."""
        alert = _run(self.generator.create_alert(
            severity="low",
            title="Test",
            summary="Summary",
            trigger_type="signal_loss",
        ))
        assert alert.created_at.tzinfo == timezone.utc

    def test_with_db_session(self):
        """Alert is persisted via db.add and db.flush when session provided."""
        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()
        alert = _run(self.generator.create_alert(
            severity="high",
            title="Test",
            summary="Summary",
            trigger_type="dark_vessel",
            db=mock_db,
        ))
        mock_db.add.assert_called_once_with(alert)
        mock_db.flush.assert_awaited_once()


# ============================================================
# AlertGenerator.evaluate_event tests
# ============================================================


class TestEvaluateEvent:
    """Tests for evaluate_event rule matching logic."""

    def setup_method(self):
        self.generator = AlertGenerator()

    def test_threat_score_above_threshold(self):
        """Event with score >= threshold generates alert."""
        entity_id = uuid.uuid4()
        event = IntelligenceEvent(
            event_type=AlertTriggerType.THREAT_SCORE_THRESHOLD.value,
            entity_ids=[entity_id],
            data={"score": 85},
        )
        alerts = _run(self.generator.evaluate_event(event))
        assert len(alerts) == 1
        assert alerts[0].severity == "critical"
        assert alerts[0].trigger_type == "threat_score_threshold"

    def test_threat_score_below_threshold(self):
        """Event with score < threshold generates no alert."""
        event = IntelligenceEvent(
            event_type=AlertTriggerType.THREAT_SCORE_THRESHOLD.value,
            entity_ids=[uuid.uuid4()],
            data={"score": 50},
        )
        alerts = _run(self.generator.evaluate_event(event))
        assert len(alerts) == 0

    def test_threat_score_at_threshold(self):
        """Event with score == threshold generates alert."""
        event = IntelligenceEvent(
            event_type=AlertTriggerType.THREAT_SCORE_THRESHOLD.value,
            entity_ids=[uuid.uuid4()],
            data={"score": 80},
        )
        alerts = _run(self.generator.evaluate_event(event))
        assert len(alerts) == 1

    def test_new_relationship_event(self):
        """New relationship event with no conditions generates alert."""
        event = IntelligenceEvent(
            event_type=AlertTriggerType.NEW_RELATIONSHIP.value,
            entity_ids=[uuid.uuid4(), uuid.uuid4()],
            data={"relationship_type": "travels_with"},
        )
        alerts = _run(self.generator.evaluate_event(event))
        assert len(alerts) == 1
        assert alerts[0].severity == "medium"
        assert alerts[0].trigger_type == "new_relationship"

    def test_geo_boundary_crossing_event(self):
        """Geo boundary crossing event generates high severity alert."""
        event = IntelligenceEvent(
            event_type=AlertTriggerType.GEO_BOUNDARY_CROSSING.value,
            entity_ids=[uuid.uuid4()],
            data={"boundary_id": "zone_alpha", "direction": "entry"},
        )
        alerts = _run(self.generator.evaluate_event(event))
        assert len(alerts) == 1
        assert alerts[0].severity == "high"

    def test_signal_loss_event(self):
        """Signal loss event generates medium severity alert."""
        event = IntelligenceEvent(
            event_type=AlertTriggerType.SIGNAL_LOSS.value,
            entity_ids=[uuid.uuid4()],
            data={},
        )
        alerts = _run(self.generator.evaluate_event(event))
        assert len(alerts) == 1
        assert alerts[0].severity == "medium"

    def test_dark_vessel_above_min_hours(self):
        """Dark vessel event with sufficient hours generates alert."""
        event = IntelligenceEvent(
            event_type=AlertTriggerType.DARK_VESSEL.value,
            entity_ids=[uuid.uuid4()],
            data={"hours_silent": 8, "last_position": "35.0, -75.0"},
        )
        alerts = _run(self.generator.evaluate_event(event))
        assert len(alerts) == 1
        assert alerts[0].severity == "high"

    def test_dark_vessel_below_min_hours(self):
        """Dark vessel event with insufficient hours generates no alert."""
        event = IntelligenceEvent(
            event_type=AlertTriggerType.DARK_VESSEL.value,
            entity_ids=[uuid.uuid4()],
            data={"hours_silent": 3},
        )
        alerts = _run(self.generator.evaluate_event(event))
        assert len(alerts) == 0

    def test_dark_vessel_at_min_hours(self):
        """Dark vessel event at exactly min_hours generates alert."""
        event = IntelligenceEvent(
            event_type=AlertTriggerType.DARK_VESSEL.value,
            entity_ids=[uuid.uuid4()],
            data={"hours_silent": 6},
        )
        alerts = _run(self.generator.evaluate_event(event))
        assert len(alerts) == 1

    def test_llm_critical_finding(self):
        """LLM critical finding generates critical alert."""
        event = IntelligenceEvent(
            event_type=AlertTriggerType.LLM_CRITICAL_FINDING.value,
            entity_ids=[uuid.uuid4()],
            data={"finding": "Suspicious pattern detected in entity cluster"},
        )
        alerts = _run(self.generator.evaluate_event(event))
        assert len(alerts) == 1
        assert alerts[0].severity == "critical"

    def test_unknown_event_type_no_alerts(self):
        """Event with unknown type generates no alerts."""
        event = IntelligenceEvent(
            event_type="unknown_event_type",
            entity_ids=[uuid.uuid4()],
            data={},
        )
        alerts = _run(self.generator.evaluate_event(event))
        assert len(alerts) == 0

    def test_disabled_rule_not_evaluated(self):
        """Disabled rules are skipped during evaluation."""
        rules = [
            AlertRule(
                rule_id="disabled",
                rule_type="signal_loss",
                severity="critical",
                enabled=False,
            ),
        ]
        gen = AlertGenerator(rules=rules)
        event = IntelligenceEvent(
            event_type="signal_loss",
            entity_ids=[uuid.uuid4()],
            data={},
        )
        alerts = _run(gen.evaluate_event(event))
        assert len(alerts) == 0

    def test_multiple_rules_for_same_type(self):
        """Multiple matching rules can generate multiple alerts."""
        rules = [
            AlertRule(
                rule_id="r1",
                rule_type="signal_loss",
                severity="medium",
                enabled=True,
            ),
            AlertRule(
                rule_id="r2",
                rule_type="signal_loss",
                severity="high",
                enabled=True,
            ),
        ]
        gen = AlertGenerator(rules=rules)
        event = IntelligenceEvent(
            event_type="signal_loss",
            entity_ids=[uuid.uuid4()],
            data={},
        )
        alerts = _run(gen.evaluate_event(event))
        assert len(alerts) == 2
        severities = {a.severity for a in alerts}
        assert "medium" in severities
        assert "high" in severities

    def test_evaluate_with_db_session(self):
        """Alerts are persisted to db when session is provided."""
        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()
        event = IntelligenceEvent(
            event_type=AlertTriggerType.SIGNAL_LOSS.value,
            entity_ids=[uuid.uuid4()],
            data={},
        )
        alerts = _run(self.generator.evaluate_event(event, db=mock_db))
        assert len(alerts) == 1
        mock_db.add.assert_called_once()
        mock_db.flush.assert_awaited_once()


# ============================================================
# Title and summary generation tests
# ============================================================


class TestTitleAndSummaryGeneration:
    """Tests for title and summary generation logic."""

    def setup_method(self):
        self.generator = AlertGenerator()

    def test_generated_title_within_limit(self):
        """Generated titles never exceed 200 characters."""
        for trigger_type in AlertTriggerType:
            event = IntelligenceEvent(
                event_type=trigger_type.value,
                entity_ids=[uuid.uuid4()],
                data={
                    "score": 90,
                    "hours_silent": 12,
                    "boundary_id": "zone_" + "x" * 100,
                    "finding": "f" * 500,
                },
            )
            rule = AlertRule(
                rule_id="test",
                rule_type=trigger_type.value,
                conditions={},
                severity="low",
                enabled=True,
            )
            title = self.generator._generate_title(rule, event)
            assert len(title) <= MAX_TITLE_LENGTH, (
                f"Title for {trigger_type.value} exceeds {MAX_TITLE_LENGTH}: "
                f"{len(title)}"
            )

    def test_generated_summary_within_limit(self):
        """Generated summaries never exceed 2000 characters."""
        for trigger_type in AlertTriggerType:
            # Create event with large data to stress summary generation
            event = IntelligenceEvent(
                event_type=trigger_type.value,
                entity_ids=[uuid.uuid4() for _ in range(10)],
                data={
                    "score": 95,
                    "hours_silent": 24,
                    "boundary_id": "zone_" + "x" * 200,
                    "direction": "entry",
                    "finding": "f" * 1500,
                    "last_position": "p" * 200,
                    "relationship_type": "associated_with",
                },
            )
            rule = AlertRule(
                rule_id="test",
                rule_type=trigger_type.value,
                conditions={},
                severity="low",
                enabled=True,
            )
            summary = self.generator._generate_summary(rule, event)
            assert len(summary) <= MAX_SUMMARY_LENGTH, (
                f"Summary for {trigger_type.value} exceeds {MAX_SUMMARY_LENGTH}: "
                f"{len(summary)}"
            )

    def test_title_contains_entity_info_single(self):
        """Title references single entity."""
        entity_id = uuid.uuid4()
        event = IntelligenceEvent(
            event_type="signal_loss",
            entity_ids=[entity_id],
            data={},
        )
        rule = AlertRule(rule_id="r", rule_type="signal_loss", severity="low")
        title = self.generator._generate_title(rule, event)
        assert str(entity_id) in title

    def test_title_for_multiple_entities(self):
        """Title mentions entity count for multiple entities."""
        event = IntelligenceEvent(
            event_type="new_relationship",
            entity_ids=[uuid.uuid4(), uuid.uuid4(), uuid.uuid4()],
            data={},
        )
        rule = AlertRule(rule_id="r", rule_type="new_relationship", severity="low")
        title = self.generator._generate_title(rule, event)
        assert "3 entities" in title


# ============================================================
# Enum and constant tests
# ============================================================


class TestEnumsAndConstants:
    """Tests for enums and module-level constants."""

    def test_alert_severity_values(self):
        """AlertSeverity has exactly 4 values."""
        assert len(AlertSeverity) == 4
        assert AlertSeverity.CRITICAL.value == "critical"
        assert AlertSeverity.HIGH.value == "high"
        assert AlertSeverity.MEDIUM.value == "medium"
        assert AlertSeverity.LOW.value == "low"

    def test_alert_trigger_type_values(self):
        """AlertTriggerType has exactly 6 values."""
        assert len(AlertTriggerType) == 6
        expected = {
            "threat_score_threshold",
            "new_relationship",
            "geo_boundary_crossing",
            "signal_loss",
            "dark_vessel",
            "llm_critical_finding",
        }
        actual = {t.value for t in AlertTriggerType}
        assert actual == expected

    def test_max_title_length_is_200(self):
        """Max title length constant is 200."""
        assert MAX_TITLE_LENGTH == 200

    def test_max_summary_length_is_2000(self):
        """Max summary length constant is 2000."""
        assert MAX_SUMMARY_LENGTH == 2000
