"""Unit tests for the PipelineMonitor service.

Tests cover consecutive failure tracking, auto-disable logic, success recording,
and connection validation with descriptive error handling.

Requirements traced: 12.2, 12.4, 12.5
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.ingestion.pipeline_monitor import (
    MAX_CONSECUTIVE_FAILURES,
    VALIDATION_TIMEOUT_SECONDS,
    PipelineMonitor,
    PipelineValidationResult,
    ValidationError,
)


# ============================================================
# Helper utilities
# ============================================================


def _run(coro):
    """Run an async coroutine synchronously for test compatibility."""
    return asyncio.run(coro)


def _make_pipeline(
    pipeline_id: uuid.UUID | None = None,
    pipeline_type: str = "news",
    status: str = "active",
    consecutive_failures: int = 0,
    error_count_24h: int = 0,
    config: dict | None = None,
    last_success_at: datetime | None = None,
):
    """Create a mock IngestionPipeline object for testing."""
    pipeline = MagicMock()
    pipeline.pipeline_id = pipeline_id or uuid.uuid4()
    pipeline.pipeline_type = pipeline_type
    pipeline.status = status
    pipeline.consecutive_failures = consecutive_failures
    pipeline.error_count_24h = error_count_24h
    pipeline.config = config or {"feed_url": "https://example.com/rss"}
    pipeline.last_success_at = last_success_at
    pipeline.created_at = datetime.now(timezone.utc)
    return pipeline


def _make_db_session(pipeline=None):
    """Create a mock async database session that returns the given pipeline."""
    db = AsyncMock()
    result_mock = MagicMock()
    result_mock.scalar_one_or_none.return_value = pipeline
    db.execute.return_value = result_mock
    db.flush = AsyncMock()
    db.commit = AsyncMock()
    return db


# ============================================================
# Constants tests
# ============================================================


class TestConstants:
    """Tests for module-level constants."""

    def test_max_consecutive_failures_is_three(self):
        """MAX_CONSECUTIVE_FAILURES should be 3 per Req 12.2."""
        assert MAX_CONSECUTIVE_FAILURES == 3

    def test_validation_timeout_is_thirty_seconds(self):
        """VALIDATION_TIMEOUT_SECONDS should be 30 per Req 12.4."""
        assert VALIDATION_TIMEOUT_SECONDS == 30


# ============================================================
# PipelineValidationResult tests
# ============================================================


class TestPipelineValidationResult:
    """Tests for the PipelineValidationResult class."""

    def test_success_result(self):
        """Successful result has success=True and no error."""
        result = PipelineValidationResult(success=True, records_retrieved=5)
        assert result.success is True
        assert result.error is None
        assert result.error_detail is None
        assert result.records_retrieved == 5

    def test_failure_result(self):
        """Failure result has success=False with error info."""
        result = PipelineValidationResult(
            success=False,
            error="connection_refused",
            error_detail="Host unreachable",
        )
        assert result.success is False
        assert result.error == "connection_refused"
        assert result.error_detail == "Host unreachable"
        assert result.records_retrieved == 0

    def test_to_dict_success(self):
        """to_dict produces proper dictionary for success case."""
        result = PipelineValidationResult(success=True, records_retrieved=3)
        d = result.to_dict()
        assert d["success"] is True
        assert d["records_retrieved"] == 3
        assert "error" not in d

    def test_to_dict_failure(self):
        """to_dict produces proper dictionary for failure case."""
        result = PipelineValidationResult(
            success=False,
            error="timeout",
            error_detail="Timed out",
        )
        d = result.to_dict()
        assert d["success"] is False
        assert d["error"] == "timeout"
        assert d["error_detail"] == "Timed out"


# ============================================================
# record_failure tests
# ============================================================


class TestRecordFailure:
    """Tests for PipelineMonitor.record_failure."""

    def test_increments_consecutive_failures(self):
        """Each failure should increment the consecutive_failures counter."""
        pipeline = _make_pipeline(consecutive_failures=0)
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        _run(monitor.record_failure(pipeline.pipeline_id, "test error", db))

        assert pipeline.consecutive_failures == 1

    def test_increments_error_count_24h(self):
        """Each failure should increment the error_count_24h counter."""
        pipeline = _make_pipeline(error_count_24h=5)
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        _run(monitor.record_failure(pipeline.pipeline_id, "test error", db))

        assert pipeline.error_count_24h == 6

    def test_does_not_disable_below_threshold(self):
        """Pipeline should NOT be disabled if failures < MAX_CONSECUTIVE_FAILURES."""
        pipeline = _make_pipeline(consecutive_failures=1)
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        _run(monitor.record_failure(pipeline.pipeline_id, "test error", db))

        # After this failure, consecutive_failures=2, still below 3
        assert pipeline.consecutive_failures == 2
        assert pipeline.status == "active"

    def test_disables_after_max_failures(self):
        """Pipeline should be disabled after MAX_CONSECUTIVE_FAILURES."""
        pipeline = _make_pipeline(consecutive_failures=2)
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        _run(monitor.record_failure(pipeline.pipeline_id, "third failure", db))

        # After this failure, consecutive_failures=3, triggers disable
        assert pipeline.consecutive_failures == 3
        assert pipeline.status == "disabled"

    def test_generates_alert_on_disable(self):
        """System alert should be generated when pipeline is auto-disabled."""
        pipeline = _make_pipeline(consecutive_failures=2)
        db = _make_db_session(pipeline)
        alert_gen = MagicMock()
        alert_gen.evaluate_event = AsyncMock(return_value=[])
        monitor = PipelineMonitor(alert_generator=alert_gen)

        _run(monitor.record_failure(pipeline.pipeline_id, "critical error", db))

        assert pipeline.status == "disabled"
        alert_gen.evaluate_event.assert_called_once()

    def test_raises_for_missing_pipeline(self):
        """Should raise ValueError if pipeline is not found."""
        db = _make_db_session(None)
        monitor = PipelineMonitor()

        with pytest.raises(ValueError, match="not found"):
            _run(monitor.record_failure(uuid.uuid4(), "error", db))

    def test_handles_none_consecutive_failures(self):
        """Should handle pipeline with None consecutive_failures (default)."""
        pipeline = _make_pipeline()
        pipeline.consecutive_failures = None
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        _run(monitor.record_failure(pipeline.pipeline_id, "error", db))

        assert pipeline.consecutive_failures == 1

    def test_handles_none_error_count_24h(self):
        """Should handle pipeline with None error_count_24h (default)."""
        pipeline = _make_pipeline()
        pipeline.error_count_24h = None
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        _run(monitor.record_failure(pipeline.pipeline_id, "error", db))

        assert pipeline.error_count_24h == 1


# ============================================================
# record_success tests
# ============================================================


class TestRecordSuccess:
    """Tests for PipelineMonitor.record_success."""

    def test_resets_consecutive_failures(self):
        """Success should reset consecutive_failures to 0."""
        pipeline = _make_pipeline(consecutive_failures=2)
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        _run(monitor.record_success(pipeline.pipeline_id, db))

        assert pipeline.consecutive_failures == 0

    def test_updates_last_success_at(self):
        """Success should update last_success_at timestamp."""
        pipeline = _make_pipeline(last_success_at=None)
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        _run(monitor.record_success(pipeline.pipeline_id, db))

        assert pipeline.last_success_at is not None
        assert isinstance(pipeline.last_success_at, datetime)
        assert pipeline.last_success_at.tzinfo == timezone.utc

    def test_raises_for_missing_pipeline(self):
        """Should raise ValueError if pipeline is not found."""
        db = _make_db_session(None)
        monitor = PipelineMonitor()

        with pytest.raises(ValueError, match="not found"):
            _run(monitor.record_success(uuid.uuid4(), db))


# ============================================================
# validate_and_activate tests
# ============================================================


class TestValidateAndActivate:
    """Tests for PipelineMonitor.validate_and_activate."""

    def test_activates_on_successful_validation(self):
        """Pipeline should be activated when validation succeeds."""
        pipeline = _make_pipeline(
            status="disabled",
            config={
                "feed_url": "https://example.com/rss",
                "_test_mode": True,
                "_test_result": {"records_count": 3},
            },
        )
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        result = _run(monitor.validate_and_activate(pipeline.pipeline_id, db))

        assert result["success"] is True
        assert result["status"] == "active"
        assert result["records_retrieved"] == 3
        assert pipeline.status == "active"
        assert pipeline.consecutive_failures == 0

    def test_returns_connection_refused_error(self):
        """Should return connection_refused error on ConnectionRefusedError."""
        pipeline = _make_pipeline(
            config={
                "feed_url": "https://example.com/rss",
                "_test_mode": True,
                "_test_result": {"raise_connection_refused": True},
            },
        )
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        result = _run(monitor.validate_and_activate(pipeline.pipeline_id, db))

        assert result["success"] is False
        assert result["error"] == "connection_refused"
        assert "error_detail" in result

    def test_returns_auth_failure_error(self):
        """Should return auth_failure error on PermissionError."""
        pipeline = _make_pipeline(
            config={
                "feed_url": "https://example.com/rss",
                "_test_mode": True,
                "_test_result": {"raise_auth_failure": True},
            },
        )
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        result = _run(monitor.validate_and_activate(pipeline.pipeline_id, db))

        assert result["success"] is False
        assert result["error"] == "auth_failure"

    def test_returns_no_records_error(self):
        """Should return no_records error when test collection returns 0 records."""
        pipeline = _make_pipeline(
            config={
                "feed_url": "https://example.com/rss",
                "_test_mode": True,
                "_test_result": {"records_count": 0},
            },
        )
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        result = _run(monitor.validate_and_activate(pipeline.pipeline_id, db))

        assert result["success"] is False
        assert result["error"] == "no_records"
        assert "0 records" in result["error_detail"]

    def test_returns_timeout_error(self):
        """Should return timeout error when validation exceeds timeout."""
        pipeline = _make_pipeline(
            config={
                "feed_url": "https://example.com/rss",
                "_test_mode": True,
                "_test_result": {"raise_timeout": True},
            },
        )
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        # Override the timeout to be very short for test
        with patch(
            "app.services.ingestion.pipeline_monitor.VALIDATION_TIMEOUT_SECONDS",
            0.1,
        ):
            result = _run(
                monitor.validate_and_activate(pipeline.pipeline_id, db)
            )

        assert result["success"] is False
        assert result["error"] == "timeout"

    def test_raises_for_missing_pipeline(self):
        """Should raise ValueError if pipeline is not found."""
        db = _make_db_session(None)
        monitor = PipelineMonitor()

        with pytest.raises(ValueError, match="not found"):
            _run(monitor.validate_and_activate(uuid.uuid4(), db))

    def test_does_not_activate_on_failure(self):
        """Pipeline status should not change on validation failure."""
        pipeline = _make_pipeline(
            status="disabled",
            config={
                "feed_url": "https://example.com/rss",
                "_test_mode": True,
                "_test_result": {"raise_connection_refused": True},
            },
        )
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        result = _run(monitor.validate_and_activate(pipeline.pipeline_id, db))

        assert result["success"] is False
        # Status should remain disabled
        assert pipeline.status == "disabled"

    def test_missing_config_fields_returns_error(self):
        """Should return error when required config fields are missing."""
        pipeline = _make_pipeline(
            pipeline_type="news",
            config={"_test_mode": False},  # Missing feed_url
        )
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        result = _run(monitor.validate_and_activate(pipeline.pipeline_id, db))

        assert result["success"] is False
        assert "error" in result


# ============================================================
# ValidationError enum tests
# ============================================================


class TestValidationError:
    """Tests for the ValidationError enum."""

    def test_connection_refused_value(self):
        """CONNECTION_REFUSED should have correct string value."""
        assert ValidationError.CONNECTION_REFUSED.value == "connection_refused"

    def test_auth_failure_value(self):
        """AUTH_FAILURE should have correct string value."""
        assert ValidationError.AUTH_FAILURE.value == "auth_failure"

    def test_timeout_value(self):
        """TIMEOUT should have correct string value."""
        assert ValidationError.TIMEOUT.value == "timeout"

    def test_no_records_value(self):
        """NO_RECORDS should have correct string value."""
        assert ValidationError.NO_RECORDS.value == "no_records"


# ============================================================
# Integration-style tests
# ============================================================


class TestFailureToDisableWorkflow:
    """Integration-style tests for the full failure-to-disable workflow."""

    def test_three_consecutive_failures_disable_pipeline(self):
        """Simulates 3 consecutive failures leading to auto-disable."""
        pipeline = _make_pipeline(consecutive_failures=0, status="active")
        db = _make_db_session(pipeline)
        alert_gen = MagicMock()
        alert_gen.evaluate_event = AsyncMock(return_value=[])
        monitor = PipelineMonitor(alert_generator=alert_gen)

        # First failure
        _run(monitor.record_failure(pipeline.pipeline_id, "error 1", db))
        assert pipeline.consecutive_failures == 1
        assert pipeline.status == "active"

        # Second failure
        _run(monitor.record_failure(pipeline.pipeline_id, "error 2", db))
        assert pipeline.consecutive_failures == 2
        assert pipeline.status == "active"

        # Third failure - should trigger disable
        _run(monitor.record_failure(pipeline.pipeline_id, "error 3", db))
        assert pipeline.consecutive_failures == 3
        assert pipeline.status == "disabled"
        alert_gen.evaluate_event.assert_called_once()

    def test_success_resets_failure_progression(self):
        """A success between failures should reset the counter."""
        pipeline = _make_pipeline(consecutive_failures=0, status="active")
        db = _make_db_session(pipeline)
        monitor = PipelineMonitor()

        # Two failures
        _run(monitor.record_failure(pipeline.pipeline_id, "error 1", db))
        _run(monitor.record_failure(pipeline.pipeline_id, "error 2", db))
        assert pipeline.consecutive_failures == 2

        # Success resets
        _run(monitor.record_success(pipeline.pipeline_id, db))
        assert pipeline.consecutive_failures == 0

        # Two more failures - still under threshold
        _run(monitor.record_failure(pipeline.pipeline_id, "error 3", db))
        _run(monitor.record_failure(pipeline.pipeline_id, "error 4", db))
        assert pipeline.consecutive_failures == 2
        assert pipeline.status == "active"

    def test_alert_generator_failure_doesnt_crash(self):
        """If alert generation fails, pipeline is still disabled."""
        pipeline = _make_pipeline(consecutive_failures=2, status="active")
        db = _make_db_session(pipeline)
        alert_gen = MagicMock()
        alert_gen.evaluate_event = AsyncMock(
            side_effect=Exception("Alert service down")
        )
        monitor = PipelineMonitor(alert_generator=alert_gen)

        # Should not raise even if alert generation fails
        _run(monitor.record_failure(pipeline.pipeline_id, "error", db))

        assert pipeline.status == "disabled"
        assert pipeline.consecutive_failures == 3
