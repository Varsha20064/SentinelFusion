"""Unit tests for structured logging module.

Tests the StructuredJSONFormatter, IngestionLogContext dataclass,
setup_structured_logging(), and log_ingestion_event() function.

Requirements traced: 12.3
"""

from __future__ import annotations

import json
import logging
from io import StringIO
from unittest.mock import patch

import pytest

from app.core.structured_logging import (
    IngestionLogContext,
    StructuredJSONFormatter,
    log_ingestion_event,
    setup_structured_logging,
)


class TestIngestionLogContext:
    """Tests for the IngestionLogContext dataclass."""

    def test_create_success_context(self):
        """IngestionLogContext can be created with all required fields for success."""
        ctx = IngestionLogContext(
            pipeline_id="pipe-001",
            data_source="news_rss",
            record_count=25,
            processing_duration_ms=1200,
            success=True,
        )
        assert ctx.pipeline_id == "pipe-001"
        assert ctx.data_source == "news_rss"
        assert ctx.record_count == 25
        assert ctx.processing_duration_ms == 1200
        assert ctx.success is True
        assert ctx.error_details is None

    def test_create_failure_context(self):
        """IngestionLogContext can be created with error_details for failure."""
        ctx = IngestionLogContext(
            pipeline_id="pipe-002",
            data_source="social_media",
            record_count=0,
            processing_duration_ms=500,
            success=False,
            error_details="Connection timeout after 30s",
        )
        assert ctx.pipeline_id == "pipe-002"
        assert ctx.data_source == "social_media"
        assert ctx.record_count == 0
        assert ctx.processing_duration_ms == 500
        assert ctx.success is False
        assert ctx.error_details == "Connection timeout after 30s"

    def test_error_details_defaults_to_none(self):
        """error_details defaults to None if not provided."""
        ctx = IngestionLogContext(
            pipeline_id="pipe-003",
            data_source="flight_adsb",
            record_count=100,
            processing_duration_ms=2000,
            success=True,
        )
        assert ctx.error_details is None


class TestStructuredJSONFormatter:
    """Tests for the StructuredJSONFormatter."""

    def setup_method(self):
        """Set up a logger with the JSON formatter for testing."""
        self.formatter = StructuredJSONFormatter()
        self.logger = logging.getLogger("test.structured")
        self.logger.handlers.clear()
        self.logger.setLevel(logging.DEBUG)
        self.stream = StringIO()
        handler = logging.StreamHandler(self.stream)
        handler.setFormatter(self.formatter)
        self.logger.addHandler(handler)

    def teardown_method(self):
        """Clean up logger handlers."""
        self.logger.handlers.clear()

    def test_basic_log_entry_has_required_fields(self):
        """A basic log entry contains timestamp, level, component, message."""
        self.logger.info("Test message")
        output = self.stream.getvalue().strip()
        log_entry = json.loads(output)

        assert "timestamp" in log_entry
        assert log_entry["level"] == "INFO"
        assert log_entry["component"] == "test.structured"
        assert log_entry["message"] == "Test message"

    def test_timestamp_is_utc_iso_format(self):
        """timestamp field is in ISO 8601 UTC format."""
        self.logger.info("Timestamp test")
        output = self.stream.getvalue().strip()
        log_entry = json.loads(output)

        timestamp = log_entry["timestamp"]
        # Should contain timezone info (+00:00 or Z)
        assert "+" in timestamp or "Z" in timestamp
        # Should be parseable
        from datetime import datetime

        parsed = datetime.fromisoformat(timestamp)
        assert parsed is not None

    def test_ingestion_extra_fields_included(self):
        """Ingestion-specific extra fields are included in JSON output."""
        self.logger.info(
            "Ingestion event",
            extra={
                "pipeline_id": "pipe-123",
                "data_source": "news_rss",
                "record_count": 50,
                "processing_duration_ms": 1500,
                "success": True,
            },
        )
        output = self.stream.getvalue().strip()
        log_entry = json.loads(output)

        assert log_entry["pipeline_id"] == "pipe-123"
        assert log_entry["data_source"] == "news_rss"
        assert log_entry["record_count"] == 50
        assert log_entry["processing_duration_ms"] == 1500
        assert log_entry["success"] is True

    def test_error_field_included_on_failure(self):
        """error field is included when present in extra."""
        self.logger.error(
            "Ingestion failed",
            extra={
                "pipeline_id": "pipe-456",
                "data_source": "maritime_ais",
                "record_count": 0,
                "processing_duration_ms": 300,
                "success": False,
                "error": "Connection refused",
            },
        )
        output = self.stream.getvalue().strip()
        log_entry = json.loads(output)

        assert log_entry["error"] == "Connection refused"
        assert log_entry["success"] is False

    def test_missing_extra_fields_not_in_output(self):
        """Fields not present in extra are omitted from JSON output."""
        self.logger.info("Plain message")
        output = self.stream.getvalue().strip()
        log_entry = json.loads(output)

        assert "pipeline_id" not in log_entry
        assert "data_source" not in log_entry
        assert "record_count" not in log_entry
        assert "processing_duration_ms" not in log_entry
        assert "success" not in log_entry
        assert "error" not in log_entry

    def test_exception_info_included(self):
        """Exception info is included in the JSON output."""
        try:
            raise ValueError("Test error")
        except ValueError:
            self.logger.error("Error occurred", exc_info=True)

        output = self.stream.getvalue().strip()
        log_entry = json.loads(output)

        assert "exception" in log_entry
        assert "ValueError: Test error" in log_entry["exception"]

    def test_output_is_valid_json(self):
        """All log output is valid JSON."""
        self.logger.info("Message with special chars: \"quotes\" and \\backslash")
        output = self.stream.getvalue().strip()
        # Should not raise
        log_entry = json.loads(output)
        assert isinstance(log_entry, dict)


class TestSetupStructuredLogging:
    """Tests for setup_structured_logging()."""

    def teardown_method(self):
        """Reset root logger after each test."""
        root = logging.getLogger()
        root.handlers.clear()
        root.setLevel(logging.WARNING)

    def test_configures_root_logger_with_json_formatter(self):
        """setup_structured_logging configures root logger with StructuredJSONFormatter."""
        setup_structured_logging()
        root = logging.getLogger()

        assert len(root.handlers) == 1
        handler = root.handlers[0]
        assert isinstance(handler.formatter, StructuredJSONFormatter)

    def test_sets_log_level(self):
        """setup_structured_logging sets the specified log level."""
        setup_structured_logging(level=logging.DEBUG)
        root = logging.getLogger()
        assert root.level == logging.DEBUG

    def test_default_level_is_info(self):
        """Default log level is INFO."""
        setup_structured_logging()
        root = logging.getLogger()
        assert root.level == logging.INFO

    def test_clears_existing_handlers(self):
        """setup_structured_logging removes previously configured handlers."""
        root = logging.getLogger()
        # Count handlers before adding ours
        initial_count = len(root.handlers)
        root.addHandler(logging.StreamHandler())
        root.addHandler(logging.StreamHandler())
        assert len(root.handlers) == initial_count + 2

        setup_structured_logging()
        # After setup, exactly one handler (our JSON formatter handler) should remain
        assert len(root.handlers) == 1
        assert isinstance(root.handlers[0].formatter, StructuredJSONFormatter)


class TestLogIngestionEvent:
    """Tests for log_ingestion_event()."""

    def setup_method(self):
        """Set up a captured logger for testing."""
        self.logger = logging.getLogger("sentinel_fusion.ingestion")
        self.logger.handlers.clear()
        self.logger.setLevel(logging.DEBUG)
        # Prevent propagation to root logger
        self.logger.propagate = False
        self.stream = StringIO()
        handler = logging.StreamHandler(self.stream)
        handler.setFormatter(StructuredJSONFormatter())
        self.logger.addHandler(handler)

    def teardown_method(self):
        """Clean up logger handlers."""
        self.logger.handlers.clear()
        self.logger.propagate = True

    def test_success_event_logs_at_info_level(self):
        """Successful ingestion events are logged at INFO level."""
        ctx = IngestionLogContext(
            pipeline_id="pipe-test",
            data_source="news_rss",
            record_count=10,
            processing_duration_ms=800,
            success=True,
        )
        log_ingestion_event(ctx)

        output = self.stream.getvalue().strip()
        log_entry = json.loads(output)

        assert log_entry["level"] == "INFO"
        assert log_entry["pipeline_id"] == "pipe-test"
        assert log_entry["data_source"] == "news_rss"
        assert log_entry["record_count"] == 10
        assert log_entry["processing_duration_ms"] == 800
        assert log_entry["success"] is True
        assert "error" not in log_entry

    def test_failure_event_logs_at_error_level(self):
        """Failed ingestion events are logged at ERROR level."""
        ctx = IngestionLogContext(
            pipeline_id="pipe-fail",
            data_source="social_media",
            record_count=0,
            processing_duration_ms=200,
            success=False,
            error_details="API rate limit exceeded",
        )
        log_ingestion_event(ctx)

        output = self.stream.getvalue().strip()
        log_entry = json.loads(output)

        assert log_entry["level"] == "ERROR"
        assert log_entry["pipeline_id"] == "pipe-fail"
        assert log_entry["data_source"] == "social_media"
        assert log_entry["record_count"] == 0
        assert log_entry["processing_duration_ms"] == 200
        assert log_entry["success"] is False
        assert log_entry["error"] == "API rate limit exceeded"

    def test_success_message_contains_record_count_and_source(self):
        """Success message includes record count, source, and duration."""
        ctx = IngestionLogContext(
            pipeline_id="pipe-msg",
            data_source="flight_adsb",
            record_count=42,
            processing_duration_ms=3000,
            success=True,
        )
        log_ingestion_event(ctx)

        output = self.stream.getvalue().strip()
        log_entry = json.loads(output)

        assert "42" in log_entry["message"]
        assert "flight_adsb" in log_entry["message"]
        assert "3000" in log_entry["message"]

    def test_failure_message_contains_error_and_pipeline(self):
        """Failure message includes error details and pipeline ID."""
        ctx = IngestionLogContext(
            pipeline_id="pipe-err",
            data_source="maritime_ais",
            record_count=0,
            processing_duration_ms=100,
            success=False,
            error_details="DNS resolution failed",
        )
        log_ingestion_event(ctx)

        output = self.stream.getvalue().strip()
        log_entry = json.loads(output)

        assert "DNS resolution failed" in log_entry["message"]
        assert "pipe-err" in log_entry["message"]

    def test_all_structured_fields_present_in_output(self):
        """All required structured fields are present in JSON output."""
        ctx = IngestionLogContext(
            pipeline_id="abc-def-123",
            data_source="news_rss",
            record_count=99,
            processing_duration_ms=5500,
            success=True,
        )
        log_ingestion_event(ctx)

        output = self.stream.getvalue().strip()
        log_entry = json.loads(output)

        # Required structural fields
        assert "timestamp" in log_entry
        assert "level" in log_entry
        assert "component" in log_entry
        assert "message" in log_entry

        # Required ingestion fields
        assert "pipeline_id" in log_entry
        assert "data_source" in log_entry
        assert "record_count" in log_entry
        assert "processing_duration_ms" in log_entry
        assert "success" in log_entry
