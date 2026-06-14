"""Tests for the batch processor.

Validates:
    - Per-record error logging with raw input reference (Req 13.5)
    - Batch halt after 1,000 consecutive failures (Req 13.6)
    - Successful parsing continues normally
    - Consecutive failure counter resets on success
    - on_batch_halt callback is invoked
"""

import importlib.util
import json
import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def _load_module_from_path(module_name: str, file_path: Path):
    """Load a module directly from file path, bypassing package __init__."""
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# Construct paths
_parsers_dir = Path(__file__).resolve().parents[1] / "services" / "parsers"

# Load modules in dependency order, bypassing app.services.__init__.py
_encoding_mod = _load_module_from_path(
    "app.services.parsers.encoding", _parsers_dir / "encoding.py"
)
_json_parser_mod = _load_module_from_path(
    "app.services.parsers.json_parser", _parsers_dir / "json_parser.py"
)
_xml_parser_mod = _load_module_from_path(
    "app.services.parsers.xml_parser", _parsers_dir / "xml_parser.py"
)
_csv_parser_mod = _load_module_from_path(
    "app.services.parsers.csv_parser", _parsers_dir / "csv_parser.py"
)
_batch_proc_mod = _load_module_from_path(
    "app.services.parsers.batch_processor", _parsers_dir / "batch_processor.py"
)

BatchProcessor = _batch_proc_mod.BatchProcessor
BatchResult = _batch_proc_mod.BatchResult
RawRecord = _batch_proc_mod.RawRecord
RecordError = _batch_proc_mod.RecordError


class TestBatchProcessorBasicSuccess:
    """Tests for successful batch processing."""

    def test_process_batch_all_valid_json(self):
        """All valid JSON records parse successfully."""
        processor = BatchProcessor()
        records = [
            RawRecord(
                record_id=f"rec-{i}",
                content=json.dumps({
                    "source_identifier": f"src-{i}",
                    "timestamp": "2024-01-01T00:00:00Z",
                    "raw_content": {"data": f"value-{i}"},
                }),
            )
            for i in range(5)
        ]

        result = processor.process_batch(records, "json")

        assert result.total_processed == 5
        assert result.total_success == 5
        assert result.total_failed == 0
        assert result.halted is False
        assert result.halt_reason is None
        assert len(result.errors) == 0
        assert len(result.successful_records) == 5

    def test_process_batch_empty_records(self):
        """Empty record list returns zero-count result."""
        processor = BatchProcessor()
        result = processor.process_batch([], "json")

        assert result.total_processed == 0
        assert result.total_success == 0
        assert result.total_failed == 0
        assert result.halted is False

    def test_process_batch_valid_xml(self):
        """Valid XML records parse successfully."""
        processor = BatchProcessor()
        xml_content = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0">
            <channel>
                <item>
                    <title>Test Article</title>
                    <link>http://example.com/1</link>
                    <description>Test body</description>
                </item>
            </channel>
        </rss>"""
        records = [RawRecord(record_id="xml-1", content=xml_content)]

        result = processor.process_batch(records, "xml")

        assert result.total_processed == 1
        assert result.total_success == 1
        assert result.total_failed == 0
        assert result.halted is False


class TestBatchProcessorFailureTracking:
    """Tests for per-record failure logging and tracking."""

    def test_individual_failure_logged_with_raw_input_ref(self):
        """Failed records include error message and raw input reference."""
        processor = BatchProcessor()
        bad_json = "{ not valid json }"
        records = [RawRecord(record_id="bad-1", content=bad_json)]

        result = processor.process_batch(records, "json")

        assert result.total_processed == 1
        assert result.total_failed == 1
        assert result.total_success == 0
        assert len(result.errors) == 1

        error = result.errors[0]
        assert error.record_id == "bad-1"
        assert "Invalid JSON syntax" in error.error_message
        assert error.raw_input_ref != ""

    def test_mixed_success_and_failure(self):
        """Processing continues after individual failures (Req 13.5)."""
        processor = BatchProcessor()
        records = [
            RawRecord(
                record_id="good-1",
                content=json.dumps({
                    "source_identifier": "src-1",
                    "timestamp": "2024-01-01T00:00:00Z",
                    "raw_content": "data",
                }),
            ),
            RawRecord(record_id="bad-1", content="invalid json"),
            RawRecord(
                record_id="good-2",
                content=json.dumps({
                    "source_identifier": "src-2",
                    "timestamp": "2024-01-01T00:00:00Z",
                    "raw_content": "data2",
                }),
            ),
        ]

        result = processor.process_batch(records, "json")

        assert result.total_processed == 3
        assert result.total_success == 2
        assert result.total_failed == 1
        assert result.halted is False
        assert len(result.errors) == 1
        assert result.errors[0].record_id == "bad-1"

    def test_consecutive_failure_counter_resets_on_success(self):
        """Consecutive failure counter resets when a record parses successfully."""
        processor = BatchProcessor(consecutive_failure_threshold=3)

        # 2 failures, 1 success, 2 failures -- should NOT halt
        records = [
            RawRecord(record_id="bad-1", content="invalid"),
            RawRecord(record_id="bad-2", content="invalid"),
            RawRecord(
                record_id="good-1",
                content=json.dumps({
                    "source_identifier": "s",
                    "timestamp": "2024-01-01T00:00:00Z",
                    "raw_content": "x",
                }),
            ),
            RawRecord(record_id="bad-3", content="invalid"),
            RawRecord(record_id="bad-4", content="invalid"),
        ]

        result = processor.process_batch(records, "json")

        assert result.total_processed == 5
        assert result.total_success == 1
        assert result.total_failed == 4
        assert result.halted is False


class TestBatchProcessorHalt:
    """Tests for batch halting after consecutive failures (Req 13.6)."""

    def test_halt_at_default_threshold(self):
        """Batch halts after 1,000 consecutive failures."""
        processor = BatchProcessor()
        records = [
            RawRecord(record_id=f"bad-{i}", content="invalid json")
            for i in range(1100)
        ]

        result = processor.process_batch(records, "json")

        assert result.halted is True
        assert result.total_processed == 1000
        assert result.total_failed == 1000
        assert result.total_success == 0
        assert "1000 consecutive" in result.halt_reason
        assert "threshold" in result.halt_reason

    def test_halt_at_custom_threshold(self):
        """Batch halts at custom threshold."""
        processor = BatchProcessor(consecutive_failure_threshold=5)
        records = [
            RawRecord(record_id=f"bad-{i}", content="invalid json")
            for i in range(10)
        ]

        result = processor.process_batch(records, "json")

        assert result.halted is True
        assert result.total_processed == 5
        assert result.total_failed == 5

    def test_halt_does_not_process_remaining_records(self):
        """After halt, remaining records are not processed."""
        processor = BatchProcessor(consecutive_failure_threshold=3)
        records = [
            RawRecord(record_id=f"bad-{i}", content="invalid json")
            for i in range(3)
        ] + [
            RawRecord(
                record_id="good-1",
                content=json.dumps({
                    "source_identifier": "s",
                    "timestamp": "2024-01-01T00:00:00Z",
                    "raw_content": "x",
                }),
            ),
        ]

        result = processor.process_batch(records, "json")

        assert result.halted is True
        assert result.total_processed == 3
        # The 4th record (good-1) was never reached
        assert result.total_success == 0

    def test_on_batch_halt_callback_invoked(self):
        """The on_batch_halt callback is invoked when batch halts."""
        callback = MagicMock()
        processor = BatchProcessor(
            consecutive_failure_threshold=3,
            on_batch_halt=callback,
        )
        records = [
            RawRecord(record_id=f"bad-{i}", content="invalid json")
            for i in range(5)
        ]

        result = processor.process_batch(records, "json")

        assert result.halted is True
        callback.assert_called_once()
        # Verify callback received the BatchResult
        call_arg = callback.call_args[0][0]
        assert isinstance(call_arg, BatchResult)
        assert call_arg.halted is True

    def test_callback_exception_does_not_prevent_result(self):
        """If callback raises, batch still returns result properly."""
        def bad_callback(result):
            raise RuntimeError("callback error")

        processor = BatchProcessor(
            consecutive_failure_threshold=3,
            on_batch_halt=bad_callback,
        )
        records = [
            RawRecord(record_id=f"bad-{i}", content="invalid")
            for i in range(5)
        ]

        # Should not raise
        result = processor.process_batch(records, "json")
        assert result.halted is True

    def test_halt_emits_critical_log(self, caplog):
        """Batch halt emits a CRITICAL-level log notification."""
        processor = BatchProcessor(consecutive_failure_threshold=3)
        records = [
            RawRecord(record_id=f"bad-{i}", content="invalid")
            for i in range(5)
        ]

        with caplog.at_level(logging.CRITICAL):
            processor.process_batch(records, "json")

        assert any("BATCH HALT NOTIFICATION" in msg for msg in caplog.messages)


class TestBatchProcessorValidation:
    """Tests for input validation."""

    def test_invalid_parser_type_raises_error(self):
        """Unsupported parser_type raises ValueError."""
        processor = BatchProcessor()
        records = [RawRecord(record_id="r-1", content="data")]

        with pytest.raises(ValueError, match="Unsupported parser_type"):
            processor.process_batch(records, "yaml")

    def test_invalid_threshold_raises_error(self):
        """consecutive_failure_threshold < 1 raises ValueError."""
        with pytest.raises(ValueError, match="consecutive_failure_threshold must be at least 1"):
            BatchProcessor(consecutive_failure_threshold=0)

    def test_negative_threshold_raises_error(self):
        """Negative threshold raises ValueError."""
        with pytest.raises(ValueError, match="consecutive_failure_threshold must be at least 1"):
            BatchProcessor(consecutive_failure_threshold=-10)
