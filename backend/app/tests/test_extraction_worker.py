"""Unit tests for the extraction pipeline worker.

Tests the extraction worker logic including:
- Successful extraction with entities found
- Records with zero entities (Requirement 5.8)
- Records with empty/no body text
- Error handling: logs failures, sets status to 'failed', skips (Requirement 5.7)
- Text length validation for SLA compliance (Requirement 5.6)
- Record not found handling
- Task configuration constants

Requirements traced: 5.6, 5.7, 5.8
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from dataclasses import dataclass
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Module-level mocking for unavailable dependencies
# ---------------------------------------------------------------------------


def _create_mock_module(name: str) -> ModuleType:
    """Create a mock module and register it in sys.modules."""
    mod = ModuleType(name)
    sys.modules[name] = mod
    return mod


# Mock celery and its submodules
if "celery" not in sys.modules:
    _celery_mod = _create_mock_module("celery")

    class _MockCeleryApp:
        def __init__(self, *args, **kwargs):
            self.main = args[0] if args else "test"
            self.conf = MagicMock()
            self.conf.update = MagicMock()
            self.conf.task_routes = {}

        def task(self, *args, **kwargs):
            def decorator(func):
                return func
            return decorator

    _celery_mod.Celery = _MockCeleryApp  # type: ignore[attr-defined]
    _celery_mod.Task = type("Task", (), {})  # type: ignore[attr-defined]
    _celery_exc = _create_mock_module("celery.exceptions")
    _celery_exc.SoftTimeLimitExceeded = type(  # type: ignore[attr-defined]
        "SoftTimeLimitExceeded", (Exception,), {}
    )

# Mock sqlalchemy modules minimally for config import
if "sqlalchemy" not in sys.modules:
    _sa_mod = _create_mock_module("sqlalchemy")
    _sa_mod.select = MagicMock()  # type: ignore[attr-defined]
    _sa_mod.String = MagicMock  # type: ignore[attr-defined]
    _sa_mod.Text = MagicMock  # type: ignore[attr-defined]
    _sa_mod.Integer = MagicMock  # type: ignore[attr-defined]
    _sa_mod.DateTime = MagicMock  # type: ignore[attr-defined]
    _sa_mod.CheckConstraint = MagicMock  # type: ignore[attr-defined]
    _sa_mod.func = MagicMock()  # type: ignore[attr-defined]
    _sa_mod.Float = MagicMock  # type: ignore[attr-defined]
    _sa_mod.Boolean = MagicMock  # type: ignore[attr-defined]
    _create_mock_module("sqlalchemy.ext")

    class _MockAsyncSessionmaker:
        def __class_getitem__(cls, item):
            return cls

    _sa_ext_async = _create_mock_module("sqlalchemy.ext.asyncio")
    _sa_ext_async.AsyncSession = MagicMock  # type: ignore[attr-defined]
    _sa_ext_async.AsyncEngine = MagicMock  # type: ignore[attr-defined]
    _sa_ext_async.async_sessionmaker = _MockAsyncSessionmaker  # type: ignore[attr-defined]
    _sa_ext_async.create_async_engine = MagicMock  # type: ignore[attr-defined]
    _create_mock_module("sqlalchemy.dialects")
    _sa_pg = _create_mock_module("sqlalchemy.dialects.postgresql")
    _sa_pg.UUID = MagicMock  # type: ignore[attr-defined]
    _sa_pg.JSONB = MagicMock  # type: ignore[attr-defined]
    _create_mock_module("sqlalchemy.orm")
    _sa_orm = sys.modules["sqlalchemy.orm"]
    _sa_orm.Mapped = MagicMock  # type: ignore[attr-defined]
    _sa_orm.mapped_column = MagicMock  # type: ignore[attr-defined]
    _sa_orm.relationship = MagicMock  # type: ignore[attr-defined]
    _sa_orm.DeclarativeBase = type("DeclarativeBase", (), {})  # type: ignore[attr-defined]

# Mock pydantic_settings
if "pydantic_settings" not in sys.modules:
    _ps_mod = _create_mock_module("pydantic_settings")
    _ps_mod.BaseSettings = type("BaseSettings", (), {"model_config": {}})  # type: ignore[attr-defined]
    _ps_mod.SettingsConfigDict = MagicMock(return_value={})  # type: ignore[attr-defined]

# Mock pydantic
if "pydantic" not in sys.modules:
    _p_mod = _create_mock_module("pydantic")
    _p_mod.BaseModel = type("BaseModel", (), {})  # type: ignore[attr-defined]
    _p_mod.Field = MagicMock  # type: ignore[attr-defined]
    _p_mod.field_validator = MagicMock(return_value=lambda f: f)  # type: ignore[attr-defined]

# Mock asyncpg
if "asyncpg" not in sys.modules:
    _create_mock_module("asyncpg")

# ---------------------------------------------------------------------------
# Now import the worker module (after mocks are in place)
# ---------------------------------------------------------------------------

from app.workers.extraction_worker import (
    MAX_TEXT_LENGTH_FOR_SLA,
    TASK_NAME,
    TASK_QUEUE,
    TASK_SOFT_TIME_LIMIT,
    _extract_entities_task_impl,
    process_record_with_deps,
)


# ---------------------------------------------------------------------------
# Helper to run async tests without pytest-asyncio
# ---------------------------------------------------------------------------


def run_async(coro):
    """Run an async coroutine in a new event loop."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ---------------------------------------------------------------------------
# Fixtures and test helpers
# ---------------------------------------------------------------------------


@dataclass
class MockIngestedRecord:
    """Mock IngestedRecord model for testing."""

    record_id: uuid.UUID
    source_type: str = "news"
    source_identifier: str = "test-source"
    title: str = "Test Article"
    body_text: str | None = "John Smith visited Acme Corporation in New York yesterday."
    processing_status: str | None = "pending"


def make_mock_record(
    record_id: uuid.UUID | None = None,
    body_text: str | None = "John Smith visited Acme Corporation in New York yesterday.",
    processing_status: str = "pending",
) -> MockIngestedRecord:
    """Create a mock ingested record for testing."""
    return MockIngestedRecord(
        record_id=record_id or uuid.uuid4(),
        body_text=body_text,
        processing_status=processing_status,
    )


@dataclass
class MockExtractedEntity:
    """Mock extracted entity for testing."""

    entity_text: str
    entity_type: str
    confidence: float
    span_start: int
    span_end: int
    low_confidence: bool
    source_record_id: uuid.UUID

    def to_schema(self):
        """Return a mock schema object."""
        return MagicMock(
            mention_id=uuid.uuid4(),
            source_record_id=self.source_record_id,
            entity_text=self.entity_text,
            entity_type=self.entity_type,
            confidence=self.confidence,
            span_start=self.span_start,
            span_end=self.span_end,
            low_confidence=self.low_confidence,
        )


@dataclass
class MockExtractionResult:
    """Mock ExtractionResult for testing."""

    entities: list
    processing_time_ms: int = 150
    source_record_id: uuid.UUID | None = None
    error: str | None = None


def _make_deps(
    record=None,
    extraction_result=None,
    cooccurrences=None,
    store_result=None,
    extract_side_effect=None,
):
    """Create mock dependencies for process_record_with_deps.

    Returns:
        Dict of keyword arguments to pass to process_record_with_deps.
    """
    status_updates = []

    async def load_record(record_uuid):
        return record

    async def update_status(rec, status):
        rec.processing_status = status
        status_updates.append((rec, status))

    mock_extractor = MagicMock()
    if extract_side_effect:
        mock_extractor.extract = AsyncMock(side_effect=extract_side_effect)
    else:
        mock_extractor.extract = AsyncMock(return_value=extraction_result)

    mock_detector = MagicMock()
    mock_detector.detect_cooccurrences = MagicMock(return_value=cooccurrences or [])

    async def store_entities(entity_schemas):
        return store_result or []

    return {
        "load_record": load_record,
        "extractor": mock_extractor,
        "detector": mock_detector,
        "store_entities": store_entities,
        "update_status": update_status,
    }, mock_extractor, mock_detector, status_updates


# ---------------------------------------------------------------------------
# Tests for task configuration constants
# ---------------------------------------------------------------------------


class TestTaskConfiguration:
    """Tests for Celery task configuration constants."""

    def test_task_name(self):
        """Verify the task name is correct."""
        assert TASK_NAME == "app.workers.extraction_worker.extract_entities_task"

    def test_task_queue(self):
        """Verify task is configured for 'extraction' queue."""
        assert TASK_QUEUE == "extraction"

    def test_task_soft_time_limit(self):
        """Verify task has 30-second soft time limit."""
        assert TASK_SOFT_TIME_LIMIT == 30

    def test_max_text_length_constant(self):
        """Verify the SLA text length constant is 50,000."""
        assert MAX_TEXT_LENGTH_FOR_SLA == 50_000


# ---------------------------------------------------------------------------
# Tests for successful extraction
# ---------------------------------------------------------------------------


class TestSuccessfulExtraction:
    """Tests for successful entity extraction pipeline."""

    def test_successful_extraction_with_entities(self):
        """Test extraction completes and returns entity count."""
        record_id = uuid.uuid4()
        record = make_mock_record(record_id=record_id)

        mock_entities = [
            MockExtractedEntity(
                entity_text="John Smith",
                entity_type="Person",
                confidence=0.85,
                span_start=0,
                span_end=10,
                low_confidence=False,
                source_record_id=record_id,
            ),
            MockExtractedEntity(
                entity_text="Acme Corporation",
                entity_type="Organization",
                confidence=0.80,
                span_start=19,
                span_end=35,
                low_confidence=False,
                source_record_id=record_id,
            ),
        ]

        mock_extraction_result = MockExtractionResult(
            entities=mock_entities,
            processing_time_ms=150,
            source_record_id=record_id,
        )

        deps, mock_extractor, mock_detector, status_updates = _make_deps(
            record=record,
            extraction_result=mock_extraction_result,
            store_result=["id1", "id2"],
        )

        result = run_async(
            process_record_with_deps(str(record_id), **deps)
        )

        assert result["status"] == "completed"
        assert result["entity_count"] == 2
        assert result["source_record_id"] == str(record_id)
        assert record.processing_status == "completed"

    def test_extraction_stores_entities(self):
        """Test that extracted entities are stored via store_entities."""
        record_id = uuid.uuid4()
        record = make_mock_record(record_id=record_id)

        mock_entities = [
            MockExtractedEntity(
                entity_text="Test Entity",
                entity_type="Person",
                confidence=0.9,
                span_start=0,
                span_end=11,
                low_confidence=False,
                source_record_id=record_id,
            ),
        ]

        mock_extraction_result = MockExtractionResult(
            entities=mock_entities,
            processing_time_ms=100,
        )

        store_called_with = []

        async def mock_store_entities(entity_schemas):
            store_called_with.extend(entity_schemas)
            return ["id1"]

        deps, _, _, _ = _make_deps(
            record=record,
            extraction_result=mock_extraction_result,
        )
        deps["store_entities"] = mock_store_entities

        run_async(process_record_with_deps(str(record_id), **deps))

        # Verify store was called with 1 entity schema
        assert len(store_called_with) == 1

    def test_result_contains_stored_mention_ids(self):
        """Test that result includes stored mention IDs."""
        record_id = uuid.uuid4()
        record = make_mock_record(record_id=record_id)

        mock_entities = [
            MockExtractedEntity(
                entity_text="Entity",
                entity_type="Person",
                confidence=0.9,
                span_start=0,
                span_end=6,
                low_confidence=False,
                source_record_id=record_id,
            ),
        ]

        mock_extraction_result = MockExtractionResult(
            entities=mock_entities,
            processing_time_ms=100,
        )

        deps, _, _, _ = _make_deps(
            record=record,
            extraction_result=mock_extraction_result,
            store_result=["mention-id-1"],
        )

        result = run_async(process_record_with_deps(str(record_id), **deps))

        assert result["stored_mention_ids"] == ["mention-id-1"]


# ---------------------------------------------------------------------------
# Tests for zero entities (Requirement 5.8)
# ---------------------------------------------------------------------------


class TestZeroEntities:
    """Tests for handling records with zero extracted entities."""

    def test_zero_entities_sets_completed_status(self):
        """When no entities are found, status should be 'completed'."""
        record_id = uuid.uuid4()
        record = make_mock_record(
            record_id=record_id,
            body_text="Simple text with no recognizable entities xyz123.",
        )

        mock_extraction_result = MockExtractionResult(
            entities=[],
            processing_time_ms=50,
        )

        deps, _, _, _ = _make_deps(
            record=record,
            extraction_result=mock_extraction_result,
        )

        result = run_async(process_record_with_deps(str(record_id), **deps))

        assert result["status"] == "completed"
        assert result["entity_count"] == 0
        assert "zero entities" in result.get("message", "").lower()
        assert record.processing_status == "completed"

    def test_empty_body_text_sets_completed_status(self):
        """When body_text is empty, status should be 'completed' with zero entities."""
        record_id = uuid.uuid4()
        record = make_mock_record(record_id=record_id, body_text="")

        deps, _, _, _ = _make_deps(record=record)

        result = run_async(process_record_with_deps(str(record_id), **deps))

        assert result["status"] == "completed"
        assert result["entity_count"] == 0
        assert record.processing_status == "completed"

    def test_none_body_text_sets_completed_status(self):
        """When body_text is None, status should be 'completed' with zero entities."""
        record_id = uuid.uuid4()
        record = make_mock_record(record_id=record_id, body_text=None)

        deps, _, _, _ = _make_deps(record=record)

        result = run_async(process_record_with_deps(str(record_id), **deps))

        assert result["status"] == "completed"
        assert result["entity_count"] == 0
        assert record.processing_status == "completed"

    def test_whitespace_only_body_text_is_treated_as_empty(self):
        """When body_text is only whitespace, treat as empty."""
        record_id = uuid.uuid4()
        record = make_mock_record(record_id=record_id, body_text="   \n\t  ")

        deps, _, _, _ = _make_deps(record=record)

        result = run_async(process_record_with_deps(str(record_id), **deps))

        assert result["status"] == "completed"
        assert result["entity_count"] == 0


# ---------------------------------------------------------------------------
# Tests for error handling (Requirement 5.7)
# ---------------------------------------------------------------------------


class TestErrorHandling:
    """Tests for error handling - log failures, set status to failed, skip."""

    def test_record_not_found_returns_failed(self):
        """When record doesn't exist in DB, return failed status."""
        record_id = uuid.uuid4()

        deps, _, _, _ = _make_deps(record=None)

        result = run_async(process_record_with_deps(str(record_id), **deps))

        assert result["status"] == "failed"
        assert "not found" in result["error"].lower()

    def test_extraction_error_propagates(self):
        """When extraction raises an exception, it propagates."""
        record_id = uuid.uuid4()
        record = make_mock_record(record_id=record_id)

        deps, _, _, _ = _make_deps(
            record=record,
            extract_side_effect=RuntimeError("NLP model unavailable"),
        )

        with pytest.raises(RuntimeError, match="NLP model unavailable"):
            run_async(process_record_with_deps(str(record_id), **deps))

    def test_invalid_uuid_raises_error(self):
        """When source_record_id is not a valid UUID, raise ValueError."""
        deps, _, _, _ = _make_deps(record=None)

        with pytest.raises(ValueError):
            run_async(
                process_record_with_deps("not-a-valid-uuid", **deps)
            )

    def test_task_impl_returns_failed_on_error(self):
        """Test the task impl catches exceptions and returns failed status."""
        record_id = str(uuid.uuid4())

        with patch(
            "app.workers.extraction_worker._run_async",
            side_effect=RuntimeError("DB connection failed"),
        ):
            result = _extract_entities_task_impl(record_id)

        assert result["status"] == "failed"
        assert result["entity_count"] == 0
        assert "DB connection failed" in result["error"]

    def test_task_impl_handles_timeout(self):
        """Test the task impl handles SoftTimeLimitExceeded."""
        from celery.exceptions import SoftTimeLimitExceeded

        record_id = str(uuid.uuid4())

        with patch(
            "app.workers.extraction_worker._run_async",
            side_effect=SoftTimeLimitExceeded("Time limit exceeded"),
        ):
            result = _extract_entities_task_impl(record_id)

        assert result["status"] == "failed"
        assert "time limit" in result["error"].lower()
        assert result["entity_count"] == 0


# ---------------------------------------------------------------------------
# Tests for text length validation (Requirement 5.6)
# ---------------------------------------------------------------------------


class TestTextLengthValidation:
    """Tests for text length validation and SLA compliance."""

    def test_text_within_sla_limit_processed_normally(self):
        """Text ≤50,000 chars should be processed within SLA."""
        record_id = uuid.uuid4()
        short_text = "A" * 1000
        record = make_mock_record(record_id=record_id, body_text=short_text)

        mock_extraction_result = MockExtractionResult(
            entities=[],
            processing_time_ms=10,
        )

        deps, _, _, _ = _make_deps(
            record=record,
            extraction_result=mock_extraction_result,
        )

        result = run_async(process_record_with_deps(str(record_id), **deps))

        assert result["status"] == "completed"
        assert result["text_length"] == 1000

    def test_text_exceeding_sla_limit_still_processed(self):
        """Text >50,000 chars should still be processed (with a warning logged)."""
        record_id = uuid.uuid4()
        long_text = "A" * 60000
        record = make_mock_record(record_id=record_id, body_text=long_text)

        mock_extraction_result = MockExtractionResult(
            entities=[],
            processing_time_ms=200,
        )

        deps, _, _, _ = _make_deps(
            record=record,
            extraction_result=mock_extraction_result,
        )

        result = run_async(process_record_with_deps(str(record_id), **deps))

        # Should still complete even if over SLA limit
        assert result["status"] == "completed"
        assert result["text_length"] == 60000

    def test_text_at_exact_sla_boundary(self):
        """Text exactly 50,000 chars should be processed without warning."""
        record_id = uuid.uuid4()
        boundary_text = "A" * MAX_TEXT_LENGTH_FOR_SLA
        record = make_mock_record(record_id=record_id, body_text=boundary_text)

        mock_extraction_result = MockExtractionResult(
            entities=[],
            processing_time_ms=25,
        )

        deps, _, _, _ = _make_deps(
            record=record,
            extraction_result=mock_extraction_result,
        )

        result = run_async(process_record_with_deps(str(record_id), **deps))

        assert result["status"] == "completed"
        assert result["text_length"] == MAX_TEXT_LENGTH_FOR_SLA


# ---------------------------------------------------------------------------
# Tests for co-occurrence detection integration
# ---------------------------------------------------------------------------


class TestCoOccurrenceIntegration:
    """Tests for co-occurrence detection within the worker."""

    def test_cooccurrences_detected_and_counted(self):
        """Test that co-occurrence detection is called and results counted."""
        record_id = uuid.uuid4()
        record = make_mock_record(record_id=record_id)

        mock_entities = [
            MockExtractedEntity(
                entity_text="John",
                entity_type="Person",
                confidence=0.85,
                span_start=0,
                span_end=4,
                low_confidence=False,
                source_record_id=record_id,
            ),
            MockExtractedEntity(
                entity_text="Acme",
                entity_type="Organization",
                confidence=0.80,
                span_start=19,
                span_end=23,
                low_confidence=False,
                source_record_id=record_id,
            ),
        ]

        mock_extraction_result = MockExtractionResult(
            entities=mock_entities,
            processing_time_ms=100,
        )

        mock_cooccurrence = MagicMock()
        mock_cooccurrence.entity_a_id = "John"
        mock_cooccurrence.entity_b_id = "Acme"

        deps, _, mock_detector, _ = _make_deps(
            record=record,
            extraction_result=mock_extraction_result,
            cooccurrences=[mock_cooccurrence],
            store_result=["id1", "id2"],
        )

        result = run_async(process_record_with_deps(str(record_id), **deps))

        assert result["cooccurrence_count"] == 1
        mock_detector.detect_cooccurrences.assert_called_once_with(
            text=record.body_text,
            entities=mock_entities,
        )

    def test_no_cooccurrences_when_single_entity(self):
        """With only one entity, co-occurrences should be empty."""
        record_id = uuid.uuid4()
        record = make_mock_record(record_id=record_id)

        mock_entities = [
            MockExtractedEntity(
                entity_text="Solo",
                entity_type="Person",
                confidence=0.9,
                span_start=0,
                span_end=4,
                low_confidence=False,
                source_record_id=record_id,
            ),
        ]

        mock_extraction_result = MockExtractionResult(
            entities=mock_entities,
            processing_time_ms=50,
        )

        deps, _, mock_detector, _ = _make_deps(
            record=record,
            extraction_result=mock_extraction_result,
            cooccurrences=[],
            store_result=["id1"],
        )

        result = run_async(process_record_with_deps(str(record_id), **deps))

        assert result["cooccurrence_count"] == 0
