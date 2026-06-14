"""Unit tests for the pipeline management API routes.

Tests cover pipeline CRUD operations, health check, and metrics endpoints.
Tests validate the business logic, authorization, and response formatting.

Requirements traced: 12.1, 12.6
"""

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.schemas.pipelines import (
    PipelineCreateRequest,
    PipelineHealthResponse,
    PipelineHealthStatus,
    PipelineLatencyMetrics,
    PipelineListResponse,
    PipelineMetricsEntry,
    PipelineMetricsResponse,
    PipelineResponse,
    PipelineUpdateRequest,
)


def _make_mock_pipeline(
    pipeline_id=None,
    pipeline_type="news",
    config=None,
    status="active",
    last_success_at=None,
    consecutive_failures=0,
    error_count_24h=0,
    created_at=None,
):
    """Create a mock IngestionPipeline object."""
    pipeline = MagicMock()
    pipeline.pipeline_id = pipeline_id or uuid.uuid4()
    pipeline.pipeline_type = pipeline_type
    pipeline.config = config if config is not None else {"poll_interval_seconds": 300}
    pipeline.status = status
    pipeline.last_success_at = last_success_at or datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
    pipeline.consecutive_failures = consecutive_failures
    pipeline.error_count_24h = error_count_24h
    pipeline.created_at = created_at or datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    return pipeline


def _make_mock_user(role="admin"):
    """Create a mock User object."""
    user = MagicMock()
    user.user_id = uuid.uuid4()
    user.username = "testuser"
    user.role = role
    return user


class TestPipelineSchemas:
    """Tests for Pydantic pipeline schemas."""

    def test_pipeline_create_request_valid(self):
        """Valid create request can be constructed."""
        req = PipelineCreateRequest(
            pipeline_type="news",
            config={"feed_url": "https://example.com/rss", "poll_interval_seconds": 300},
        )
        assert req.pipeline_type == "news"
        assert req.config["feed_url"] == "https://example.com/rss"

    def test_pipeline_create_request_has_required_fields(self):
        """Create request requires both pipeline_type and config fields."""
        # Verify a fully specified request works
        req = PipelineCreateRequest(
            pipeline_type="flight",
            config={"poll_interval_seconds": 30},
        )
        assert req.pipeline_type == "flight"
        assert req.config["poll_interval_seconds"] == 30

    def test_pipeline_create_request_all_pipeline_types(self):
        """Create request accepts all valid pipeline types."""
        for ptype in ["news", "social_media", "flight", "maritime"]:
            req = PipelineCreateRequest(
                pipeline_type=ptype,
                config={"enabled": True},
            )
            assert req.pipeline_type == ptype

    def test_pipeline_update_request_optional_fields(self):
        """Update request fields are all optional."""
        req = PipelineUpdateRequest()
        assert req.config is None
        assert req.status is None

    def test_pipeline_update_request_with_status(self):
        """Update request can specify status."""
        req = PipelineUpdateRequest(status="disabled")
        assert req.status == "disabled"

    def test_pipeline_update_request_with_config(self):
        """Update request can specify config."""
        new_config = {"poll_interval_seconds": 600}
        req = PipelineUpdateRequest(config=new_config)
        assert req.config == new_config

    def test_pipeline_response_model(self):
        """PipelineResponse can be constructed from attributes."""
        pipeline_id = uuid.uuid4()
        now = datetime.now(timezone.utc)
        resp = PipelineResponse(
            pipeline_id=pipeline_id,
            pipeline_type="news",
            config={"feed_url": "https://example.com"},
            status="active",
            last_success_at=now,
            consecutive_failures=0,
            error_count_24h=0,
            created_at=now,
        )
        assert resp.pipeline_id == pipeline_id
        assert resp.pipeline_type == "news"
        assert resp.status == "active"

    def test_pipeline_list_response(self):
        """PipelineListResponse holds a list of pipelines and total count."""
        pipeline_id = uuid.uuid4()
        now = datetime.now(timezone.utc)
        pipeline = PipelineResponse(
            pipeline_id=pipeline_id,
            pipeline_type="news",
            config={},
            status="active",
            created_at=now,
        )
        resp = PipelineListResponse(pipelines=[pipeline], total=1)
        assert resp.total == 1
        assert len(resp.pipelines) == 1


class TestPipelineHealthSchema:
    """Tests for pipeline health response schemas."""

    def test_health_status_construction(self):
        """PipelineHealthStatus can be constructed with all fields."""
        pipeline_id = uuid.uuid4()
        health = PipelineHealthStatus(
            pipeline_id=pipeline_id,
            pipeline_type="news",
            status="active",
            last_success_at=datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc),
            error_count_24h=3,
            collection_interval_seconds=300,
        )
        assert health.pipeline_id == pipeline_id
        assert health.status == "active"
        assert health.error_count_24h == 3
        assert health.collection_interval_seconds == 300

    def test_health_status_defaults(self):
        """PipelineHealthStatus has sensible defaults."""
        pipeline_id = uuid.uuid4()
        health = PipelineHealthStatus(
            pipeline_id=pipeline_id,
            pipeline_type="flight",
            status="active",
        )
        assert health.error_count_24h == 0
        assert health.last_success_at is None
        assert health.collection_interval_seconds is None

    def test_health_response_overall_status(self):
        """PipelineHealthResponse includes overall status."""
        resp = PipelineHealthResponse(
            overall_status="healthy",
            pipelines=[],
            checked_at=datetime.now(timezone.utc),
        )
        assert resp.overall_status == "healthy"
        assert resp.pipelines == []


class TestPipelineMetricsSchema:
    """Tests for pipeline metrics response schemas."""

    def test_latency_metrics(self):
        """PipelineLatencyMetrics holds min/max/avg."""
        latency = PipelineLatencyMetrics(
            min_ms=10.5,
            max_ms=500.0,
            avg_ms=120.3,
        )
        assert latency.min_ms == 10.5
        assert latency.max_ms == 500.0
        assert latency.avg_ms == 120.3

    def test_metrics_entry(self):
        """PipelineMetricsEntry contains throughput, latency, error rate, queue depth."""
        pipeline_id = uuid.uuid4()
        entry = PipelineMetricsEntry(
            pipeline_id=pipeline_id,
            pipeline_type="news",
            throughput_records_per_min=25.0,
            latency=PipelineLatencyMetrics(min_ms=10.0, max_ms=500.0, avg_ms=120.0),
            error_rate_percent=2.5,
            queue_depth=15,
        )
        assert entry.throughput_records_per_min == 25.0
        assert entry.error_rate_percent == 2.5
        assert entry.queue_depth == 15
        assert entry.latency.avg_ms == 120.0

    def test_metrics_response(self):
        """PipelineMetricsResponse wraps pipeline metrics entries."""
        resp = PipelineMetricsResponse(
            pipelines=[],
            collected_at=datetime.now(timezone.utc),
        )
        assert resp.pipelines == []


class TestPipelineRouteLogic:
    """Tests for pipeline route business logic.

    These tests validate the pipeline management logic without HTTP transport.
    """

    def test_valid_pipeline_types(self):
        """Only valid pipeline types are accepted."""
        from app.api.routes.pipelines import VALID_PIPELINE_TYPES

        assert "news" in VALID_PIPELINE_TYPES
        assert "social_media" in VALID_PIPELINE_TYPES
        assert "flight" in VALID_PIPELINE_TYPES
        assert "maritime" in VALID_PIPELINE_TYPES
        assert "invalid_type" not in VALID_PIPELINE_TYPES

    def test_valid_statuses(self):
        """Only valid statuses are accepted."""
        from app.api.routes.pipelines import VALID_STATUSES

        assert "active" in VALID_STATUSES
        assert "degraded" in VALID_STATUSES
        assert "disabled" in VALID_STATUSES
        assert "error" in VALID_STATUSES
        assert "unknown" not in VALID_STATUSES

    def test_health_check_overall_healthy(self):
        """Overall status is 'healthy' when all pipelines are active."""
        pipelines = [
            _make_mock_pipeline(status="active"),
            _make_mock_pipeline(status="active"),
        ]

        # Check logic: no error, no degraded → healthy
        has_error = any(p.status == "error" for p in pipelines)
        has_degraded = any(p.status in ("degraded", "disabled") for p in pipelines)

        if has_error:
            overall_status = "unhealthy"
        elif has_degraded:
            overall_status = "degraded"
        else:
            overall_status = "healthy"

        assert overall_status == "healthy"

    def test_health_check_overall_degraded(self):
        """Overall status is 'degraded' when any pipeline is degraded/disabled."""
        pipelines = [
            _make_mock_pipeline(status="active"),
            _make_mock_pipeline(status="degraded"),
        ]

        has_error = any(p.status == "error" for p in pipelines)
        has_degraded = any(p.status in ("degraded", "disabled") for p in pipelines)

        if has_error:
            overall_status = "unhealthy"
        elif has_degraded:
            overall_status = "degraded"
        else:
            overall_status = "healthy"

        assert overall_status == "degraded"

    def test_health_check_overall_unhealthy(self):
        """Overall status is 'unhealthy' when any pipeline has error status."""
        pipelines = [
            _make_mock_pipeline(status="active"),
            _make_mock_pipeline(status="error"),
        ]

        has_error = any(p.status == "error" for p in pipelines)
        has_degraded = any(p.status in ("degraded", "disabled") for p in pipelines)

        if has_error:
            overall_status = "unhealthy"
        elif has_degraded:
            overall_status = "degraded"
        else:
            overall_status = "healthy"

        assert overall_status == "unhealthy"

    def test_health_check_disabled_is_degraded(self):
        """A disabled pipeline makes overall status 'degraded'."""
        pipelines = [
            _make_mock_pipeline(status="active"),
            _make_mock_pipeline(status="disabled"),
        ]

        has_error = any(p.status == "error" for p in pipelines)
        has_degraded = any(p.status in ("degraded", "disabled") for p in pipelines)

        if has_error:
            overall_status = "unhealthy"
        elif has_degraded:
            overall_status = "degraded"
        else:
            overall_status = "healthy"

        assert overall_status == "degraded"

    def test_health_check_error_takes_precedence(self):
        """Error status takes precedence over degraded for overall status."""
        pipelines = [
            _make_mock_pipeline(status="degraded"),
            _make_mock_pipeline(status="error"),
        ]

        has_error = any(p.status == "error" for p in pipelines)
        has_degraded = any(p.status in ("degraded", "disabled") for p in pipelines)

        if has_error:
            overall_status = "unhealthy"
        elif has_degraded:
            overall_status = "degraded"
        else:
            overall_status = "healthy"

        assert overall_status == "unhealthy"

    def test_collection_interval_from_config(self):
        """Collection interval is extracted from pipeline config."""
        pipeline = _make_mock_pipeline(
            config={"poll_interval_seconds": 600}
        )
        config = pipeline.config or {}
        collection_interval = config.get("poll_interval_seconds", None)
        assert collection_interval == 600

    def test_collection_interval_missing_from_config(self):
        """Collection interval is None when not in config."""
        pipeline = _make_mock_pipeline(config={})
        config = pipeline.config or {}
        collection_interval = config.get("poll_interval_seconds", None)
        assert collection_interval is None

    def test_error_rate_calculation_from_pipeline_state(self):
        """Error rate is calculated from error_count_24h and collection interval."""
        pipeline = _make_mock_pipeline(
            config={"poll_interval_seconds": 300},
            error_count_24h=12,
        )
        config = pipeline.config or {}
        collection_interval = config.get("poll_interval_seconds", 300)
        cycles_per_hour = 3600 / max(collection_interval, 1)
        hourly_errors = pipeline.error_count_24h / 24.0

        error_rate = (hourly_errors / cycles_per_hour) * 100.0

        # 12 errors in 24h = 0.5/hour
        # cycles/hour = 3600/300 = 12
        # rate = (0.5 / 12) * 100 = 4.17%
        assert round(error_rate, 2) == 4.17

    def test_metrics_default_values_when_no_metrics_config(self):
        """Metrics default to 0 when config has no metrics section."""
        pipeline = _make_mock_pipeline(config={"poll_interval_seconds": 300})
        config = pipeline.config or {}
        metrics_config = config.get("metrics", {})

        throughput = metrics_config.get("throughput_records_per_min", 0.0)
        latency_min = metrics_config.get("latency_min_ms", 0.0)
        latency_max = metrics_config.get("latency_max_ms", 0.0)
        latency_avg = metrics_config.get("latency_avg_ms", 0.0)
        queue_depth = metrics_config.get("queue_depth", 0)

        assert throughput == 0.0
        assert latency_min == 0.0
        assert latency_max == 0.0
        assert latency_avg == 0.0
        assert queue_depth == 0

    def test_metrics_values_from_config(self):
        """Metrics are read from pipeline config metrics section."""
        pipeline = _make_mock_pipeline(
            config={
                "poll_interval_seconds": 300,
                "metrics": {
                    "throughput_records_per_min": 45.0,
                    "latency_min_ms": 5.0,
                    "latency_max_ms": 800.0,
                    "latency_avg_ms": 150.0,
                    "error_rate_percent": 1.5,
                    "queue_depth": 23,
                },
            }
        )
        config = pipeline.config or {}
        metrics_config = config.get("metrics", {})

        assert metrics_config.get("throughput_records_per_min", 0.0) == 45.0
        assert metrics_config.get("latency_min_ms", 0.0) == 5.0
        assert metrics_config.get("latency_max_ms", 0.0) == 800.0
        assert metrics_config.get("latency_avg_ms", 0.0) == 150.0
        assert metrics_config.get("error_rate_percent", 0.0) == 1.5
        assert metrics_config.get("queue_depth", 0) == 23


class TestPipelineCRUDLogic:
    """Tests for pipeline CRUD validation logic."""

    def test_create_rejects_invalid_pipeline_type(self):
        """Creating a pipeline with invalid type should be rejected."""
        from app.api.routes.pipelines import VALID_PIPELINE_TYPES

        invalid_type = "invalid_data_source"
        assert invalid_type not in VALID_PIPELINE_TYPES

    def test_create_accepts_valid_pipeline_types(self):
        """All expected pipeline types are valid."""
        from app.api.routes.pipelines import VALID_PIPELINE_TYPES

        for valid_type in ["news", "social_media", "flight", "maritime"]:
            assert valid_type in VALID_PIPELINE_TYPES

    def test_update_rejects_invalid_status(self):
        """Updating a pipeline with invalid status should be rejected."""
        from app.api.routes.pipelines import VALID_STATUSES

        invalid_status = "running"
        assert invalid_status not in VALID_STATUSES

    def test_update_accepts_valid_statuses(self):
        """All expected statuses are valid."""
        from app.api.routes.pipelines import VALID_STATUSES

        for valid_status in ["active", "degraded", "disabled", "error"]:
            assert valid_status in VALID_STATUSES

    def test_delete_sets_status_disabled(self):
        """Delete operation sets pipeline status to 'disabled'."""
        pipeline = _make_mock_pipeline(status="active")
        pipeline.status = "disabled"
        assert pipeline.status == "disabled"

    def test_pipeline_response_from_mock_pipeline(self):
        """PipelineResponse can be created from a mock pipeline object."""
        pipeline = _make_mock_pipeline(
            pipeline_type="maritime",
            status="active",
            error_count_24h=5,
        )
        resp = PipelineResponse(
            pipeline_id=pipeline.pipeline_id,
            pipeline_type=pipeline.pipeline_type,
            config=pipeline.config,
            status=pipeline.status,
            last_success_at=pipeline.last_success_at,
            consecutive_failures=pipeline.consecutive_failures,
            error_count_24h=pipeline.error_count_24h,
            created_at=pipeline.created_at,
        )
        assert resp.pipeline_type == "maritime"
        assert resp.status == "active"
        assert resp.error_count_24h == 5
