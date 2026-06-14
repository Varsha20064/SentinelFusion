"""Pydantic schemas for pipeline API endpoints.

Defines request/response models for pipeline CRUD operations,
health checks, and metrics reporting.

Requirements traced: 12.1, 12.6
"""

import uuid
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


# --- Request schemas ---


class PipelineCreateRequest(BaseModel):
    """Request body for creating a new ingestion pipeline."""

    pipeline_type: str = Field(
        ...,
        max_length=50,
        description="Type of pipeline: 'news', 'social_media', 'flight', 'maritime'",
    )
    config: dict[str, Any] = Field(
        ...,
        description="Pipeline configuration as JSON object",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "pipeline_type": "news",
                    "config": {
                        "feed_url": "https://feeds.example.com/rss",
                        "poll_interval_seconds": 300,
                        "source_reliability": 4,
                    },
                }
            ]
        }
    }


class PipelineUpdateRequest(BaseModel):
    """Request body for updating a pipeline configuration."""

    config: Optional[dict[str, Any]] = Field(
        default=None,
        description="Updated pipeline configuration",
    )
    status: Optional[str] = Field(
        default=None,
        description="Updated pipeline status: 'active', 'degraded', 'disabled', 'error'",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "config": {"poll_interval_seconds": 600},
                    "status": "active",
                }
            ]
        }
    }


# --- Response schemas ---


class PipelineResponse(BaseModel):
    """Response model for a single pipeline."""

    pipeline_id: uuid.UUID
    pipeline_type: str
    config: dict[str, Any]
    status: str
    last_success_at: Optional[datetime] = None
    consecutive_failures: Optional[int] = 0
    error_count_24h: Optional[int] = 0
    created_at: datetime

    model_config = {"from_attributes": True}


class PipelineListResponse(BaseModel):
    """Response model for listing pipelines."""

    pipelines: list[PipelineResponse]
    total: int


# --- Health check schemas ---


class PipelineHealthStatus(BaseModel):
    """Health status of a single pipeline."""

    pipeline_id: uuid.UUID
    pipeline_type: str
    status: str = Field(
        ...,
        description="Pipeline status: 'active', 'degraded', 'disabled', 'error'",
    )
    last_success_at: Optional[datetime] = Field(
        default=None,
        description="Timestamp of last successful collection",
    )
    error_count_24h: int = Field(
        default=0,
        description="Number of errors in the preceding 24-hour rolling window",
    )
    collection_interval_seconds: Optional[int] = Field(
        default=None,
        description="Configured collection interval in seconds",
    )


class PipelineHealthResponse(BaseModel):
    """Response model for pipeline health check endpoint."""

    overall_status: str = Field(
        ...,
        description="Overall system health: 'healthy', 'degraded', 'unhealthy'",
    )
    pipelines: list[PipelineHealthStatus]
    checked_at: datetime = Field(
        default_factory=lambda: datetime.utcnow(),
        description="Timestamp when health was checked",
    )


# --- Metrics schemas ---


class PipelineLatencyMetrics(BaseModel):
    """Latency metrics per collection cycle."""

    min_ms: float = Field(
        ...,
        description="Minimum processing latency in milliseconds",
    )
    max_ms: float = Field(
        ...,
        description="Maximum processing latency in milliseconds",
    )
    avg_ms: float = Field(
        ...,
        description="Average processing latency in milliseconds",
    )


class PipelineMetricsEntry(BaseModel):
    """Metrics for a single pipeline."""

    pipeline_id: uuid.UUID
    pipeline_type: str
    throughput_records_per_min: float = Field(
        ...,
        description="Ingestion throughput in records per minute",
    )
    latency: PipelineLatencyMetrics = Field(
        ...,
        description="Processing latency statistics (min/max/avg per cycle)",
    )
    error_rate_percent: float = Field(
        ...,
        description="Percentage of failed cycles per pipeline within the preceding hour",
    )
    queue_depth: int = Field(
        ...,
        description="Number of pending records in the pipeline queue",
    )


class PipelineMetricsResponse(BaseModel):
    """Response model for pipeline metrics endpoint."""

    pipelines: list[PipelineMetricsEntry]
    collected_at: datetime = Field(
        default_factory=lambda: datetime.utcnow(),
        description="Timestamp when metrics were collected",
    )
