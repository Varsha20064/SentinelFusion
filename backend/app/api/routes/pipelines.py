"""Pipeline management API routes for SentinelFusion.

Provides REST endpoints for pipeline CRUD operations, health checks,
and metrics reporting. Pipeline management (create, update, delete)
requires Admin role; read operations require authenticated user.

Requirements traced: 12.1, 12.6
"""

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_active_user
from app.core.database import get_db
from app.core.rbac import UserRole, require_role
from app.models.ingestion_pipeline import IngestionPipeline
from app.models.user import User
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

router = APIRouter()

# Valid pipeline statuses
VALID_STATUSES = {"active", "degraded", "disabled", "error"}

# Valid pipeline types
VALID_PIPELINE_TYPES = {"news", "social_media", "flight", "maritime"}


@router.get(
    "/health",
    response_model=PipelineHealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Pipeline health check",
    description="Report the health status of each configured ingestion pipeline.",
)
async def get_pipeline_health(
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> PipelineHealthResponse:
    """Health check endpoint for all pipelines.

    Reports status (active/degraded/disabled/error), last success timestamp,
    error count within the preceding 24-hour rolling window, and collection interval.

    Args:
        current_user: The authenticated user.
        db: Async database session.

    Returns:
        PipelineHealthResponse with overall status and per-pipeline health details.
    """
    result = await db.execute(select(IngestionPipeline))
    pipelines = result.scalars().all()

    health_statuses: list[PipelineHealthStatus] = []
    has_error = False
    has_degraded = False

    for pipeline in pipelines:
        # Extract collection interval from config
        config = pipeline.config or {}
        collection_interval = config.get("poll_interval_seconds", None)

        health_status = PipelineHealthStatus(
            pipeline_id=pipeline.pipeline_id,
            pipeline_type=pipeline.pipeline_type,
            status=pipeline.status,
            last_success_at=pipeline.last_success_at,
            error_count_24h=pipeline.error_count_24h or 0,
            collection_interval_seconds=collection_interval,
        )
        health_statuses.append(health_status)

        if pipeline.status == "error":
            has_error = True
        elif pipeline.status in ("degraded", "disabled"):
            has_degraded = True

    # Determine overall status
    if has_error:
        overall_status = "unhealthy"
    elif has_degraded:
        overall_status = "degraded"
    else:
        overall_status = "healthy"

    return PipelineHealthResponse(
        overall_status=overall_status,
        pipelines=health_statuses,
        checked_at=datetime.now(timezone.utc),
    )


@router.get(
    "/metrics",
    response_model=PipelineMetricsResponse,
    status_code=status.HTTP_200_OK,
    summary="Pipeline metrics",
    description="Report ingestion throughput, latency, error rates, and queue depth.",
)
async def get_pipeline_metrics(
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> PipelineMetricsResponse:
    """Metrics endpoint for all pipelines.

    Reports throughput (records/min), latency (min/max/avg per cycle),
    error rate (% failed cycles per pipeline within the preceding hour),
    and current queue depth (number of pending records per pipeline).

    Args:
        current_user: The authenticated user.
        db: Async database session.

    Returns:
        PipelineMetricsResponse with per-pipeline metric entries.
    """
    result = await db.execute(select(IngestionPipeline))
    pipelines = result.scalars().all()

    metrics_entries: list[PipelineMetricsEntry] = []

    for pipeline in pipelines:
        config = pipeline.config or {}

        # Extract metrics from pipeline config/state
        # In production, these would be computed from actual ingestion records
        # and timing data. For now, we derive from stored pipeline state.
        metrics_config = config.get("metrics", {})

        throughput = metrics_config.get("throughput_records_per_min", 0.0)
        latency_min = metrics_config.get("latency_min_ms", 0.0)
        latency_max = metrics_config.get("latency_max_ms", 0.0)
        latency_avg = metrics_config.get("latency_avg_ms", 0.0)
        error_rate = metrics_config.get("error_rate_percent", 0.0)
        queue_depth = metrics_config.get("queue_depth", 0)

        # Calculate error rate from pipeline state if not in metrics config
        if error_rate == 0.0 and pipeline.error_count_24h and pipeline.error_count_24h > 0:
            # Estimate: errors in 24h converted to hourly rate
            collection_interval = config.get("poll_interval_seconds", 300)
            cycles_per_hour = 3600 / max(collection_interval, 1)
            # error_count_24h / 24 gives hourly errors
            hourly_errors = pipeline.error_count_24h / 24.0
            if cycles_per_hour > 0:
                error_rate = (hourly_errors / cycles_per_hour) * 100.0

        metrics_entry = PipelineMetricsEntry(
            pipeline_id=pipeline.pipeline_id,
            pipeline_type=pipeline.pipeline_type,
            throughput_records_per_min=throughput,
            latency=PipelineLatencyMetrics(
                min_ms=latency_min,
                max_ms=latency_max,
                avg_ms=latency_avg,
            ),
            error_rate_percent=round(error_rate, 2),
            queue_depth=queue_depth,
        )
        metrics_entries.append(metrics_entry)

    return PipelineMetricsResponse(
        pipelines=metrics_entries,
        collected_at=datetime.now(timezone.utc),
    )


@router.get(
    "",
    response_model=PipelineListResponse,
    status_code=status.HTTP_200_OK,
    summary="List all pipelines",
    description="List all configured ingestion pipelines with their status.",
)
async def list_pipelines(
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> PipelineListResponse:
    """List all ingestion pipelines with status.

    Args:
        current_user: The authenticated user.
        db: Async database session.

    Returns:
        PipelineListResponse with list of all pipelines and total count.
    """
    result = await db.execute(select(IngestionPipeline))
    pipelines = result.scalars().all()

    pipeline_responses = [
        PipelineResponse(
            pipeline_id=p.pipeline_id,
            pipeline_type=p.pipeline_type,
            config=p.config,
            status=p.status,
            last_success_at=p.last_success_at,
            consecutive_failures=p.consecutive_failures,
            error_count_24h=p.error_count_24h,
            created_at=p.created_at,
        )
        for p in pipelines
    ]

    return PipelineListResponse(
        pipelines=pipeline_responses,
        total=len(pipeline_responses),
    )


@router.post(
    "",
    response_model=PipelineResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create pipeline",
    description="Create a new ingestion pipeline. Requires Admin role.",
)
async def create_pipeline(
    pipeline_data: PipelineCreateRequest,
    current_user: User = Depends(require_role(UserRole.ADMIN)),
    db: AsyncSession = Depends(get_db),
) -> PipelineResponse:
    """Create a new ingestion pipeline.

    Only accessible by users with Admin role. Validates the pipeline type
    and creates the pipeline in an 'active' status.

    Args:
        pipeline_data: Pipeline creation request with type and config.
        current_user: The authenticated admin user.
        db: Async database session.

    Returns:
        PipelineResponse with the created pipeline details.

    Raises:
        HTTPException 400: If the pipeline type is invalid.
    """
    if pipeline_data.pipeline_type not in VALID_PIPELINE_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid pipeline type '{pipeline_data.pipeline_type}'. "
            f"Must be one of: {sorted(VALID_PIPELINE_TYPES)}",
        )

    new_pipeline = IngestionPipeline(
        pipeline_type=pipeline_data.pipeline_type,
        config=pipeline_data.config,
        status="active",
        consecutive_failures=0,
        error_count_24h=0,
    )

    db.add(new_pipeline)
    await db.commit()
    await db.refresh(new_pipeline)

    return PipelineResponse(
        pipeline_id=new_pipeline.pipeline_id,
        pipeline_type=new_pipeline.pipeline_type,
        config=new_pipeline.config,
        status=new_pipeline.status,
        last_success_at=new_pipeline.last_success_at,
        consecutive_failures=new_pipeline.consecutive_failures,
        error_count_24h=new_pipeline.error_count_24h,
        created_at=new_pipeline.created_at,
    )


@router.get(
    "/{pipeline_id}",
    response_model=PipelineResponse,
    status_code=status.HTTP_200_OK,
    summary="Get pipeline details",
    description="Get detailed information about a specific pipeline.",
)
async def get_pipeline(
    pipeline_id: str,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> PipelineResponse:
    """Get pipeline details by ID.

    Args:
        pipeline_id: UUID of the pipeline to retrieve.
        current_user: The authenticated user.
        db: Async database session.

    Returns:
        PipelineResponse with full pipeline details.

    Raises:
        HTTPException 404: If the pipeline is not found.
    """
    result = await db.execute(
        select(IngestionPipeline).where(
            IngestionPipeline.pipeline_id == pipeline_id
        )
    )
    pipeline = result.scalar_one_or_none()

    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pipeline with ID '{pipeline_id}' not found",
        )

    return PipelineResponse(
        pipeline_id=pipeline.pipeline_id,
        pipeline_type=pipeline.pipeline_type,
        config=pipeline.config,
        status=pipeline.status,
        last_success_at=pipeline.last_success_at,
        consecutive_failures=pipeline.consecutive_failures,
        error_count_24h=pipeline.error_count_24h,
        created_at=pipeline.created_at,
    )


@router.put(
    "/{pipeline_id}",
    response_model=PipelineResponse,
    status_code=status.HTTP_200_OK,
    summary="Update pipeline",
    description="Update pipeline configuration. Requires Admin role.",
)
async def update_pipeline(
    pipeline_id: str,
    update_data: PipelineUpdateRequest,
    current_user: User = Depends(require_role(UserRole.ADMIN)),
    db: AsyncSession = Depends(get_db),
) -> PipelineResponse:
    """Update pipeline configuration.

    Only accessible by users with Admin role. Allows updating the
    pipeline config and/or status.

    Args:
        pipeline_id: UUID of the pipeline to update.
        update_data: Fields to update (config, status).
        current_user: The authenticated admin user.
        db: Async database session.

    Returns:
        PipelineResponse with the updated pipeline details.

    Raises:
        HTTPException 404: If the pipeline is not found.
        HTTPException 400: If the new status is invalid.
    """
    result = await db.execute(
        select(IngestionPipeline).where(
            IngestionPipeline.pipeline_id == pipeline_id
        )
    )
    pipeline = result.scalar_one_or_none()

    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pipeline with ID '{pipeline_id}' not found",
        )

    if update_data.status is not None:
        if update_data.status not in VALID_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status '{update_data.status}'. "
                f"Must be one of: {sorted(VALID_STATUSES)}",
            )
        pipeline.status = update_data.status

    if update_data.config is not None:
        pipeline.config = update_data.config

    await db.commit()
    await db.refresh(pipeline)

    return PipelineResponse(
        pipeline_id=pipeline.pipeline_id,
        pipeline_type=pipeline.pipeline_type,
        config=pipeline.config,
        status=pipeline.status,
        last_success_at=pipeline.last_success_at,
        consecutive_failures=pipeline.consecutive_failures,
        error_count_24h=pipeline.error_count_24h,
        created_at=pipeline.created_at,
    )


@router.delete(
    "/{pipeline_id}",
    response_model=PipelineResponse,
    status_code=status.HTTP_200_OK,
    summary="Disable pipeline",
    description="Disable (soft-delete) a pipeline. Requires Admin role.",
)
async def delete_pipeline(
    pipeline_id: str,
    current_user: User = Depends(require_role(UserRole.ADMIN)),
    db: AsyncSession = Depends(get_db),
) -> PipelineResponse:
    """Disable a pipeline (soft-delete).

    Sets the pipeline status to 'disabled' rather than physically deleting it.
    Only accessible by users with Admin role.

    Args:
        pipeline_id: UUID of the pipeline to disable.
        current_user: The authenticated admin user.
        db: Async database session.

    Returns:
        PipelineResponse with the disabled pipeline details.

    Raises:
        HTTPException 404: If the pipeline is not found.
    """
    result = await db.execute(
        select(IngestionPipeline).where(
            IngestionPipeline.pipeline_id == pipeline_id
        )
    )
    pipeline = result.scalar_one_or_none()

    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pipeline with ID '{pipeline_id}' not found",
        )

    pipeline.status = "disabled"
    await db.commit()
    await db.refresh(pipeline)

    return PipelineResponse(
        pipeline_id=pipeline.pipeline_id,
        pipeline_type=pipeline.pipeline_type,
        config=pipeline.config,
        status=pipeline.status,
        last_success_at=pipeline.last_success_at,
        consecutive_failures=pipeline.consecutive_failures,
        error_count_24h=pipeline.error_count_24h,
        created_at=pipeline.created_at,
    )
