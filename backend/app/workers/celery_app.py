"""Unified Celery application configuration for SentinelFusion.

Provides a single Celery application instance used across all workers.
Individual worker modules should import `celery_app` from this module
instead of creating their own Celery instances.

Configuration includes:
- Task queues: ingestion, extraction, resolution, graph, scoring, alerts, default
- Task routing: maps each task name to its designated queue
- Celery Beat schedule for periodic tasks:
    - Alert escalation check: every 5 minutes
    - Knowledge graph staleness marking: daily
    - Pending graph operations replay: every 10 minutes
    - Engagement metric tracking: every 15 minutes
- JSON serialization for tasks and results
- Auto-discovery of tasks from workers directory

Requirements traced: 12.1, 12.2
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Task name constants (collected from all worker modules)
# ---------------------------------------------------------------------------

# Extraction tasks
TASK_EXTRACT_ENTITIES = "app.workers.extraction_worker.extract_entities_task"

# Resolution tasks
TASK_RESOLVE_ENTITIES = "app.workers.resolution_worker.resolve_entities_task"

# Graph tasks
TASK_UPDATE_KNOWLEDGE_GRAPH = "app.workers.graph_worker.update_knowledge_graph_task"
TASK_REPLAY_PENDING_OPERATIONS = "app.workers.graph_worker.replay_pending_operations_task"
TASK_MARK_STALE = "app.workers.graph_worker.mark_stale_task"

# Scoring tasks
TASK_SCORE_ENTITY = "app.workers.scoring_worker.score_entity_task"
TASK_RECALCULATE_CASCADE = "app.workers.scoring_worker.recalculate_cascade_task"

# Alert tasks
TASK_CHECK_ESCALATION = "app.workers.alert_worker.check_escalation_task"

# Ingestion tasks (periodic)
TASK_POLL_FEEDS = "app.workers.ingestion_worker.poll_feeds_task"
TASK_TRACK_ENGAGEMENT = "app.workers.ingestion_worker.track_engagement_task"

# ---------------------------------------------------------------------------
# Queue definitions
# ---------------------------------------------------------------------------

QUEUE_DEFAULT = "default"
QUEUE_INGESTION = "ingestion"
QUEUE_EXTRACTION = "extraction"
QUEUE_RESOLUTION = "resolution"
QUEUE_GRAPH = "graph"
QUEUE_SCORING = "scoring"
QUEUE_ALERTS = "alerts"

ALL_QUEUES = [
    QUEUE_DEFAULT,
    QUEUE_INGESTION,
    QUEUE_EXTRACTION,
    QUEUE_RESOLUTION,
    QUEUE_GRAPH,
    QUEUE_SCORING,
    QUEUE_ALERTS,
]

# ---------------------------------------------------------------------------
# Task routing map: task_name -> queue
# ---------------------------------------------------------------------------

TASK_ROUTES: dict[str, dict[str, str]] = {
    # Ingestion queue
    TASK_POLL_FEEDS: {"queue": QUEUE_INGESTION},
    TASK_TRACK_ENGAGEMENT: {"queue": QUEUE_INGESTION},
    # Extraction queue
    TASK_EXTRACT_ENTITIES: {"queue": QUEUE_EXTRACTION},
    # Resolution queue
    TASK_RESOLVE_ENTITIES: {"queue": QUEUE_RESOLUTION},
    # Graph queue
    TASK_UPDATE_KNOWLEDGE_GRAPH: {"queue": QUEUE_GRAPH},
    TASK_REPLAY_PENDING_OPERATIONS: {"queue": QUEUE_GRAPH},
    TASK_MARK_STALE: {"queue": QUEUE_GRAPH},
    # Scoring queue
    TASK_SCORE_ENTITY: {"queue": QUEUE_SCORING},
    TASK_RECALCULATE_CASCADE: {"queue": QUEUE_SCORING},
    # Alerts queue
    TASK_CHECK_ESCALATION: {"queue": QUEUE_ALERTS},
}

# ---------------------------------------------------------------------------
# Celery Beat schedule definitions
# ---------------------------------------------------------------------------

# Schedule intervals in seconds
ESCALATION_CHECK_INTERVAL = 300  # 5 minutes
REPLAY_PENDING_INTERVAL = 600  # 10 minutes
ENGAGEMENT_TRACKING_INTERVAL = 900  # 15 minutes
STALENESS_MARKING_INTERVAL = 86400  # 24 hours (daily)

BEAT_SCHEDULE: dict[str, dict[str, Any]] = {
    "check-alert-escalation-every-5-minutes": {
        "task": TASK_CHECK_ESCALATION,
        "schedule": ESCALATION_CHECK_INTERVAL,
        "options": {"queue": QUEUE_ALERTS},
    },
    "replay-pending-graph-operations-every-10-minutes": {
        "task": TASK_REPLAY_PENDING_OPERATIONS,
        "schedule": REPLAY_PENDING_INTERVAL,
        "options": {"queue": QUEUE_GRAPH},
    },
    "track-engagement-metrics-every-15-minutes": {
        "task": TASK_TRACK_ENGAGEMENT,
        "schedule": ENGAGEMENT_TRACKING_INTERVAL,
        "options": {"queue": QUEUE_INGESTION},
    },
    "mark-stale-knowledge-graph-daily": {
        "task": TASK_MARK_STALE,
        "schedule": STALENESS_MARKING_INTERVAL,
        "options": {"queue": QUEUE_GRAPH},
    },
}

# ---------------------------------------------------------------------------
# Pipeline wiring: event-driven task chain
# ---------------------------------------------------------------------------
# The complete event-driven pipeline flow:
#   ingestion -> extraction -> resolution -> graph -> scoring -> alerts
#
# Each worker dispatches the next step via .delay() or .apply_async():
#   1. Ingestion (poll_feeds_task) -> stores record -> triggers extraction
#   2. Extraction (extract_entities_task) -> triggers resolution
#   3. Resolution (resolve_entities_task) -> triggers graph update
#   4. Graph (update_knowledge_graph_task) -> triggers scoring
#   5. Scoring (score_entity_task) -> triggers alert check if threshold exceeded
#   6. Alerts (check_escalation_task) -> periodic escalation enforcement

PIPELINE_FLOW = {
    "ingestion": TASK_EXTRACT_ENTITIES,
    "extraction": TASK_RESOLVE_ENTITIES,
    "resolution": TASK_UPDATE_KNOWLEDGE_GRAPH,
    "graph": TASK_SCORE_ENTITY,
    "scoring": TASK_CHECK_ESCALATION,
}

# ---------------------------------------------------------------------------
# Celery application factory
# ---------------------------------------------------------------------------


def create_celery_app() -> Any:
    """Create and configure the unified Celery application instance.

    This function creates a single Celery application with all queues,
    task routing, beat schedule, and serialization settings configured.
    It uses the settings from app.core.config for broker and backend URLs.

    Returns:
        Configured Celery instance, or None if celery is not available.
    """
    try:
        from celery import Celery
        from kombu import Queue

        from app.core.config import settings

        app = Celery(
            "sentinel_fusion",
            broker=settings.celery_broker_url,
            backend=settings.celery_result_backend,
        )

        # Define task queues
        task_queues = tuple(
            Queue(queue_name) for queue_name in ALL_QUEUES
        )

        app.conf.update(
            # Serialization
            task_serializer="json",
            accept_content=["json"],
            result_serializer="json",

            # Timezone
            timezone="UTC",
            enable_utc=True,

            # Queue configuration
            task_default_queue=QUEUE_DEFAULT,
            task_queues=task_queues,

            # Task routing
            task_routes=TASK_ROUTES,

            # Celery Beat schedule
            beat_schedule=BEAT_SCHEDULE,

            # Result backend settings
            result_expires=3600,  # Results expire after 1 hour

            # Worker settings
            worker_prefetch_multiplier=1,
            task_acks_late=True,

            # Auto-discover tasks from workers package
            include=[
                "app.workers.extraction_worker",
                "app.workers.resolution_worker",
                "app.workers.graph_worker",
                "app.workers.scoring_worker",
                "app.workers.alert_worker",
            ],
        )

        logger.info(
            "Unified Celery app configured with %d queues, %d task routes, "
            "%d beat schedules",
            len(ALL_QUEUES),
            len(TASK_ROUTES),
            len(BEAT_SCHEDULE),
        )

        return app

    except ImportError as exc:
        logger.warning(
            "Celery or kombu not available - unified celery app not created: %s",
            str(exc),
        )
        return None


# ---------------------------------------------------------------------------
# Module-level Celery app instance (singleton)
# ---------------------------------------------------------------------------

celery_app = create_celery_app()


def get_celery_app() -> Any:
    """Get the unified Celery application instance.

    Returns:
        The singleton Celery app, or None if Celery is not available.
    """
    return celery_app


def get_pipeline_next_task(stage: str) -> str | None:
    """Get the next task in the event-driven pipeline for a given stage.

    Args:
        stage: The current pipeline stage name
            (ingestion, extraction, resolution, graph, scoring).

    Returns:
        The task name for the next stage, or None if at the end of the pipeline.
    """
    return PIPELINE_FLOW.get(stage)
