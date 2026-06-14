"""Celery worker tasks for SentinelFusion async processing.

Provides a unified Celery application instance and task modules for:
- celery_app: Unified Celery configuration with all queues and routing
- extraction_worker: Entity extraction from ingested records
- resolution_worker: Entity resolution pipeline triggered after extraction
- graph_worker: Knowledge graph updates triggered after entity resolution
- scoring_worker: Threat scoring triggered by Knowledge Graph updates
- alert_worker: Alert escalation checking (Celery Beat scheduled)

The unified celery_app module should be used as the single entry point
for Celery workers. Individual worker modules define their task functions
but should import the app from celery_app rather than creating their own
instances.

Usage:
    # Starting a worker with all queues:
    # celery -A app.workers.celery_app.celery_app worker --loglevel=info

    # Starting Celery Beat scheduler:
    # celery -A app.workers.celery_app.celery_app beat --loglevel=info
"""

from app.workers.celery_app import (
    ALL_QUEUES,
    BEAT_SCHEDULE,
    PIPELINE_FLOW,
    TASK_ROUTES,
    celery_app,
    get_celery_app,
    get_pipeline_next_task,
)

__all__ = [
    "celery_app",
    "get_celery_app",
    "get_pipeline_next_task",
    "ALL_QUEUES",
    "BEAT_SCHEDULE",
    "PIPELINE_FLOW",
    "TASK_ROUTES",
]
