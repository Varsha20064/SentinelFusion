"""Celery tasks for alert escalation checking.

Implements a Celery Beat scheduled task that periodically checks for
unacknowledged alerts that need escalation.

The task runs every 5 minutes on the 'alerts' queue.

Requirements traced: 10.5
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.core.config import settings

logger = logging.getLogger(__name__)

# Task configuration constants
TASK_NAME_CHECK_ESCALATION = "app.workers.alert_worker.check_escalation_task"
TASK_QUEUE = "alerts"

# Celery Beat schedule interval (every 5 minutes)
ESCALATION_CHECK_INTERVAL_SECONDS = 300


def _create_celery_app():
    """Create and configure the Celery application for alert tasks.

    Returns:
        Configured Celery instance, or None if celery is not available.
    """
    try:
        from celery import Celery
        from celery.schedules import crontab

        app = Celery(
            "sentinel_fusion",
            broker=settings.celery_broker_url,
            backend=settings.celery_result_backend,
        )

        app.conf.update(
            task_serializer="json",
            accept_content=["json"],
            result_serializer="json",
            timezone="UTC",
            enable_utc=True,
            task_routes={
                TASK_NAME_CHECK_ESCALATION: {"queue": TASK_QUEUE},
            },
            task_default_queue="default",
            beat_schedule={
                "check-alert-escalation-every-5-minutes": {
                    "task": TASK_NAME_CHECK_ESCALATION,
                    "schedule": ESCALATION_CHECK_INTERVAL_SECONDS,
                    "options": {"queue": TASK_QUEUE},
                },
            },
        )

        return app
    except ImportError:
        logger.warning(
            "Celery not available - alert worker tasks will not be registered"
        )
        return None


# Create celery app (may be None in testing environments without celery)
celery_app = _create_celery_app()


async def _check_escalation() -> dict[str, Any]:
    """Execute the alert escalation check.

    Creates an AlertEscalator and runs check_and_escalate against
    the database to find and escalate overdue alerts.

    Returns:
        Dict with escalation results including count of escalated alerts.
    """
    from app.core.database import get_session_factory
    from app.services.alerts.alert_escalation import AlertEscalator

    session_factory = get_session_factory()

    async with session_factory() as db:
        try:
            escalator = AlertEscalator(
                escalation_period_minutes=getattr(
                    settings,
                    "alert_escalation_period_minutes",
                    30,
                ),
            )

            escalated_count = await escalator.check_and_escalate(db)
            await db.commit()

            logger.info(
                "Alert escalation check completed: %d alerts escalated",
                escalated_count,
            )

            return {
                "status": "success",
                "escalated_count": escalated_count,
            }

        except Exception as exc:
            await db.rollback()
            logger.error(
                "Alert escalation check failed: %s",
                exc,
                exc_info=True,
            )
            return {
                "status": "failed",
                "error": str(exc),
            }


def _run_async(coro):
    """Run an async coroutine in a new event loop for Celery tasks.

    Args:
        coro: The coroutine to execute.

    Returns:
        The result of the coroutine.
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _check_escalation_task_impl() -> dict[str, Any]:
    """Implementation of the check_escalation Celery task.

    Separated from the Celery decorator to enable testing without
    the Celery runtime.

    Returns:
        Dict with escalation check results.
    """
    try:
        result = _run_async(_check_escalation())
        return result
    except Exception as exc:
        logger.error(
            "Check escalation task failed: %s",
            str(exc),
            exc_info=True,
        )
        return {
            "status": "failed",
            "error": str(exc),
        }


# Register Celery tasks if celery is available
check_escalation_task = None

if celery_app is not None:

    @celery_app.task(
        name=TASK_NAME_CHECK_ESCALATION,
        bind=True,
        queue=TASK_QUEUE,
        max_retries=0,
        acks_late=True,
    )
    def _celery_check_escalation_task(self) -> dict:
        """Celery Beat task for periodic alert escalation checking.

        Runs every 5 minutes to check for unacknowledged alerts that
        have exceeded the escalation period (default 30 minutes).
        Increases severity by one level and marks as escalated.

        Returns:
            Dict with escalation check results.

        Requirements traced: 10.5
        """
        return _check_escalation_task_impl()

    check_escalation_task = _celery_check_escalation_task
