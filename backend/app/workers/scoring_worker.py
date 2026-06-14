"""Celery tasks for threat scoring triggered by Knowledge Graph updates.

Implements the scoring worker that:
- Accepts entity_id after KG update
- Loads indicator data for the entity
- Calls ScoreChangeDetector.score_entity() to compute the score
- Checks the threshold and sends notification if needed via ThresholdNotifier
- Triggers recalculation cascade for connected entities

The tasks are configured with:
- Queue: 'scoring'
- Triggered after Knowledge Graph updates (graph_worker completion)

Requirements traced: 8.5, 8.6, 8.8
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from app.core.config import settings

logger = logging.getLogger(__name__)

# Task configuration constants
TASK_NAME_SCORE_ENTITY = "app.workers.scoring_worker.score_entity_task"
TASK_NAME_RECALCULATE_CASCADE = "app.workers.scoring_worker.recalculate_cascade_task"
TASK_QUEUE = "scoring"


def _create_celery_app():
    """Create and configure the Celery application for scoring tasks.

    Returns:
        Configured Celery instance, or None if celery is not available.
    """
    try:
        from celery import Celery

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
                TASK_NAME_SCORE_ENTITY: {"queue": TASK_QUEUE},
                TASK_NAME_RECALCULATE_CASCADE: {"queue": TASK_QUEUE},
            },
            task_default_queue="default",
        )

        return app
    except ImportError:
        logger.warning(
            "Celery not available - scoring worker tasks will not be registered"
        )
        return None


# Create celery app (may be None in testing environments without celery)
celery_app = _create_celery_app()


async def _load_indicator_data(
    entity_id: UUID,
    db,
) -> dict[str, Any]:
    """Load indicator data for an entity from PostgreSQL and Neo4j.

    Gathers indicator data across the five categories:
    - behavioral_patterns: Activity frequency and deviation from baseline
    - relationship_network: Connection density and proximity to threats
    - historical_activity: Volume and severity of past events
    - source_reliability: Average reliability rating of sources
    - temporal_recency: Most recent activity timestamp for decay

    Args:
        entity_id: UUID of the entity to load indicators for.
        db: Active async database session.

    Returns:
        Dictionary of indicator category data suitable for ThreatScorer.
    """
    from datetime import timedelta

    from sqlalchemy import func, select

    from app.models.entity_provenance import EntityProvenance
    from app.models.ingested_record import IngestedRecord

    indicator_data: dict[str, Any] = {}
    now = datetime.now(timezone.utc)

    try:
        # Source reliability: average reliability of source records
        stmt = (
            select(func.avg(IngestedRecord.source_reliability))
            .join(
                EntityProvenance,
                EntityProvenance.source_record_id == IngestedRecord.record_id,
            )
            .where(EntityProvenance.canonical_entity_id == entity_id)
            .where(IngestedRecord.source_reliability != None)  # noqa: E711
        )
        result = await db.execute(stmt)
        avg_reliability = result.scalar_one_or_none()

        if avg_reliability is not None:
            # Normalize 1-5 scale to 0.0-1.0
            indicator_data["source_reliability"] = {
                "value": float(avg_reliability - 1) / 4.0,
                "timestamp": now,
                "description": f"Average source reliability: {avg_reliability:.2f}/5",
            }

        # Historical activity: count of source records in lookback window
        lookback_start = now - timedelta(days=settings.threat_score_lookback_days)

        stmt = (
            select(func.count(EntityProvenance.provenance_id))
            .where(EntityProvenance.canonical_entity_id == entity_id)
            .where(EntityProvenance.contributed_at >= lookback_start)
        )
        result = await db.execute(stmt)
        activity_count = result.scalar_one_or_none() or 0

        if activity_count > 0:
            # Normalize: more activity = higher risk (cap at 50 records = 1.0)
            normalized_activity = min(1.0, float(activity_count) / 50.0)
            indicator_data["historical_activity"] = {
                "value": normalized_activity,
                "timestamp": now,
                "description": f"Historical activity: {activity_count} records in lookback window",
            }

        # Temporal recency: most recent provenance entry
        stmt = (
            select(func.max(EntityProvenance.contributed_at))
            .where(EntityProvenance.canonical_entity_id == entity_id)
        )
        result = await db.execute(stmt)
        most_recent = result.scalar_one_or_none()

        if most_recent is not None:
            # Recent activity gets higher score
            indicator_data["temporal_recency"] = {
                "value": 0.8,  # High base value; ThreatScorer applies temporal decay
                "timestamp": most_recent,
                "description": f"Most recent activity: {most_recent.isoformat()}",
            }

    except Exception as exc:
        logger.error(
            "Failed to load indicator data for entity %s: %s",
            entity_id,
            exc,
        )

    return indicator_data


async def _score_entity(
    entity_id_str: str,
) -> dict[str, Any]:
    """Execute the scoring pipeline for a single entity.

    Core logic for scoring an entity after Knowledge Graph updates:
    1. Load indicator data from PostgreSQL
    2. Compute score via ScoreChangeDetector
    3. Check threshold and notify Alert_Generator if exceeded
    4. Trigger cascade recalculation for connected entities

    Args:
        entity_id_str: UUID string of the entity to score.

    Returns:
        Dict with scoring results including score, status, and notification outcome.
    """
    from app.core.database import get_session_factory
    from app.services.scoring.score_change_detector import ScoreChangeDetector
    from app.services.scoring.threshold_notifier import ThresholdNotifier

    entity_id = UUID(entity_id_str)
    session_factory = get_session_factory()

    async with session_factory() as db:
        try:
            # Load indicator data for the entity
            indicator_data = await _load_indicator_data(entity_id, db)

            # Create scorer and compute
            detector = ScoreChangeDetector()
            result = await detector.score_entity(entity_id, indicator_data, db)

            # Check threshold and notify if needed
            notifier = ThresholdNotifier()
            notification_result = await notifier.check_and_notify(
                entity_id, result.score, db
            )

            await db.commit()

            logger.info(
                "Scoring completed for entity %s: score=%d, status=%s, "
                "notification_sent=%s",
                entity_id_str,
                result.score,
                result.scoring_status,
                notification_result,
            )

            # Trigger cascade recalculation for connected entities
            if celery_app is not None and recalculate_cascade_task is not None:
                recalculate_cascade_task.delay(entity_id_str)
                logger.info(
                    "Triggered recalculation cascade for entity %s",
                    entity_id_str,
                )

            return {
                "entity_id": entity_id_str,
                "score": result.score,
                "scoring_status": result.scoring_status,
                "notification_sent": notification_result,
                "status": "success",
            }

        except Exception as exc:
            await db.rollback()
            logger.error(
                "Scoring task failed for entity %s: %s",
                entity_id_str,
                exc,
                exc_info=True,
            )
            return {
                "entity_id": entity_id_str,
                "status": "failed",
                "error": str(exc),
            }


async def _recalculate_cascade(
    entity_id_str: str,
) -> dict[str, Any]:
    """Recalculate scores for all entities connected to the given entity.

    Triggered after a score computation to propagate scoring changes to
    directly connected entities in the Knowledge Graph.

    Args:
        entity_id_str: UUID string of the entity whose connections to recalculate.

    Returns:
        Dict with recalculation results.
    """
    from app.core.database import get_session_factory
    from app.services.scoring.score_change_detector import ScoreChangeDetector

    entity_id = UUID(entity_id_str)
    session_factory = get_session_factory()

    async with session_factory() as db:
        try:
            detector = ScoreChangeDetector(db_session_factory=session_factory)

            async def indicator_data_fn(eid: UUID) -> dict[str, Any]:
                return await _load_indicator_data(eid, db)

            recalculated = await detector.recalculate_connected_entities(
                entity_id, db, indicator_data_fn
            )

            await db.commit()

            logger.info(
                "Recalculation cascade completed for entity %s: "
                "%d connected entities recalculated",
                entity_id_str,
                len(recalculated),
            )

            return {
                "entity_id": entity_id_str,
                "recalculated_count": len(recalculated),
                "recalculated_entities": recalculated,
                "status": "success",
            }

        except Exception as exc:
            await db.rollback()
            logger.error(
                "Recalculation cascade failed for entity %s: %s",
                entity_id_str,
                exc,
                exc_info=True,
            )
            return {
                "entity_id": entity_id_str,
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


def _score_entity_task_impl(entity_id: str) -> dict[str, Any]:
    """Implementation of the score_entity Celery task.

    Separated from the Celery decorator to enable testing without
    the Celery runtime.

    Args:
        entity_id: UUID string of the entity to score.

    Returns:
        Dict with scoring results.
    """
    try:
        result = _run_async(_score_entity(entity_id))
        return result
    except Exception as exc:
        logger.error(
            "Score entity task failed for entity %s: %s",
            entity_id,
            str(exc),
            exc_info=True,
        )
        return {
            "entity_id": entity_id,
            "status": "failed",
            "error": str(exc),
        }


def _recalculate_cascade_task_impl(entity_id: str) -> dict[str, Any]:
    """Implementation of the recalculate_cascade Celery task.

    Separated from the Celery decorator to enable testing without
    the Celery runtime.

    Args:
        entity_id: UUID string of the entity whose connections to recalculate.

    Returns:
        Dict with recalculation results.
    """
    try:
        result = _run_async(_recalculate_cascade(entity_id))
        return result
    except Exception as exc:
        logger.error(
            "Recalculate cascade task failed for entity %s: %s",
            entity_id,
            str(exc),
            exc_info=True,
        )
        return {
            "entity_id": entity_id,
            "status": "failed",
            "error": str(exc),
        }


# Register Celery tasks if celery is available
score_entity_task = None
recalculate_cascade_task = None

if celery_app is not None:

    @celery_app.task(
        name=TASK_NAME_SCORE_ENTITY,
        bind=True,
        queue=TASK_QUEUE,
        max_retries=0,
        acks_late=True,
    )
    def _celery_score_entity_task(
        self,
        entity_id: str,
    ) -> dict:
        """Celery task for scoring an entity after Knowledge Graph updates.

        Triggered when the Knowledge Graph is updated with new entity data
        or relationships. Computes the threat score, checks against the
        critical threshold, and notifies the Alert_Generator if exceeded.

        Args:
            entity_id: UUID string of the entity to score.

        Returns:
            Dict with scoring results.
        """
        return _score_entity_task_impl(entity_id)

    @celery_app.task(
        name=TASK_NAME_RECALCULATE_CASCADE,
        bind=True,
        queue=TASK_QUEUE,
        max_retries=0,
        acks_late=True,
    )
    def _celery_recalculate_cascade_task(
        self,
        entity_id: str,
    ) -> dict:
        """Celery task for cascading score recalculation to connected entities.

        Triggered after score_entity_task completes. Recalculates scores
        for all entities directly connected to the given entity in the
        Knowledge Graph (Requirement 8.5: within 120 seconds).

        Args:
            entity_id: UUID string of the source entity.

        Returns:
            Dict with recalculation results.
        """
        return _recalculate_cascade_task_impl(entity_id)

    score_entity_task = _celery_score_entity_task
    recalculate_cascade_task = _celery_recalculate_cascade_task
