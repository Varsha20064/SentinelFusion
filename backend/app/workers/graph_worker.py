"""Celery tasks for Knowledge Graph operations triggered after entity resolution.

Implements graph update workers that:
- Accept canonical_entity_id and optional relationship data after resolution
- Call KnowledgeGraphBuilder.upsert_entity_node() for resolved entities
- Create or reinforce relationships based on co-occurrence data
- Persist failed Neo4j operations to a durable PostgreSQL queue
- Replay pending operations when Neo4j recovers
- Periodically mark stale nodes and edges

The tasks are configured with:
- Queue: 'graph'
- Triggered after entity resolution completion
- Durable queue in pending_graph_operations PostgreSQL table
- Celery Beat for periodic staleness marking and queue replay

Requirements traced: 7.6, 7.7
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from app.core.config import settings

logger = logging.getLogger(__name__)

# Task configuration constants
TASK_NAME_UPDATE = "app.workers.graph_worker.update_knowledge_graph_task"
TASK_NAME_REPLAY = "app.workers.graph_worker.replay_pending_operations_task"
TASK_NAME_MARK_STALE = "app.workers.graph_worker.mark_stale_task"
TASK_QUEUE = "graph"

# Maximum pending operations to replay per run
MAX_REPLAY_BATCH_SIZE = 100


def _create_celery_app():
    """Create and configure the Celery application for graph tasks.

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
                TASK_NAME_UPDATE: {"queue": TASK_QUEUE},
                TASK_NAME_REPLAY: {"queue": TASK_QUEUE},
                TASK_NAME_MARK_STALE: {"queue": TASK_QUEUE},
            },
            task_default_queue="default",
        )

        return app
    except ImportError:
        logger.warning(
            "Celery not available - graph worker tasks will not be registered"
        )
        return None


# Create celery app (may be None in testing environments without celery)
celery_app = _create_celery_app()


async def _update_knowledge_graph(
    canonical_entity_id: str,
    relationships: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute the knowledge graph update for a resolved entity.

    Core logic for updating the knowledge graph after entity resolution.
    Loads the canonical entity from PostgreSQL and calls the
    KnowledgeGraphBuilder to upsert the node in Neo4j. If co-occurrence
    relationships are provided, creates or reinforces them.

    Args:
        canonical_entity_id: UUID string of the canonical entity to upsert.
        relationships: Optional list of relationship dicts, each containing:
            - target_entity_id: UUID string of the target entity
            - relationship_type: One of the supported relationship types
            - confidence: Float between 0.0 and 1.0
            - source_reference: Identifier of the originating document
            - reinforce: Boolean, if True reinforce existing edge

    Returns:
        Dict with operation results including status and details.
    """
    from sqlalchemy import select

    from app.core.database import get_session_factory
    from app.models.canonical_entity import CanonicalEntity
    from app.services.graph.knowledge_graph_builder import KnowledgeGraphBuilder

    session_factory = get_session_factory()

    async with session_factory() as db:
        try:
            # Load the canonical entity from PostgreSQL
            entity_uuid = UUID(canonical_entity_id)
            stmt = select(CanonicalEntity).where(
                CanonicalEntity.entity_id == entity_uuid
            )
            result = await db.execute(stmt)
            entity = result.scalar_one_or_none()

            if entity is None:
                logger.error(
                    "Canonical entity not found for graph update: %s",
                    canonical_entity_id,
                )
                return {
                    "canonical_entity_id": canonical_entity_id,
                    "status": "failed",
                    "error": "Canonical entity not found",
                }

            # Create KnowledgeGraphBuilder with session factory for durable queue
            builder = KnowledgeGraphBuilder(db_session_factory=session_factory)

            # Upsert the entity node in Neo4j
            await builder.upsert_entity_node(entity)

            # Process relationships if provided
            relationship_results = []
            if relationships:
                for rel in relationships:
                    try:
                        target_entity_id = rel.get("target_entity_id")
                        relationship_type = rel.get("relationship_type")
                        confidence = rel.get("confidence", 0.5)
                        source_reference = rel.get("source_reference", "")
                        reinforce = rel.get("reinforce", False)

                        if not target_entity_id or not relationship_type:
                            relationship_results.append({
                                "target_entity_id": target_entity_id,
                                "status": "skipped",
                                "error": "Missing target_entity_id or relationship_type",
                            })
                            continue

                        if reinforce:
                            await builder.reinforce_relationship(
                                source_entity_id=canonical_entity_id,
                                target_entity_id=target_entity_id,
                                relationship_type=relationship_type,
                                source_reference=source_reference,
                            )
                        else:
                            await builder.create_relationship(
                                source_entity_id=canonical_entity_id,
                                target_entity_id=target_entity_id,
                                relationship_type=relationship_type,
                                confidence=confidence,
                                source_reference=source_reference,
                            )

                        relationship_results.append({
                            "target_entity_id": target_entity_id,
                            "relationship_type": relationship_type,
                            "action": "reinforced" if reinforce else "created",
                            "status": "success",
                        })

                    except Exception as rel_exc:
                        logger.error(
                            "Failed to process relationship for entity %s -> %s: %s",
                            canonical_entity_id,
                            rel.get("target_entity_id"),
                            str(rel_exc),
                        )
                        relationship_results.append({
                            "target_entity_id": rel.get("target_entity_id"),
                            "status": "failed",
                            "error": str(rel_exc),
                        })

            logger.info(
                "Knowledge graph update completed for entity %s: "
                "%d relationships processed",
                canonical_entity_id,
                len(relationship_results),
            )

            return {
                "canonical_entity_id": canonical_entity_id,
                "status": "success",
                "relationships_processed": len(relationship_results),
                "relationship_results": relationship_results,
            }

        except Exception as exc:
            logger.error(
                "Knowledge graph update failed for entity %s: %s",
                canonical_entity_id,
                str(exc),
                exc_info=True,
            )
            return {
                "canonical_entity_id": canonical_entity_id,
                "status": "failed",
                "error": str(exc),
            }


async def _replay_pending_operations() -> dict[str, Any]:
    """Replay failed Neo4j operations from the PostgreSQL durable queue.

    Reads pending operations from the pending_graph_operations table,
    attempts to re-execute them against Neo4j, and marks successful
    replays as completed. Operations that fail again remain in the queue
    for the next replay cycle.

    Returns:
        Dict with replay results including counts of successful/failed replays.
    """
    from sqlalchemy import text as sa_text

    from app.core.database import get_session_factory

    session_factory = get_session_factory()

    try:
        from app.core.neo4j_client import execute_write_query
    except ImportError:
        logger.error("Neo4j client not available for replay")
        return {
            "status": "failed",
            "error": "Neo4j client not available",
            "replayed": 0,
            "failed": 0,
        }

    replayed_count = 0
    failed_count = 0
    errors = []

    async with session_factory() as db:
        try:
            # Fetch pending operations ordered by creation time (oldest first)
            select_query = sa_text("""
                SELECT operation_id, entity_id, operation_type, cypher_query,
                       parameters, error_reason, created_at
                FROM pending_graph_operations
                WHERE status = 'pending'
                ORDER BY created_at ASC
                LIMIT :batch_size
            """)

            result = await db.execute(
                select_query, {"batch_size": MAX_REPLAY_BATCH_SIZE}
            )
            pending_ops = result.fetchall()

            if not pending_ops:
                logger.info("No pending graph operations to replay")
                return {
                    "status": "success",
                    "message": "No pending operations",
                    "replayed": 0,
                    "failed": 0,
                }

            logger.info(
                "Found %d pending graph operations to replay", len(pending_ops)
            )

            for op_row in pending_ops:
                operation_id = op_row[0]
                entity_id = op_row[1]
                cypher_query = op_row[3]
                parameters_json = op_row[4]

                try:
                    # Parse parameters from JSON
                    params = json.loads(parameters_json) if parameters_json else {}

                    # Execute the Cypher query against Neo4j
                    await execute_write_query(cypher_query, params)

                    # Mark as completed
                    update_query = sa_text("""
                        UPDATE pending_graph_operations
                        SET status = 'completed',
                            completed_at = :completed_at
                        WHERE operation_id = :operation_id
                    """)
                    await db.execute(
                        update_query,
                        {
                            "operation_id": str(operation_id),
                            "completed_at": datetime.now(timezone.utc),
                        },
                    )

                    replayed_count += 1
                    logger.info(
                        "Successfully replayed operation %s for entity %s",
                        operation_id,
                        entity_id,
                    )

                except Exception as replay_exc:
                    failed_count += 1
                    error_msg = str(replay_exc)
                    errors.append({
                        "operation_id": str(operation_id),
                        "entity_id": str(entity_id),
                        "error": error_msg,
                    })

                    # Update retry count and error reason
                    retry_query = sa_text("""
                        UPDATE pending_graph_operations
                        SET retry_count = COALESCE(retry_count, 0) + 1,
                            error_reason = :error_reason,
                            last_retry_at = :last_retry_at
                        WHERE operation_id = :operation_id
                    """)
                    await db.execute(
                        retry_query,
                        {
                            "operation_id": str(operation_id),
                            "error_reason": error_msg,
                            "last_retry_at": datetime.now(timezone.utc),
                        },
                    )

                    logger.warning(
                        "Failed to replay operation %s for entity %s: %s",
                        operation_id,
                        entity_id,
                        error_msg,
                    )

            await db.commit()

        except Exception as exc:
            await db.rollback()
            logger.error(
                "Replay pending operations failed: %s", str(exc), exc_info=True
            )
            return {
                "status": "failed",
                "error": str(exc),
                "replayed": replayed_count,
                "failed": failed_count,
            }

    logger.info(
        "Replay completed: %d successful, %d failed", replayed_count, failed_count
    )

    return {
        "status": "success",
        "replayed": replayed_count,
        "failed": failed_count,
        "errors": errors if errors else None,
    }


async def _mark_stale_entities(
    staleness_threshold_days: int | None = None,
) -> dict[str, Any]:
    """Mark stale nodes and edges in the knowledge graph.

    Delegates to KnowledgeGraphBuilder.mark_stale() with the configured
    or provided staleness threshold.

    Args:
        staleness_threshold_days: Optional override for the staleness
            threshold in days. If None, uses the configured default.

    Returns:
        Dict with the count of items marked stale.
    """
    from app.services.graph.knowledge_graph_builder import KnowledgeGraphBuilder

    threshold = staleness_threshold_days or settings.knowledge_graph_staleness_days

    builder = KnowledgeGraphBuilder()

    try:
        stale_count = await builder.mark_stale(staleness_threshold_days=threshold)

        logger.info(
            "Staleness marking completed: %d items marked stale (threshold: %d days)",
            stale_count,
            threshold,
        )

        return {
            "status": "success",
            "stale_count": stale_count,
            "threshold_days": threshold,
        }
    except Exception as exc:
        logger.error(
            "Mark stale task failed: %s", str(exc), exc_info=True
        )
        return {
            "status": "failed",
            "error": str(exc),
            "threshold_days": threshold,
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


def _update_knowledge_graph_task_impl(
    canonical_entity_id: str,
    relationships: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Implementation of the update_knowledge_graph Celery task.

    Separated from the Celery decorator to enable testing without
    the Celery runtime.

    Args:
        canonical_entity_id: UUID string of the canonical entity.
        relationships: Optional list of relationship dicts with
            target_entity_id, relationship_type, confidence,
            source_reference, and reinforce flag.

    Returns:
        Dict with operation results.
    """
    try:
        result = _run_async(
            _update_knowledge_graph(canonical_entity_id, relationships)
        )
        return result
    except Exception as exc:
        logger.error(
            "Update knowledge graph task failed for entity %s: %s",
            canonical_entity_id,
            str(exc),
            exc_info=True,
        )
        return {
            "canonical_entity_id": canonical_entity_id,
            "status": "failed",
            "error": str(exc),
        }


def _replay_pending_operations_task_impl() -> dict[str, Any]:
    """Implementation of the replay_pending_operations Celery task.

    Separated from the Celery decorator to enable testing without
    the Celery runtime.

    Returns:
        Dict with replay results.
    """
    try:
        result = _run_async(_replay_pending_operations())
        return result
    except Exception as exc:
        logger.error(
            "Replay pending operations task failed: %s",
            str(exc),
            exc_info=True,
        )
        return {
            "status": "failed",
            "error": str(exc),
            "replayed": 0,
            "failed": 0,
        }


def _mark_stale_task_impl(
    staleness_threshold_days: int | None = None,
) -> dict[str, Any]:
    """Implementation of the mark_stale Celery task.

    Separated from the Celery decorator to enable testing without
    the Celery runtime.

    Args:
        staleness_threshold_days: Optional override for staleness threshold.

    Returns:
        Dict with staleness marking results.
    """
    try:
        result = _run_async(_mark_stale_entities(staleness_threshold_days))
        return result
    except Exception as exc:
        logger.error(
            "Mark stale task failed: %s", str(exc), exc_info=True
        )
        return {
            "status": "failed",
            "error": str(exc),
        }


# Register Celery tasks if celery is available
update_knowledge_graph_task = None
replay_pending_operations_task = None
mark_stale_task = None

if celery_app is not None:

    @celery_app.task(
        name=TASK_NAME_UPDATE,
        bind=True,
        queue=TASK_QUEUE,
        max_retries=0,
        acks_late=True,
    )
    def _celery_update_knowledge_graph_task(
        self,
        canonical_entity_id: str,
        relationships: list[dict[str, Any]] | None = None,
    ) -> dict:
        """Celery task for updating the knowledge graph after entity resolution.

        Triggered when entity resolution completes for a canonical entity.
        Upserts the entity node in Neo4j and processes any co-occurrence
        relationships.

        Args:
            canonical_entity_id: UUID string of the canonical entity.
            relationships: Optional list of relationship dicts.

        Returns:
            Dict with operation results.
        """
        return _update_knowledge_graph_task_impl(canonical_entity_id, relationships)

    @celery_app.task(
        name=TASK_NAME_REPLAY,
        bind=True,
        queue=TASK_QUEUE,
        max_retries=0,
        acks_late=True,
    )
    def _celery_replay_pending_operations_task(self) -> dict:
        """Celery task for replaying failed Neo4j operations.

        Scheduled periodically via Celery Beat to attempt re-execution
        of operations that previously failed due to Neo4j unavailability.
        Reads from the pending_graph_operations PostgreSQL table.

        Returns:
            Dict with replay results.
        """
        return _replay_pending_operations_task_impl()

    @celery_app.task(
        name=TASK_NAME_MARK_STALE,
        bind=True,
        queue=TASK_QUEUE,
        max_retries=0,
        acks_late=True,
    )
    def _celery_mark_stale_task(
        self,
        staleness_threshold_days: int | None = None,
    ) -> dict:
        """Celery task for periodic staleness marking.

        Scheduled via Celery Beat (e.g., daily) to mark entity nodes
        and relationship edges as stale when they haven't received
        new evidence within the configured threshold period.

        Args:
            staleness_threshold_days: Optional override for staleness threshold.

        Returns:
            Dict with staleness marking results.
        """
        return _mark_stale_task_impl(staleness_threshold_days)

    update_knowledge_graph_task = _celery_update_knowledge_graph_task
    replay_pending_operations_task = _celery_replay_pending_operations_task
    mark_stale_task = _celery_mark_stale_task
