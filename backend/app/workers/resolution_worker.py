"""Celery task for entity resolution pipeline triggered after extraction.

Implements the resolution pipeline worker that:
- Receives entity mention IDs from the extraction worker
- For each extracted entity mention, calls EntityResolver.resolve()
- Updates canonical_entity_id on the mention
- Records provenance for each resolved mention
- Dispatches downstream tasks (knowledge graph update)

The task is configured with:
- Queue: 'resolution'
- Triggered after extraction completion
- Error handling: logs failures, skips individual mentions

Requirements traced: 6.5, 6.6
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from uuid import UUID

from app.core.config import settings

logger = logging.getLogger(__name__)

# Task configuration constants
TASK_NAME = "app.workers.resolution_worker.resolve_entities_task"
TASK_QUEUE = "resolution"


def _create_celery_app():
    """Create and configure the Celery application for resolution tasks.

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
                TASK_NAME: {"queue": TASK_QUEUE},
            },
            task_default_queue="default",
        )

        return app
    except ImportError:
        logger.warning(
            "Celery not available - resolution worker tasks will not be registered"
        )
        return None


# Create celery app (may be None in testing environments without celery)
celery_app = _create_celery_app()


async def resolve_mention(
    mention_id: str,
    *,
    load_mention,
    resolver,
    update_mention,
    record_provenance_fn,
) -> dict[str, Any]:
    """Resolve a single entity mention with dependencies injected.

    Core business logic function, fully testable without database or
    framework imports.

    Args:
        mention_id: UUID string of the entity mention to resolve.
        load_mention: Async callable(mention_uuid) -> mention or None.
        resolver: EntityResolver instance with async resolve() method.
        update_mention: Async callable(mention, canonical_entity_id) -> None.
        record_provenance_fn: Async callable(canonical_entity_id, mention_id,
            source_record_id, source_type) -> provenance_id.

    Returns:
        Dict with resolution results.
    """
    mention_uuid = UUID(mention_id)

    # Load the mention
    mention = await load_mention(mention_uuid)
    if mention is None:
        logger.error("Entity mention not found: %s", mention_id)
        return {
            "mention_id": mention_id,
            "status": "failed",
            "error": "Mention not found",
        }

    # Skip mentions that already have a canonical entity assigned
    if mention.canonical_entity_id is not None:
        logger.debug(
            "Mention %s already resolved to %s, skipping",
            mention_id,
            str(mention.canonical_entity_id),
        )
        return {
            "mention_id": mention_id,
            "status": "already_resolved",
            "canonical_entity_id": str(mention.canonical_entity_id),
        }

    # Skip low-confidence mentions (they should not be auto-resolved)
    if mention.low_confidence:
        logger.debug(
            "Mention %s is low-confidence, skipping resolution",
            mention_id,
        )
        return {
            "mention_id": mention_id,
            "status": "skipped_low_confidence",
        }

    # Resolve the mention using EntityResolver
    result = await resolver.resolve(mention)

    if result.action.value == "UNRESOLVED":
        logger.warning(
            "Mention %s could not be resolved: %s",
            mention_id,
            result.flag_reason,
        )
        return {
            "mention_id": mention_id,
            "status": "unresolved",
            "flag_reason": result.flag_reason,
        }

    if result.action.value == "FLAGGED_FOR_REVIEW":
        logger.info(
            "Mention %s flagged for analyst review: %s",
            mention_id,
            result.flag_reason,
        )
        return {
            "mention_id": mention_id,
            "status": "flagged_for_review",
            "flag_reason": result.flag_reason,
            "candidate_count": len(result.candidates),
        }

    # For MERGED and CREATED actions, update the mention's canonical_entity_id
    canonical_entity_id = result.canonical_entity_id
    if canonical_entity_id is None:
        logger.error(
            "Resolution returned %s but no canonical_entity_id for mention %s",
            result.action.value,
            mention_id,
        )
        return {
            "mention_id": mention_id,
            "status": "failed",
            "error": "No canonical_entity_id returned",
        }

    # Update the mention to point to the canonical entity
    await update_mention(mention, canonical_entity_id)

    # Record provenance
    provenance_id = await record_provenance_fn(
        canonical_entity_id=canonical_entity_id,
        mention_id=mention_id,
        source_record_id=str(mention.source_record_id),
        source_type=_get_source_type(mention),
    )

    logger.info(
        "Mention %s resolved: action=%s, canonical_entity=%s, provenance=%s",
        mention_id,
        result.action.value,
        canonical_entity_id,
        provenance_id,
    )

    return {
        "mention_id": mention_id,
        "status": result.action.value.lower(),
        "canonical_entity_id": canonical_entity_id,
        "provenance_id": provenance_id,
    }


def _get_source_type(mention) -> str:
    """Determine the source type from a mention's ingested record.

    Args:
        mention: The entity mention object.

    Returns:
        String indicating the source type.
    """
    # If the mention has a source_type attribute directly, use it
    if hasattr(mention, "source_type") and mention.source_type:
        return mention.source_type

    # Default to 'unknown' if we can't determine source type
    return "unknown"


async def _run_resolution_pipeline(
    mention_ids: list[str],
    source_record_id: str | None = None,
) -> dict[str, Any]:
    """Run the full resolution pipeline with real dependencies.

    Wires up database, resolver, and provenance recording.

    Args:
        mention_ids: List of entity mention UUID strings to resolve.
        source_record_id: Optional UUID string of the source record
            (used for provenance if mention doesn't have source info).

    Returns:
        Dict with resolution results for all mentions.
    """
    from sqlalchemy import select

    from app.core.database import get_session_factory
    from app.models.canonical_entity import CanonicalEntity
    from app.models.entity_mention import EntityMention
    from app.models.ingested_record import IngestedRecord
    from app.services.resolution.entity_resolver import EntityResolver
    from app.services.resolution.merge_service import record_provenance

    session_factory = get_session_factory()
    resolver = EntityResolver()

    results = []

    async with session_factory() as db:
        try:
            async def load_mention(mention_uuid: UUID):
                stmt = select(EntityMention).where(
                    EntityMention.mention_id == mention_uuid
                )
                result = await db.execute(stmt)
                return result.scalar_one_or_none()

            async def update_mention(mention, canonical_entity_id: str):
                mention.canonical_entity_id = UUID(canonical_entity_id)
                await db.flush()

            async def record_provenance_fn(
                canonical_entity_id: str,
                mention_id: str,
                source_record_id: str,
                source_type: str,
            ) -> str:
                prov_id = await record_provenance(
                    canonical_entity_id=UUID(canonical_entity_id),
                    mention_id=UUID(mention_id),
                    source_record_id=UUID(source_record_id),
                    source_type=source_type,
                    db=db,
                )
                return prov_id

            # Create a mention-like adapter that the resolver's resolve() can use
            class MentionAdapter:
                """Adapter to make EntityMention work with EntityResolver.resolve()."""

                def __init__(self, mention: EntityMention):
                    self.entity_text = mention.entity_text
                    self.entity_type = mention.entity_type
                    self.confidence = mention.confidence
                    self.span_start = mention.span_start
                    self.span_end = mention.span_end
                    self.source_record_id = mention.source_record_id
                    self.low_confidence = mention.low_confidence
                    self.canonical_entity_id = mention.canonical_entity_id
                    self.attributes = {}
                    # Try to determine source_type from the ingested record
                    self.source_type = None

            for mention_id in mention_ids:
                try:
                    mention_uuid = UUID(mention_id)
                    stmt = select(EntityMention).where(
                        EntityMention.mention_id == mention_uuid
                    )
                    result_row = await db.execute(stmt)
                    mention = result_row.scalar_one_or_none()

                    if mention is None:
                        results.append({
                            "mention_id": mention_id,
                            "status": "failed",
                            "error": "Mention not found",
                        })
                        continue

                    # Skip already resolved or low-confidence mentions
                    if mention.canonical_entity_id is not None:
                        results.append({
                            "mention_id": mention_id,
                            "status": "already_resolved",
                            "canonical_entity_id": str(mention.canonical_entity_id),
                        })
                        continue

                    if mention.low_confidence:
                        results.append({
                            "mention_id": mention_id,
                            "status": "skipped_low_confidence",
                        })
                        continue

                    # Determine source type from the ingested record
                    source_type = "unknown"
                    if mention.source_record_id:
                        record_stmt = select(IngestedRecord.source_type).where(
                            IngestedRecord.record_id == mention.source_record_id
                        )
                        record_result = await db.execute(record_stmt)
                        source_type_row = record_result.scalar_one_or_none()
                        if source_type_row:
                            source_type = source_type_row

                    # Create adapter for resolver
                    adapter = MentionAdapter(mention)
                    adapter.source_type = source_type

                    # Resolve
                    resolution_result = await resolver.resolve(adapter, db)

                    if resolution_result.action.value == "UNRESOLVED":
                        results.append({
                            "mention_id": mention_id,
                            "status": "unresolved",
                            "flag_reason": resolution_result.flag_reason,
                        })
                        continue

                    if resolution_result.action.value == "FLAGGED_FOR_REVIEW":
                        results.append({
                            "mention_id": mention_id,
                            "status": "flagged_for_review",
                            "flag_reason": resolution_result.flag_reason,
                        })
                        continue

                    # MERGED or CREATED - update mention and record provenance
                    canonical_entity_id = resolution_result.canonical_entity_id

                    if resolution_result.action.value == "CREATED":
                        # Create the new canonical entity in the database
                        new_entity = CanonicalEntity(
                            entity_id=UUID(canonical_entity_id),
                            entity_type=mention.entity_type,
                            primary_name=mention.entity_text,
                            aliases=[],
                            attributes={},
                            embedding_vector=resolution_result.embedding_vector
                            if resolution_result.embedding_vector
                            else None,
                            source_count=1,
                            scoring_status="pending",
                        )
                        db.add(new_entity)
                        await db.flush()

                    # Update the mention's canonical_entity_id
                    mention.canonical_entity_id = UUID(canonical_entity_id)
                    await db.flush()

                    # Record provenance
                    prov_id = await record_provenance(
                        canonical_entity_id=UUID(canonical_entity_id),
                        mention_id=UUID(mention_id),
                        source_record_id=mention.source_record_id,
                        source_type=source_type,
                        db=db,
                    )

                    results.append({
                        "mention_id": mention_id,
                        "status": resolution_result.action.value.lower(),
                        "canonical_entity_id": canonical_entity_id,
                        "provenance_id": prov_id,
                    })

                except Exception as exc:
                    logger.error(
                        "Failed to resolve mention %s: %s",
                        mention_id,
                        str(exc),
                        exc_info=True,
                    )
                    results.append({
                        "mention_id": mention_id,
                        "status": "failed",
                        "error": str(exc),
                    })

            # Commit all changes
            await db.commit()

        except Exception as exc:
            await db.rollback()
            logger.error(
                "Resolution pipeline failed: %s", str(exc), exc_info=True
            )
            raise

    return {
        "source_record_id": source_record_id,
        "mention_count": len(mention_ids),
        "results": results,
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


def _resolve_entities_task_impl(
    mention_ids: list[str],
    source_record_id: str | None = None,
) -> dict[str, Any]:
    """Implementation of the resolve_entities Celery task.

    Separated from the Celery decorator to enable testing without
    the Celery runtime.

    Args:
        mention_ids: List of entity mention UUID strings to resolve.
        source_record_id: Optional UUID string of the originating record.

    Returns:
        Dict with resolution results.
    """
    try:
        result = _run_async(
            _run_resolution_pipeline(mention_ids, source_record_id)
        )
        return result
    except Exception as exc:
        logger.error(
            "Resolution task failed for record %s: %s",
            source_record_id,
            str(exc),
            exc_info=True,
        )
        return {
            "source_record_id": source_record_id,
            "mention_count": len(mention_ids),
            "status": "failed",
            "error": str(exc),
            "results": [],
        }


# Register the Celery task if celery is available
resolve_entities_task = None

if celery_app is not None:

    @celery_app.task(
        name=TASK_NAME,
        bind=True,
        queue=TASK_QUEUE,
        max_retries=0,
        acks_late=True,
    )
    def _celery_resolve_entities_task(
        self,
        mention_ids: list[str],
        source_record_id: str | None = None,
    ) -> dict:
        """Celery task wrapper for entity resolution.

        Triggered after extraction completion. Resolves all entity mentions
        extracted from a record.

        Args:
            mention_ids: List of entity mention UUID strings to resolve.
            source_record_id: Optional UUID string of the originating record.

        Returns:
            Dict with resolution results.
        """
        return _resolve_entities_task_impl(mention_ids, source_record_id)

    resolve_entities_task = _celery_resolve_entities_task
