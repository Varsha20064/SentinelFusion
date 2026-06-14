"""Celery task for entity extraction from ingested records.

Implements the extraction pipeline worker that:
- Loads an ingested record from PostgreSQL
- Validates text length (≤50,000 chars for SLA compliance)
- Runs SpaCy NER entity extraction via EntityExtractor
- Detects co-occurrence relationships via CoOccurrenceDetector
- Stores extracted entities in PostgreSQL
- Updates record processing_status to 'completed' or 'failed'

The task is configured with:
- Queue: 'extraction'
- Soft time limit: 30 seconds (for records ≤50,000 chars)
- Error handling: logs failures with record reference, skips and continues

Requirements traced: 5.6, 5.7, 5.8
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Protocol
from uuid import UUID

from app.core.config import settings

logger = logging.getLogger(__name__)

# Maximum text length for SLA guarantee (30 seconds)
MAX_TEXT_LENGTH_FOR_SLA = 50_000

# Task configuration constants
TASK_NAME = "app.workers.extraction_worker.extract_entities_task"
TASK_QUEUE = "extraction"
TASK_SOFT_TIME_LIMIT = 30  # seconds


class RecordLike(Protocol):
    """Protocol for ingested record objects."""

    record_id: Any
    body_text: str | None
    processing_status: str | None


def _create_celery_app():
    """Create and configure the Celery application.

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
        logger.warning("Celery not available - extraction worker tasks will not be registered")
        return None


# Create celery app (may be None in testing environments without celery)
celery_app = _create_celery_app()


async def process_record_with_deps(
    source_record_id: str,
    *,
    load_record,
    extractor,
    detector,
    store_entities,
    update_status,
) -> dict[str, Any]:
    """Process a single ingested record with all dependencies injected.

    This is the core business logic function, fully testable without any
    database or framework imports.

    Args:
        source_record_id: UUID string of the record to process.
        load_record: Async callable(record_uuid) -> record or None
        extractor: Object with async extract(text, uuid) -> result with .entities
        detector: Object with detect_cooccurrences(text=, entities=) -> list
        store_entities: Async callable(entities, db_session) -> list[str]
        update_status: Async callable(record, status) -> None

    Returns:
        Dict with processing results.
    """
    record_uuid = UUID(source_record_id)

    # Step 1: Load the ingested record
    record = await load_record(record_uuid)

    if record is None:
        logger.error("Ingested record not found: %s", source_record_id)
        return {
            "source_record_id": source_record_id,
            "status": "failed",
            "error": "Record not found",
            "entity_count": 0,
        }

    # Update status to 'processing'
    await update_status(record, "processing")

    # Step 2: Validate text content
    body_text = record.body_text or ""
    text_length = len(body_text)

    if not body_text.strip():
        # No text to extract entities from - mark as completed with zero entities
        logger.info(
            "Record %s has empty body_text, marking as completed with zero entities",
            source_record_id,
        )
        await update_status(record, "completed")
        return {
            "source_record_id": source_record_id,
            "status": "completed",
            "entity_count": 0,
            "text_length": 0,
            "message": "Empty text content, zero entities extracted",
        }

    if text_length > MAX_TEXT_LENGTH_FOR_SLA:
        logger.warning(
            "Record %s has text length %d (exceeds %d char SLA threshold), "
            "processing may exceed 30-second SLA",
            source_record_id,
            text_length,
            MAX_TEXT_LENGTH_FOR_SLA,
        )

    # Step 3: Run entity extraction
    extraction_result = await extractor.extract(body_text, record_uuid)

    entities = extraction_result.entities
    entity_count = len(entities)

    # Step 4: Handle zero entities case (Requirement 5.8)
    if entity_count == 0:
        logger.info(
            "Record %s processed with zero entities extracted "
            "(text_length=%d, processing_time_ms=%d)",
            source_record_id,
            text_length,
            extraction_result.processing_time_ms,
        )
        await update_status(record, "completed")
        return {
            "source_record_id": source_record_id,
            "status": "completed",
            "entity_count": 0,
            "text_length": text_length,
            "processing_time_ms": extraction_result.processing_time_ms,
            "message": "Processing complete, zero entities found",
        }

    # Step 5: Detect co-occurrences
    cooccurrences = detector.detect_cooccurrences(
        text=body_text,
        entities=entities,
    )

    # Step 6: Store extracted entities
    entity_schemas = [entity.to_schema() for entity in entities]
    stored_ids = await store_entities(entity_schemas)

    # Step 7: Update record status to 'completed'
    await update_status(record, "completed")

    logger.info(
        "Record %s extraction completed: %d entities, %d co-occurrences "
        "(text_length=%d, processing_time_ms=%d)",
        source_record_id,
        entity_count,
        len(cooccurrences),
        text_length,
        extraction_result.processing_time_ms,
    )

    return {
        "source_record_id": source_record_id,
        "status": "completed",
        "entity_count": entity_count,
        "cooccurrence_count": len(cooccurrences),
        "text_length": text_length,
        "processing_time_ms": extraction_result.processing_time_ms,
        "stored_mention_ids": stored_ids,
    }


async def _run_extraction_pipeline(source_record_id: str) -> dict[str, Any]:
    """Run the full extraction pipeline with real dependencies.

    This function wires up the actual database, extractor, and detector
    implementations. Called by the Celery task wrapper.

    Args:
        source_record_id: UUID string of the record to process.

    Returns:
        Dict with processing results.
    """
    from sqlalchemy import select

    from app.core.database import get_session_factory
    from app.models.ingested_record import IngestedRecord
    from app.services.extraction.cooccurrence_detector import CoOccurrenceDetector
    from app.services.extraction.entity_extractor import EntityExtractor

    record_uuid = UUID(source_record_id)
    session_factory = get_session_factory()

    async with session_factory() as db:
        try:
            # Create dependency callables for the core function
            async def load_record(rid: UUID):
                stmt = select(IngestedRecord).where(IngestedRecord.record_id == rid)
                result = await db.execute(stmt)
                return result.scalar_one_or_none()

            async def update_status(record, status: str):
                record.processing_status = status
                await db.commit()

            extractor = EntityExtractor()
            detector = CoOccurrenceDetector()

            async def store_entities(entity_schemas):
                return await extractor.store(entity_schemas, db)

            result = await process_record_with_deps(
                source_record_id,
                load_record=load_record,
                extractor=extractor,
                detector=detector,
                store_entities=store_entities,
                update_status=update_status,
            )
            return result

        except Exception as exc:
            # Rollback any pending transaction changes
            await db.rollback()
            # Update status to 'failed'
            try:
                stmt = select(IngestedRecord).where(
                    IngestedRecord.record_id == record_uuid
                )
                result = await db.execute(stmt)
                failed_record = result.scalar_one_or_none()
                if failed_record is not None:
                    failed_record.processing_status = "failed"
                    await db.commit()
            except Exception:
                pass
            raise


async def _update_record_status_direct(source_record_id: str, status: str) -> None:
    """Update the processing_status of an ingested record directly.

    Utility function used in error paths when the main processing flow
    has already failed and we need to mark the record.

    Args:
        source_record_id: UUID string of the record.
        status: New status value to set.
    """
    from sqlalchemy import select

    from app.core.database import get_session_factory
    from app.models.ingested_record import IngestedRecord

    record_uuid = UUID(source_record_id)

    try:
        session_factory = get_session_factory()
        async with session_factory() as db:
            stmt = select(IngestedRecord).where(
                IngestedRecord.record_id == record_uuid
            )
            result = await db.execute(stmt)
            record = result.scalar_one_or_none()
            if record is not None:
                record.processing_status = status
                await db.commit()
    except Exception as exc:
        logger.error(
            "Failed to update record %s status to '%s': %s",
            source_record_id,
            status,
            str(exc),
        )


def _run_async(coro):
    """Run an async coroutine in a new event loop for Celery tasks.

    Celery tasks run in sync context, so we need to create an event loop
    to execute our async database and extraction code.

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


def _extract_entities_task_impl(source_record_id: str) -> dict[str, Any]:
    """Implementation of the extract_entities Celery task.

    This function contains the task logic and is separated from the Celery
    decorator to enable testing without the Celery runtime.

    Handles:
    - SoftTimeLimitExceeded: marks record as failed with timeout message
    - Generic exceptions: logs with record reference, marks as failed, skips

    Args:
        source_record_id: UUID string of the ingested record to process.

    Returns:
        Dict with processing result including entity count and status.
    """
    try:
        result = _run_async(_run_extraction_pipeline(source_record_id))
        return result
    except Exception as exc:
        # Check if it's a soft time limit exceeded
        is_timeout = False
        try:
            from celery.exceptions import SoftTimeLimitExceeded
            is_timeout = isinstance(exc, SoftTimeLimitExceeded)
        except ImportError:
            pass

        if is_timeout:
            logger.error(
                "Extraction task exceeded 30-second time limit for record %s",
                source_record_id,
            )
            try:
                _run_async(_update_record_status_direct(source_record_id, "failed"))
            except Exception:
                pass
            return {
                "source_record_id": source_record_id,
                "status": "failed",
                "error": "Processing exceeded 30-second time limit",
                "entity_count": 0,
            }

        # Log failure with record reference and skip without halting
        logger.error(
            "Extraction task failed for record %s: %s",
            source_record_id,
            str(exc),
            exc_info=True,
        )
        # Attempt to update status to failed
        try:
            _run_async(_update_record_status_direct(source_record_id, "failed"))
        except Exception as status_exc:
            logger.error(
                "Failed to update processing_status to 'failed' for record %s: %s",
                source_record_id,
                str(status_exc),
            )
        return {
            "source_record_id": source_record_id,
            "status": "failed",
            "error": str(exc),
            "entity_count": 0,
        }


# Register the Celery task if celery is available
extract_entities_task = None

if celery_app is not None:
    @celery_app.task(
        name=TASK_NAME,
        bind=True,
        queue=TASK_QUEUE,
        soft_time_limit=TASK_SOFT_TIME_LIMIT,
        max_retries=0,
        acks_late=True,
    )
    def _celery_extract_entities_task(self, source_record_id: str) -> dict:
        """Celery task wrapper for entity extraction.

        Accepts a source_record_id, processes the record through the
        extraction pipeline, and returns the result.

        Args:
            source_record_id: UUID string of the ingested record to process.

        Returns:
            Dict with processing result.
        """
        return _extract_entities_task_impl(source_record_id)

    extract_entities_task = _celery_extract_entities_task
