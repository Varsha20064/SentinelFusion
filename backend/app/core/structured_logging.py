"""Structured logging for ingestion operations.

Provides a standardized JSON-structured logging solution for all
ingestion workers in SentinelFusion. Logs include pipeline ID, data source,
record count, processing duration, success/failure status, and error details.

Usage:
    from app.core.structured_logging import (
        setup_structured_logging,
        IngestionLogContext,
        log_ingestion_event,
    )

    # At application startup
    setup_structured_logging()

    # When logging an ingestion operation
    context = IngestionLogContext(
        pipeline_id="abc-123",
        data_source="news_rss",
        record_count=42,
        processing_duration_ms=1500,
        success=True,
    )
    log_ingestion_event(context)

Requirements traced: 12.3
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class IngestionLogContext:
    """Structured context for an ingestion operation log entry.

    Attributes:
        pipeline_id: Unique identifier of the ingestion pipeline.
        data_source: Source type (e.g., 'news_rss', 'social_media',
            'flight_adsb', 'maritime_ais').
        record_count: Number of records processed in this operation.
        processing_duration_ms: Duration of the processing in milliseconds.
        success: Whether the operation completed successfully.
        error_details: Error message/details if the operation failed.
            None when success=True.
    """

    pipeline_id: str
    data_source: str
    record_count: int
    processing_duration_ms: int
    success: bool
    error_details: str | None = None


class StructuredJSONFormatter(logging.Formatter):
    """JSON formatter for structured log output.

    Produces JSON log lines with the following fields:
    - timestamp: ISO 8601 UTC timestamp
    - level: Log level name (INFO, WARNING, ERROR, etc.)
    - component: Logger name (component identifier)
    - message: Human-readable log message
    - pipeline_id: Pipeline identifier (if present in extra)
    - data_source: Data source type (if present in extra)
    - record_count: Number of records (if present in extra)
    - processing_duration_ms: Processing duration (if present in extra)
    - success: Success/failure flag (if present in extra)
    - error: Error details (if present in extra)
    """

    # Fields that are always present in the structured output
    ALWAYS_FIELDS = ("timestamp", "level", "component", "message")

    # Fields that are included when present in LogRecord.extra
    INGESTION_FIELDS = (
        "pipeline_id",
        "data_source",
        "record_count",
        "processing_duration_ms",
        "success",
        "error",
    )

    def format(self, record: logging.LogRecord) -> str:
        """Format a LogRecord as a JSON string.

        Args:
            record: The log record to format.

        Returns:
            JSON-encoded string with structured fields.
        """
        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "component": record.name,
            "message": record.getMessage(),
        }

        # Add ingestion-specific fields from the record's extra data
        for field_name in self.INGESTION_FIELDS:
            value = getattr(record, field_name, None)
            if value is not None:
                log_entry[field_name] = value

        # Include exception info if present
        if record.exc_info and record.exc_info[1] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry, default=str)


def setup_structured_logging(
    level: int = logging.INFO,
    component_name: str = "sentinel_fusion",
) -> None:
    """Configure the root logger with the structured JSON formatter.

    Sets up the root logger (or the named component logger) with a
    StreamHandler writing JSON-formatted structured logs to stdout.

    This should be called once at application startup (e.g., in main.py
    or celery_app.py).

    Args:
        level: Logging level to set (default: INFO).
        component_name: Base logger name for the application.
    """
    # Get the root logger
    root_logger = logging.getLogger()

    # Remove any existing handlers to avoid duplicate output
    root_logger.handlers.clear()

    # Create a stream handler writing to stdout
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)

    # Apply the structured JSON formatter
    formatter = StructuredJSONFormatter()
    handler.setFormatter(formatter)

    # Add the handler and set the level
    root_logger.addHandler(handler)
    root_logger.setLevel(level)


def log_ingestion_event(context: IngestionLogContext) -> None:
    """Log a structured ingestion event.

    Creates a log entry with all required structured fields from
    the IngestionLogContext. Uses INFO level for successful operations
    and ERROR level for failures.

    Args:
        context: The ingestion operation context to log.
    """
    logger = logging.getLogger("sentinel_fusion.ingestion")

    # Build the extra fields dict for structured output
    extra: dict[str, Any] = {
        "pipeline_id": context.pipeline_id,
        "data_source": context.data_source,
        "record_count": context.record_count,
        "processing_duration_ms": context.processing_duration_ms,
        "success": context.success,
    }

    if context.error_details is not None:
        extra["error"] = context.error_details

    # Choose log level based on success/failure
    if context.success:
        message = (
            f"Ingestion completed: {context.record_count} records "
            f"from {context.data_source} in {context.processing_duration_ms}ms"
        )
        logger.info(message, extra=extra)
    else:
        message = (
            f"Ingestion failed: {context.data_source} "
            f"pipeline={context.pipeline_id} - {context.error_details}"
        )
        logger.error(message, extra=extra)
