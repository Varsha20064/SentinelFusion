"""Exponential backoff retry handler for ingestion operations.

Provides a RetryHandler class that wraps async callables with exponential
backoff retry logic. After all retries are exhausted, marks the associated
feed as unavailable and emits an alert event.

Requirements traced: 1.4, 1.7
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Optional
from uuid import UUID

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.alert import Alert
from app.models.ingestion_pipeline import IngestionPipeline

logger = logging.getLogger(__name__)

# Retryable exception types
RETRYABLE_EXCEPTIONS = (
    httpx.TimeoutException,  # Connection timeout (30s)
    httpx.ConnectError,  # DNS resolution failure / connection refused
    httpx.HTTPStatusError,  # Will be filtered to 5xx only
)


def _is_retryable_error(exc: Exception) -> bool:
    """Determine if an exception is retryable.

    Retries on:
    - Connection timeout (30s)
    - DNS resolution failure (ConnectError)
    - HTTP 5xx responses

    Args:
        exc: The exception to evaluate.

    Returns:
        True if the error is retryable, False otherwise.
    """
    if isinstance(exc, httpx.TimeoutException):
        return True
    if isinstance(exc, httpx.ConnectError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        # Only retry on server errors (5xx)
        return exc.response.status_code >= 500
    return False


class RetryHandler:
    """Exponential backoff retry handler for feed ingestion operations.

    Wraps async callables with retry logic using exponential backoff.
    After all retry attempts are exhausted, marks the associated feed/pipeline
    as disabled and emits an alert event.

    Configuration:
        - initial_delay: Starting delay between retries (default: 1 second)
        - max_attempts: Maximum number of retry attempts (default: 5)
        - backoff_multiplier: Multiplier applied to delay after each retry (default: 2)
        - max_delay_cap: Maximum delay cap in seconds (default: 60 seconds)

    Attributes:
        initial_delay: Starting retry delay in seconds.
        max_attempts: Maximum number of attempts before exhaustion.
        backoff_multiplier: Exponential backoff multiplier.
        max_delay_cap: Upper limit on computed delay in seconds.
        feed_url: The URL of the feed being retried (for alert context).
        pipeline_id: UUID of the associated ingestion pipeline (optional).

    Example:
        handler = RetryHandler(
            feed_url="https://feeds.example.com/rss",
            pipeline_id=some_pipeline_uuid,
        )
        result = await handler.execute_with_retry(
            collector.fetch_feed, db=db_session
        )
    """

    def __init__(
        self,
        feed_url: str = "",
        pipeline_id: Optional[UUID] = None,
        initial_delay: float = 1.0,
        max_attempts: int = 5,
        backoff_multiplier: float = 2.0,
        max_delay_cap: float = 60.0,
    ):
        """Initialize the RetryHandler.

        Args:
            feed_url: URL of the feed being operated on (for logging/alerts).
            pipeline_id: UUID of the associated IngestionPipeline record.
            initial_delay: Initial delay in seconds before the first retry.
                Defaults to 1.0.
            max_attempts: Maximum number of retry attempts. Defaults to 5.
            backoff_multiplier: Multiplier for exponential backoff. Defaults to 2.0.
            max_delay_cap: Maximum delay cap in seconds. Defaults to 60.0.
        """
        self.feed_url = feed_url
        self.pipeline_id = pipeline_id
        self.initial_delay = initial_delay
        self.max_attempts = max_attempts
        self.backoff_multiplier = backoff_multiplier
        self.max_delay_cap = max_delay_cap

    def _compute_delay(self, attempt: int) -> float:
        """Compute the delay for a given retry attempt using exponential backoff.

        delay = min(initial_delay * (backoff_multiplier ** attempt), max_delay_cap)

        Args:
            attempt: Zero-based attempt number (0 = first retry).

        Returns:
            Delay in seconds, capped at max_delay_cap.
        """
        delay = self.initial_delay * (self.backoff_multiplier ** attempt)
        return min(delay, self.max_delay_cap)

    async def execute_with_retry(
        self,
        func: Callable[..., Any],
        *args: Any,
        db: Optional[AsyncSession] = None,
        **kwargs: Any,
    ) -> Any:
        """Execute an async callable with exponential backoff retry.

        Attempts to call the function up to max_attempts times. On retryable
        errors, waits with exponential backoff before the next attempt. On
        non-retryable errors, raises immediately.

        After all retries are exhausted, marks the feed as unavailable and
        emits an alert event (if a database session is provided).

        Args:
            func: Async callable to execute.
            *args: Positional arguments passed to func.
            db: Optional async database session for marking feeds disabled
                and emitting alerts on exhaustion.
            **kwargs: Keyword arguments passed to func.

        Returns:
            The result of the successful function call.

        Raises:
            Exception: The last caught exception if all retries are exhausted.
        """
        last_exception: Optional[Exception] = None

        for attempt in range(self.max_attempts):
            try:
                result = await func(*args, **kwargs)
                # Success - reset any failure tracking
                if attempt > 0:
                    logger.info(
                        "Retry succeeded on attempt %d/%d for feed: %s",
                        attempt + 1,
                        self.max_attempts,
                        self.feed_url,
                    )
                return result
            except Exception as exc:
                last_exception = exc

                if not _is_retryable_error(exc):
                    logger.error(
                        "Non-retryable error for feed %s: %s",
                        self.feed_url,
                        str(exc),
                    )
                    raise

                # Log the retry attempt
                delay = self._compute_delay(attempt)
                remaining = self.max_attempts - attempt - 1

                logger.warning(
                    "Retryable error on attempt %d/%d for feed %s: %s. "
                    "Retrying in %.1fs (%d attempts remaining)",
                    attempt + 1,
                    self.max_attempts,
                    self.feed_url,
                    str(exc),
                    delay,
                    remaining,
                )

                # Wait before the next attempt (unless this is the last attempt)
                if remaining > 0:
                    await asyncio.sleep(delay)

        # All retries exhausted - handle feed unavailability
        logger.error(
            "All %d retry attempts exhausted for feed: %s. Last error: %s",
            self.max_attempts,
            self.feed_url,
            str(last_exception),
        )

        # Mark feed as unavailable and emit alert
        if db is not None:
            await self._handle_feed_unavailable(db)

        # Raise the last exception
        raise last_exception  # type: ignore[misc]

    async def _handle_feed_unavailable(self, db: AsyncSession) -> None:
        """Mark the feed as disabled and emit an alert event.

        After all retry attempts are exhausted, this method:
        1. Updates the IngestionPipeline status to 'disabled'
        2. Creates an Alert record indicating feed unavailability

        Args:
            db: Async SQLAlchemy database session.
        """
        now = datetime.now(timezone.utc)

        # Mark the pipeline as disabled if we have a pipeline_id
        if self.pipeline_id is not None:
            try:
                pipeline = await db.get(IngestionPipeline, self.pipeline_id)
                if pipeline is not None:
                    pipeline.status = "disabled"
                    logger.info(
                        "Marked pipeline %s as disabled for feed: %s",
                        self.pipeline_id,
                        self.feed_url,
                    )
            except Exception as e:
                logger.error(
                    "Failed to update pipeline status for %s: %s",
                    self.pipeline_id,
                    str(e),
                )

        # Emit alert event for feed unavailability
        try:
            alert = Alert(
                severity="high",
                title=f"Feed unavailable: {self.feed_url[:150]}",
                summary=(
                    f"News feed '{self.feed_url}' is unavailable after "
                    f"{self.max_attempts} retry attempts. The feed has been "
                    f"disabled. Last attempt timestamp: {now.isoformat()}. "
                    f"Manual re-enablement required."
                ),
                trigger_type="signal_loss",
                source_event_id=f"feed_unavailable:{self.feed_url}",
                created_at=now,
            )
            db.add(alert)
            await db.commit()
            logger.info(
                "Emitted alert for unavailable feed: %s (alert_id=%s)",
                self.feed_url,
                alert.alert_id,
            )
        except Exception as e:
            logger.error(
                "Failed to emit alert for unavailable feed %s: %s",
                self.feed_url,
                str(e),
            )
