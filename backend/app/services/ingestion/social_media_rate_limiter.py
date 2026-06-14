"""Social media rate limiter with request queuing.

Implements per-platform request queuing (up to 10,000 pending requests) and
rate limit window tracking. When a platform returns HTTP 429, the reset time
is recorded and requests are queued until the window resets.

Requirements traced: 2.4
"""

import logging
from collections import deque
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# Maximum pending requests per platform queue
MAX_QUEUE_SIZE = 10_000


class SocialMediaRateLimiter:
    """Manages per-platform rate limiting and request queuing.

    Tracks rate limit windows for each social media platform and queues
    pending requests (up to 10,000 per platform). When the queue is full,
    the oldest requests are discarded to make room for new ones.

    Attributes:
        _rate_limits: Dict mapping platform names to their rate limit reset times.
        _queues: Dict mapping platform names to their request queues (deques).

    Example:
        limiter = SocialMediaRateLimiter()

        # Check if we're rate limited
        if limiter.is_rate_limited("twitter"):
            # Queue the request
            limiter.enqueue_request("twitter", {"keywords": ["osint"]})
        else:
            # Execute request directly
            ...

        # After receiving 429 response
        limiter.record_rate_limit("twitter", reset_at=reset_timestamp)

        # When window resets, dequeue and process
        requests = limiter.dequeue_requests("twitter", count=50)
    """

    def __init__(self) -> None:
        """Initialize the rate limiter with empty state."""
        self._rate_limits: dict[str, datetime] = {}
        self._queues: dict[str, deque[dict]] = {}

    def is_rate_limited(self, platform: str) -> bool:
        """Check if a platform is currently rate limited.

        A platform is considered rate limited if its recorded reset time
        is in the future relative to the current UTC time.

        Args:
            platform: The platform identifier (e.g., 'twitter', 'reddit').

        Returns:
            True if the platform is currently rate limited, False otherwise.
        """
        reset_at = self._rate_limits.get(platform)
        if reset_at is None:
            return False
        now = datetime.now(timezone.utc)
        if now >= reset_at:
            # Window has reset, clear the rate limit
            del self._rate_limits[platform]
            logger.info(
                "Rate limit window reset for platform=%s",
                platform,
            )
            return False
        return True

    def record_rate_limit(self, platform: str, reset_at: datetime) -> None:
        """Record a rate limit response (HTTP 429) for a platform.

        Stores the time at which the rate limit window will reset. Future
        requests should be queued until after this time.

        Args:
            platform: The platform identifier.
            reset_at: UTC datetime when the rate limit window resets.
                      If naive (no tzinfo), UTC is assumed.
        """
        # Ensure timezone-aware
        if reset_at.tzinfo is None:
            reset_at = reset_at.replace(tzinfo=timezone.utc)

        self._rate_limits[platform] = reset_at
        logger.warning(
            "Rate limit recorded for platform=%s, resets_at=%s",
            platform,
            reset_at.isoformat(),
        )

    def get_queue_depth(self, platform: str) -> int:
        """Get the number of pending requests queued for a platform.

        Args:
            platform: The platform identifier.

        Returns:
            Number of pending requests in the platform's queue.
        """
        queue = self._queues.get(platform)
        if queue is None:
            return 0
        return len(queue)

    def enqueue_request(self, platform: str, request: dict) -> bool:
        """Add a request to the platform's pending queue.

        If the queue has reached the maximum size (10,000), the oldest
        request is discarded to make room for the new one. The method
        always succeeds in enqueuing the new request.

        Args:
            platform: The platform identifier.
            request: Dictionary describing the request to be queued.

        Returns:
            True if the request was added without discarding,
            False if an older request was discarded to make room.
        """
        if platform not in self._queues:
            self._queues[platform] = deque()

        queue = self._queues[platform]
        discarded = False

        if len(queue) >= MAX_QUEUE_SIZE:
            # Discard oldest request to make room
            oldest = queue.popleft()
            discarded = True
            logger.warning(
                "Queue full for platform=%s (max=%d), discarding oldest request",
                platform,
                MAX_QUEUE_SIZE,
            )

        queue.append(request)

        logger.debug(
            "Enqueued request for platform=%s, queue_depth=%d",
            platform,
            len(queue),
        )

        return not discarded

    def dequeue_requests(self, platform: str, count: int) -> list[dict]:
        """Remove and return pending requests from a platform's queue.

        Dequeues up to `count` requests from the front of the queue
        (oldest first). Returns fewer than `count` if the queue has
        fewer items.

        Args:
            platform: The platform identifier.
            count: Maximum number of requests to dequeue.

        Returns:
            List of request dictionaries, ordered oldest-first.
        """
        queue = self._queues.get(platform)
        if queue is None or count <= 0:
            return []

        results: list[dict] = []
        for _ in range(min(count, len(queue))):
            results.append(queue.popleft())

        logger.debug(
            "Dequeued %d requests for platform=%s, remaining=%d",
            len(results),
            platform,
            len(queue),
        )

        return results

    def get_rate_limit_reset(self, platform: str) -> datetime | None:
        """Get the rate limit reset time for a platform.

        Args:
            platform: The platform identifier.

        Returns:
            The UTC datetime when the rate limit resets, or None if not limited.
        """
        return self._rate_limits.get(platform)

    def clear_platform(self, platform: str) -> None:
        """Clear all rate limit state and queued requests for a platform.

        Args:
            platform: The platform identifier.
        """
        self._rate_limits.pop(platform, None)
        self._queues.pop(platform, None)
        logger.info("Cleared rate limit state for platform=%s", platform)
