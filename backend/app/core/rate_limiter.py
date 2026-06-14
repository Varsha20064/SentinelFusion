"""IP-based rate limiting for authentication endpoints.

Implements in-memory tracking of failed authentication attempts per IP address.
After max_failed_auth_attempts (default 5) failures within a 10-minute window,
the IP is blocked for auth_block_duration_minutes (default 15 minutes).

Requirements traced: 14.5
"""

import time
from collections import defaultdict
from dataclasses import dataclass, field

from app.core.config import settings


@dataclass
class _AttemptRecord:
    """Tracks failed authentication attempts for a single IP."""

    timestamps: list[float] = field(default_factory=list)
    blocked_until: float | None = None


class RateLimiter:
    """In-memory IP-based rate limiter for authentication.

    Tracks failed login attempts per IP address and blocks IPs that
    exceed the configured threshold within the sliding time window.

    Attributes:
        max_attempts: Maximum failed attempts before blocking (default 5).
        window_seconds: Time window in seconds for counting attempts (600s = 10 min).
        block_duration_seconds: How long to block an IP in seconds (900s = 15 min).
    """

    def __init__(
        self,
        max_attempts: int | None = None,
        window_seconds: int = 600,
        block_duration_seconds: int | None = None,
    ) -> None:
        self.max_attempts = max_attempts or settings.max_failed_auth_attempts
        self.window_seconds = window_seconds
        self.block_duration_seconds = (
            block_duration_seconds
            if block_duration_seconds is not None
            else settings.auth_block_duration_minutes * 60
        )
        self._attempts: dict[str, _AttemptRecord] = defaultdict(_AttemptRecord)

    def check_rate_limit(self, ip: str) -> bool:
        """Check if an IP address is currently blocked.

        Args:
            ip: The client IP address to check.

        Returns:
            True if the IP is blocked, False if the IP is allowed.
        """
        record = self._attempts.get(ip)
        if record is None:
            return False

        now = time.time()

        # Check if the IP is currently in a block period
        if record.blocked_until is not None:
            if now < record.blocked_until:
                return True
            else:
                # Block has expired, clear the record
                self.clear_attempts(ip)
                return False

        return False

    def record_failed_attempt(self, ip: str) -> None:
        """Record a failed authentication attempt for an IP.

        If the number of failures within the sliding window exceeds
        max_attempts, the IP is blocked for block_duration_seconds.

        Args:
            ip: The client IP address that failed authentication.
        """
        now = time.time()
        record = self._attempts[ip]

        # Add the current timestamp
        record.timestamps.append(now)

        # Remove timestamps outside the sliding window
        cutoff = now - self.window_seconds
        record.timestamps = [t for t in record.timestamps if t > cutoff]

        # Check if threshold is exceeded
        if len(record.timestamps) >= self.max_attempts:
            record.blocked_until = now + self.block_duration_seconds

    def clear_attempts(self, ip: str) -> None:
        """Clear all failed attempt records for an IP.

        Called on successful authentication to reset the counter.

        Args:
            ip: The client IP address to clear.
        """
        if ip in self._attempts:
            del self._attempts[ip]

    def get_remaining_attempts(self, ip: str) -> int:
        """Get the number of remaining attempts before blocking.

        Args:
            ip: The client IP address.

        Returns:
            Number of attempts remaining before block is triggered.
        """
        record = self._attempts.get(ip)
        if record is None:
            return self.max_attempts

        now = time.time()
        cutoff = now - self.window_seconds
        recent_attempts = [t for t in record.timestamps if t > cutoff]
        return max(0, self.max_attempts - len(recent_attempts))

    def reset(self) -> None:
        """Clear all tracking data. Useful for testing."""
        self._attempts.clear()


# Module-level singleton instance
rate_limiter = RateLimiter()
