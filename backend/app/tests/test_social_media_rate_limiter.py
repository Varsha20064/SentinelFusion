"""Unit tests for the SocialMediaRateLimiter class."""

import importlib
import sys
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

# The rate limiter only uses stdlib (collections, datetime, logging).
# We import it directly to bypass the package __init__.py chain.
import importlib.util

spec = importlib.util.spec_from_file_location(
    "social_media_rate_limiter",
    "/projects/sandbox/new-project/backend/app/services/ingestion/social_media_rate_limiter.py",
)
_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_mod)

SocialMediaRateLimiter = _mod.SocialMediaRateLimiter
MAX_QUEUE_SIZE = _mod.MAX_QUEUE_SIZE


class TestSocialMediaRateLimiter:
    """Tests for SocialMediaRateLimiter."""

    def test_not_rate_limited_initially(self):
        """A platform should not be rate limited when no limit is recorded."""
        limiter = SocialMediaRateLimiter()
        assert limiter.is_rate_limited("twitter") is False

    def test_rate_limited_when_reset_in_future(self):
        """A platform should be rate limited when reset time is in the future."""
        limiter = SocialMediaRateLimiter()
        future = datetime.now(timezone.utc) + timedelta(minutes=5)
        limiter.record_rate_limit("twitter", reset_at=future)
        assert limiter.is_rate_limited("twitter") is True

    def test_not_rate_limited_after_reset_time(self):
        """A platform should not be rate limited once the reset time passes."""
        limiter = SocialMediaRateLimiter()
        past = datetime.now(timezone.utc) - timedelta(seconds=1)
        limiter.record_rate_limit("twitter", reset_at=past)
        assert limiter.is_rate_limited("twitter") is False

    def test_record_rate_limit_naive_datetime(self):
        """Naive datetime should be treated as UTC."""
        limiter = SocialMediaRateLimiter()
        future = datetime.now(timezone.utc) + timedelta(minutes=5)
        # Pass as naive
        naive_future = future.replace(tzinfo=None)
        limiter.record_rate_limit("twitter", reset_at=naive_future)
        assert limiter.is_rate_limited("twitter") is True

    def test_queue_starts_empty(self):
        """Queue depth should be 0 initially."""
        limiter = SocialMediaRateLimiter()
        assert limiter.get_queue_depth("twitter") == 0

    def test_enqueue_request_increases_depth(self):
        """Enqueueing a request should increase queue depth."""
        limiter = SocialMediaRateLimiter()
        result = limiter.enqueue_request("twitter", {"keyword": "test"})
        assert result is True
        assert limiter.get_queue_depth("twitter") == 1

    def test_enqueue_multiple_requests(self):
        """Multiple requests should accumulate in the queue."""
        limiter = SocialMediaRateLimiter()
        for i in range(100):
            limiter.enqueue_request("twitter", {"index": i})
        assert limiter.get_queue_depth("twitter") == 100

    def test_enqueue_discards_oldest_when_full(self):
        """When queue is full, oldest request should be discarded."""
        limiter = SocialMediaRateLimiter()
        # Fill queue to max
        for i in range(MAX_QUEUE_SIZE):
            limiter.enqueue_request("twitter", {"index": i})
        assert limiter.get_queue_depth("twitter") == MAX_QUEUE_SIZE

        # Add one more - should discard oldest
        result = limiter.enqueue_request("twitter", {"index": MAX_QUEUE_SIZE})
        assert result is False
        assert limiter.get_queue_depth("twitter") == MAX_QUEUE_SIZE

        # Verify oldest was discarded - dequeue first item
        items = limiter.dequeue_requests("twitter", 1)
        assert items[0]["index"] == 1  # index 0 was discarded

    def test_dequeue_requests_returns_oldest_first(self):
        """Dequeue should return requests in FIFO order."""
        limiter = SocialMediaRateLimiter()
        limiter.enqueue_request("twitter", {"order": 1})
        limiter.enqueue_request("twitter", {"order": 2})
        limiter.enqueue_request("twitter", {"order": 3})

        items = limiter.dequeue_requests("twitter", 2)
        assert len(items) == 2
        assert items[0]["order"] == 1
        assert items[1]["order"] == 2
        assert limiter.get_queue_depth("twitter") == 1

    def test_dequeue_from_empty_queue(self):
        """Dequeueing from empty queue should return empty list."""
        limiter = SocialMediaRateLimiter()
        items = limiter.dequeue_requests("twitter", 5)
        assert items == []

    def test_dequeue_more_than_available(self):
        """Dequeueing more than available should return all items."""
        limiter = SocialMediaRateLimiter()
        limiter.enqueue_request("twitter", {"data": "a"})
        limiter.enqueue_request("twitter", {"data": "b"})

        items = limiter.dequeue_requests("twitter", 10)
        assert len(items) == 2
        assert limiter.get_queue_depth("twitter") == 0

    def test_dequeue_zero_count(self):
        """Dequeueing with count=0 should return empty list."""
        limiter = SocialMediaRateLimiter()
        limiter.enqueue_request("twitter", {"data": "a"})
        items = limiter.dequeue_requests("twitter", 0)
        assert items == []

    def test_independent_platform_queues(self):
        """Each platform should have its own independent queue."""
        limiter = SocialMediaRateLimiter()
        limiter.enqueue_request("twitter", {"platform": "twitter"})
        limiter.enqueue_request("reddit", {"platform": "reddit"})
        limiter.enqueue_request("reddit", {"platform": "reddit2"})

        assert limiter.get_queue_depth("twitter") == 1
        assert limiter.get_queue_depth("reddit") == 2

    def test_independent_platform_rate_limits(self):
        """Rate limits should be independent per platform."""
        limiter = SocialMediaRateLimiter()
        future = datetime.now(timezone.utc) + timedelta(minutes=5)
        limiter.record_rate_limit("twitter", reset_at=future)

        assert limiter.is_rate_limited("twitter") is True
        assert limiter.is_rate_limited("reddit") is False

    def test_get_rate_limit_reset(self):
        """Should return the recorded reset time."""
        limiter = SocialMediaRateLimiter()
        future = datetime.now(timezone.utc) + timedelta(minutes=5)
        limiter.record_rate_limit("twitter", reset_at=future)
        assert limiter.get_rate_limit_reset("twitter") == future

    def test_get_rate_limit_reset_none(self):
        """Should return None when no rate limit is recorded."""
        limiter = SocialMediaRateLimiter()
        assert limiter.get_rate_limit_reset("twitter") is None

    def test_clear_platform(self):
        """Clear should remove all state for a platform."""
        limiter = SocialMediaRateLimiter()
        future = datetime.now(timezone.utc) + timedelta(minutes=5)
        limiter.record_rate_limit("twitter", reset_at=future)
        limiter.enqueue_request("twitter", {"data": "test"})

        limiter.clear_platform("twitter")

        assert limiter.is_rate_limited("twitter") is False
        assert limiter.get_queue_depth("twitter") == 0
        assert limiter.get_rate_limit_reset("twitter") is None
