"""Unit tests for the EngagementTracker class."""

import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

# The engagement tracker imports sqlalchemy and app.models, so we need mocking.
# Mock the heavy deps before loading the module.
for mod in [
    "sqlalchemy", "sqlalchemy.ext", "sqlalchemy.ext.asyncio",
    "sqlalchemy.orm", "sqlalchemy.dialects", "sqlalchemy.dialects.postgresql",
    "sqlalchemy.types", "sqlalchemy.sql",
    "pgvector", "pgvector.sqlalchemy",
]:
    sys.modules.setdefault(mod, MagicMock())

# Mock the app.models.social_media_post module
mock_model_module = MagicMock()
sys.modules.setdefault("app", MagicMock())
sys.modules.setdefault("app.models", MagicMock())
sys.modules.setdefault("app.models.social_media_post", mock_model_module)

spec = importlib.util.spec_from_file_location(
    "engagement_tracker",
    "/projects/sandbox/new-project/backend/app/services/ingestion/engagement_tracker.py",
)
_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_mod)

EngagementTracker = _mod.EngagementTracker
DEFAULT_REFRESH_INTERVAL_SECONDS = _mod.DEFAULT_REFRESH_INTERVAL_SECONDS
MIN_REFRESH_INTERVAL_SECONDS = _mod.MIN_REFRESH_INTERVAL_SECONDS
MAX_REFRESH_INTERVAL_SECONDS = _mod.MAX_REFRESH_INTERVAL_SECONDS


class TestEngagementTracker:
    """Tests for EngagementTracker initialization and configuration."""

    def test_default_refresh_interval(self):
        """Default refresh interval should be 15 minutes (900 seconds)."""
        tracker = EngagementTracker()
        assert tracker.refresh_interval_seconds == DEFAULT_REFRESH_INTERVAL_SECONDS

    def test_custom_refresh_interval(self):
        """Custom refresh interval should be accepted within valid range."""
        tracker = EngagementTracker(refresh_interval_seconds=300)
        assert tracker.refresh_interval_seconds == 300

    def test_minimum_refresh_interval(self):
        """Minimum valid refresh interval should be 60 seconds."""
        tracker = EngagementTracker(refresh_interval_seconds=MIN_REFRESH_INTERVAL_SECONDS)
        assert tracker.refresh_interval_seconds == MIN_REFRESH_INTERVAL_SECONDS

    def test_maximum_refresh_interval(self):
        """Maximum valid refresh interval should be 86400 seconds (24 hours)."""
        tracker = EngagementTracker(refresh_interval_seconds=MAX_REFRESH_INTERVAL_SECONDS)
        assert tracker.refresh_interval_seconds == MAX_REFRESH_INTERVAL_SECONDS

    def test_invalid_refresh_interval_too_low(self):
        """Refresh interval below minimum should raise ValueError."""
        with pytest.raises(ValueError, match="refresh_interval_seconds must be between"):
            EngagementTracker(refresh_interval_seconds=30)

    def test_invalid_refresh_interval_too_high(self):
        """Refresh interval above maximum should raise ValueError."""
        with pytest.raises(ValueError, match="refresh_interval_seconds must be between"):
            EngagementTracker(refresh_interval_seconds=100_000)

    def test_should_refresh_initially_true(self):
        """Should refresh should return True when no previous refresh exists."""
        tracker = EngagementTracker()
        assert tracker.should_refresh("twitter") is True

    def test_should_refresh_false_after_recent_refresh(self):
        """Should refresh should return False right after a refresh."""
        tracker = EngagementTracker(refresh_interval_seconds=900)
        # Simulate a recent refresh
        tracker._last_refresh["twitter"] = datetime.now(timezone.utc)
        assert tracker.should_refresh("twitter") is False

    def test_should_refresh_true_after_interval_elapsed(self):
        """Should refresh should return True after interval has elapsed."""
        tracker = EngagementTracker(refresh_interval_seconds=60)
        # Simulate a refresh that happened long ago
        tracker._last_refresh["twitter"] = (
            datetime.now(timezone.utc) - timedelta(seconds=120)
        )
        assert tracker.should_refresh("twitter") is True

    def test_get_last_refresh_none_initially(self):
        """Last refresh should be None when no refresh has occurred."""
        tracker = EngagementTracker()
        assert tracker.get_last_refresh("twitter") is None

    def test_register_metric_fetcher(self):
        """Registering a metric fetcher should store it for the platform."""
        tracker = EngagementTracker()

        async def mock_fetcher(post_ids):
            return {}

        tracker.register_metric_fetcher("twitter", mock_fetcher)
        assert "twitter" in tracker._metric_fetchers

    def test_independent_platform_refresh(self):
        """Refresh state should be independent per platform."""
        tracker = EngagementTracker(refresh_interval_seconds=60)
        tracker._last_refresh["twitter"] = datetime.now(timezone.utc)
        # Reddit has never been refreshed
        assert tracker.should_refresh("twitter") is False
        assert tracker.should_refresh("reddit") is True
