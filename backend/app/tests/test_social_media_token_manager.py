"""Unit tests for the TokenManager class."""

import asyncio
import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# The token manager only uses stdlib (asyncio, datetime, logging).
# We import it directly to bypass the package __init__.py chain.
spec = importlib.util.spec_from_file_location(
    "social_media_token_manager",
    "/projects/sandbox/new-project/backend/app/services/ingestion/social_media_token_manager.py",
)
_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_mod)

TokenManager = _mod.TokenManager
MAX_REFRESH_ATTEMPTS = _mod.MAX_REFRESH_ATTEMPTS
REFRESH_RETRY_INTERVAL_SECONDS = _mod.REFRESH_RETRY_INTERVAL_SECONDS


def run_async(coro):
    """Helper to run async coroutines in sync tests."""
    return asyncio.run(coro)


class TestTokenManager:
    """Tests for TokenManager."""

    def test_initial_state_no_token(self):
        """Get token should return None when no token is set."""
        manager = TokenManager()
        assert manager.get_token("twitter") is None

    def test_set_and_get_token(self):
        """Set token should store and get should retrieve it."""
        manager = TokenManager()
        manager.set_token("twitter", "abc123")
        assert manager.get_token("twitter") == "abc123"

    def test_set_token_with_expiry(self):
        """Token expiry should be tracked when provided."""
        manager = TokenManager()
        future = datetime.now(timezone.utc) + timedelta(hours=1)
        manager.set_token("twitter", "abc123", expiry=future)
        assert manager.get_token_expiry("twitter") == future

    def test_token_not_expired(self):
        """Token should not be expired when expiry is in the future."""
        manager = TokenManager()
        future = datetime.now(timezone.utc) + timedelta(hours=1)
        manager.set_token("twitter", "abc123", expiry=future)
        assert manager.is_token_expired("twitter") is False

    def test_token_expired(self):
        """Token should be expired when expiry is in the past."""
        manager = TokenManager()
        past = datetime.now(timezone.utc) - timedelta(seconds=1)
        manager.set_token("twitter", "abc123", expiry=past)
        assert manager.is_token_expired("twitter") is True

    def test_token_expired_when_no_expiry(self):
        """Token should be considered expired when no expiry is tracked."""
        manager = TokenManager()
        manager.set_token("twitter", "abc123")
        assert manager.is_token_expired("twitter") is True

    def test_naive_expiry_treated_as_utc(self):
        """Naive datetime expiry should be treated as UTC."""
        manager = TokenManager()
        future = datetime.now(timezone.utc) + timedelta(hours=1)
        naive_future = future.replace(tzinfo=None)
        manager.set_token("twitter", "abc123", expiry=naive_future)
        assert manager.is_token_expired("twitter") is False

    def test_refresh_token_success_first_attempt(self):
        """Token refresh should succeed on the first attempt."""
        manager = TokenManager()
        mock_refresh = AsyncMock(return_value="new_token_123")
        manager.register_refresh_callable("twitter", mock_refresh)

        result = run_async(manager.refresh_token("twitter"))

        assert result == "new_token_123"
        assert manager.get_token("twitter") == "new_token_123"
        mock_refresh.assert_called_once()

    def test_refresh_token_success_second_attempt(self):
        """Token refresh should succeed after a failed first attempt."""
        manager = TokenManager()
        mock_refresh = AsyncMock(
            side_effect=[Exception("Connection error"), "new_token_456"]
        )
        manager.register_refresh_callable("twitter", mock_refresh)

        with patch.object(_mod.asyncio, "sleep", new=AsyncMock()):
            result = run_async(manager.refresh_token("twitter"))

        assert result == "new_token_456"
        assert manager.get_token("twitter") == "new_token_456"
        assert mock_refresh.call_count == 2

    def test_refresh_token_all_attempts_fail(self):
        """Token refresh should return None after all attempts fail."""
        manager = TokenManager()
        mock_refresh = AsyncMock(side_effect=Exception("Auth server down"))
        manager.register_refresh_callable("twitter", mock_refresh)

        with patch.object(_mod.asyncio, "sleep", new=AsyncMock()):
            result = run_async(manager.refresh_token("twitter"))

        assert result is None
        assert mock_refresh.call_count == MAX_REFRESH_ATTEMPTS

    def test_refresh_token_no_callable_registered(self):
        """Refresh should return None when no callable is registered."""
        manager = TokenManager()
        result = run_async(manager.refresh_token("twitter"))
        assert result is None

    def test_refresh_token_invalid_return_value(self):
        """Refresh should fail when callable returns non-string."""
        manager = TokenManager()
        mock_refresh = AsyncMock(return_value=None)
        manager.register_refresh_callable("twitter", mock_refresh)

        with patch.object(_mod.asyncio, "sleep", new=AsyncMock()):
            result = run_async(manager.refresh_token("twitter"))

        assert result is None
        assert mock_refresh.call_count == MAX_REFRESH_ATTEMPTS

    def test_refresh_waits_between_attempts(self):
        """Refresh should wait REFRESH_RETRY_INTERVAL_SECONDS between attempts."""
        mock_sleep = AsyncMock()

        manager = TokenManager()
        mock_refresh = AsyncMock(
            side_effect=[
                Exception("fail 1"),
                Exception("fail 2"),
                "success_token",
            ]
        )
        manager.register_refresh_callable("twitter", mock_refresh)

        with patch.object(_mod.asyncio, "sleep", new=mock_sleep):
            result = run_async(manager.refresh_token("twitter"))

        assert result == "success_token"
        # Sleep should be called twice (between attempt 1-2 and 2-3)
        assert mock_sleep.call_count == 2
        mock_sleep.assert_called_with(REFRESH_RETRY_INTERVAL_SECONDS)

    def test_remove_token(self):
        """Remove token should clear all state for a platform."""
        manager = TokenManager()
        future = datetime.now(timezone.utc) + timedelta(hours=1)
        manager.set_token("twitter", "abc123", expiry=future)

        manager.remove_token("twitter")

        assert manager.get_token("twitter") is None
        assert manager.get_token_expiry("twitter") is None

    def test_independent_platform_tokens(self):
        """Tokens should be independent per platform."""
        manager = TokenManager()
        manager.set_token("twitter", "twitter_token")
        manager.set_token("reddit", "reddit_token")

        assert manager.get_token("twitter") == "twitter_token"
        assert manager.get_token("reddit") == "reddit_token"
