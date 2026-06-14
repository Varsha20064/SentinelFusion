"""Unit tests for the retry handler module.

Tests the RetryHandler class with exponential backoff, retryable error
detection, and feed unavailability handling.
"""

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.services.ingestion.retry_handler import (
    RetryHandler,
    _is_retryable_error,
)


class TestIsRetryableError:
    """Tests for the _is_retryable_error helper function."""

    def test_timeout_is_retryable(self):
        exc = httpx.TimeoutException("Timed out")
        assert _is_retryable_error(exc) is True

    def test_connect_error_is_retryable(self):
        exc = httpx.ConnectError("DNS resolution failed")
        assert _is_retryable_error(exc) is True

    def test_http_500_is_retryable(self):
        response = MagicMock()
        response.status_code = 500
        exc = httpx.HTTPStatusError("Server Error", request=MagicMock(), response=response)
        assert _is_retryable_error(exc) is True

    def test_http_502_is_retryable(self):
        response = MagicMock()
        response.status_code = 502
        exc = httpx.HTTPStatusError("Bad Gateway", request=MagicMock(), response=response)
        assert _is_retryable_error(exc) is True

    def test_http_503_is_retryable(self):
        response = MagicMock()
        response.status_code = 503
        exc = httpx.HTTPStatusError("Service Unavailable", request=MagicMock(), response=response)
        assert _is_retryable_error(exc) is True

    def test_http_404_is_not_retryable(self):
        response = MagicMock()
        response.status_code = 404
        exc = httpx.HTTPStatusError("Not Found", request=MagicMock(), response=response)
        assert _is_retryable_error(exc) is False

    def test_http_403_is_not_retryable(self):
        response = MagicMock()
        response.status_code = 403
        exc = httpx.HTTPStatusError("Forbidden", request=MagicMock(), response=response)
        assert _is_retryable_error(exc) is False

    def test_value_error_is_not_retryable(self):
        exc = ValueError("Invalid input")
        assert _is_retryable_error(exc) is False

    def test_runtime_error_is_not_retryable(self):
        exc = RuntimeError("Something went wrong")
        assert _is_retryable_error(exc) is False


class TestRetryHandlerInit:
    """Tests for RetryHandler initialization."""

    def test_defaults(self):
        handler = RetryHandler(feed_url="https://example.com/rss")
        assert handler.feed_url == "https://example.com/rss"
        assert handler.initial_delay == 1.0
        assert handler.max_attempts == 5
        assert handler.backoff_multiplier == 2.0
        assert handler.max_delay_cap == 60.0
        assert handler.pipeline_id is None

    def test_custom_config(self):
        pid = uuid.uuid4()
        handler = RetryHandler(
            feed_url="https://example.com/rss",
            pipeline_id=pid,
            initial_delay=2.0,
            max_attempts=3,
            backoff_multiplier=3.0,
            max_delay_cap=30.0,
        )
        assert handler.pipeline_id == pid
        assert handler.initial_delay == 2.0
        assert handler.max_attempts == 3
        assert handler.backoff_multiplier == 3.0
        assert handler.max_delay_cap == 30.0


class TestRetryHandlerComputeDelay:
    """Tests for the _compute_delay method."""

    def test_first_retry_delay(self):
        handler = RetryHandler(initial_delay=1.0, backoff_multiplier=2.0, max_delay_cap=60.0)
        # attempt 0: 1 * 2^0 = 1
        assert handler._compute_delay(0) == 1.0

    def test_second_retry_delay(self):
        handler = RetryHandler(initial_delay=1.0, backoff_multiplier=2.0, max_delay_cap=60.0)
        # attempt 1: 1 * 2^1 = 2
        assert handler._compute_delay(1) == 2.0

    def test_third_retry_delay(self):
        handler = RetryHandler(initial_delay=1.0, backoff_multiplier=2.0, max_delay_cap=60.0)
        # attempt 2: 1 * 2^2 = 4
        assert handler._compute_delay(2) == 4.0

    def test_fourth_retry_delay(self):
        handler = RetryHandler(initial_delay=1.0, backoff_multiplier=2.0, max_delay_cap=60.0)
        # attempt 3: 1 * 2^3 = 8
        assert handler._compute_delay(3) == 8.0

    def test_delay_capped_at_max(self):
        handler = RetryHandler(initial_delay=1.0, backoff_multiplier=2.0, max_delay_cap=60.0)
        # attempt 10: 1 * 2^10 = 1024, capped at 60
        assert handler._compute_delay(10) == 60.0

    def test_custom_delay_cap(self):
        handler = RetryHandler(initial_delay=5.0, backoff_multiplier=3.0, max_delay_cap=30.0)
        # attempt 3: 5 * 3^3 = 135, capped at 30
        assert handler._compute_delay(3) == 30.0


class TestRetryHandlerExecuteWithRetry:
    """Tests for the execute_with_retry method."""

    @pytest.mark.asyncio
    @patch("app.services.ingestion.retry_handler.asyncio.sleep", new_callable=AsyncMock)
    async def test_success_on_first_attempt(self, mock_sleep):
        """Test that a successful first attempt returns immediately."""
        handler = RetryHandler(feed_url="https://example.com/rss")
        mock_func = AsyncMock(return_value="success")

        result = await handler.execute_with_retry(mock_func)

        assert result == "success"
        assert mock_func.call_count == 1
        mock_sleep.assert_not_called()

    @pytest.mark.asyncio
    @patch("app.services.ingestion.retry_handler.asyncio.sleep", new_callable=AsyncMock)
    async def test_success_after_retries(self, mock_sleep):
        """Test that the function succeeds after some retries."""
        handler = RetryHandler(
            feed_url="https://example.com/rss",
            initial_delay=1.0,
            max_attempts=5,
        )

        # Fail twice with timeout, then succeed
        mock_func = AsyncMock(
            side_effect=[
                httpx.TimeoutException("timeout"),
                httpx.TimeoutException("timeout"),
                "success",
            ]
        )

        result = await handler.execute_with_retry(mock_func)

        assert result == "success"
        assert mock_func.call_count == 3
        assert mock_sleep.call_count == 2

    @pytest.mark.asyncio
    @patch("app.services.ingestion.retry_handler.asyncio.sleep", new_callable=AsyncMock)
    async def test_all_retries_exhausted(self, mock_sleep):
        """Test that exception is raised after all retries are exhausted."""
        handler = RetryHandler(
            feed_url="https://example.com/rss",
            initial_delay=1.0,
            max_attempts=3,
        )

        timeout_error = httpx.TimeoutException("timeout")
        mock_func = AsyncMock(side_effect=timeout_error)

        with pytest.raises(httpx.TimeoutException, match="timeout"):
            await handler.execute_with_retry(mock_func)

        assert mock_func.call_count == 3
        # Sleep is called between attempts (not after the last one)
        assert mock_sleep.call_count == 2

    @pytest.mark.asyncio
    @patch("app.services.ingestion.retry_handler.asyncio.sleep", new_callable=AsyncMock)
    async def test_non_retryable_error_raises_immediately(self, mock_sleep):
        """Test that non-retryable errors raise immediately without retrying."""
        handler = RetryHandler(
            feed_url="https://example.com/rss",
            max_attempts=5,
        )

        response = MagicMock()
        response.status_code = 404
        error = httpx.HTTPStatusError("Not Found", request=MagicMock(), response=response)
        mock_func = AsyncMock(side_effect=error)

        with pytest.raises(httpx.HTTPStatusError):
            await handler.execute_with_retry(mock_func)

        assert mock_func.call_count == 1
        mock_sleep.assert_not_called()

    @pytest.mark.asyncio
    @patch("app.services.ingestion.retry_handler.asyncio.sleep", new_callable=AsyncMock)
    async def test_exponential_backoff_delays(self, mock_sleep):
        """Test that delays follow exponential backoff pattern."""
        handler = RetryHandler(
            feed_url="https://example.com/rss",
            initial_delay=1.0,
            max_attempts=4,
            backoff_multiplier=2.0,
            max_delay_cap=60.0,
        )

        mock_func = AsyncMock(
            side_effect=[
                httpx.TimeoutException("timeout"),
                httpx.TimeoutException("timeout"),
                httpx.TimeoutException("timeout"),
                httpx.TimeoutException("timeout"),
            ]
        )

        with pytest.raises(httpx.TimeoutException):
            await handler.execute_with_retry(mock_func)

        # Delays: 1.0, 2.0, 4.0 (no sleep after last attempt)
        assert mock_sleep.call_count == 3
        mock_sleep.assert_any_call(1.0)
        mock_sleep.assert_any_call(2.0)
        mock_sleep.assert_any_call(4.0)

    @pytest.mark.asyncio
    @patch("app.services.ingestion.retry_handler.asyncio.sleep", new_callable=AsyncMock)
    async def test_feed_marked_disabled_on_exhaustion(self, mock_sleep):
        """Test that pipeline is marked disabled after all retries exhausted."""
        pipeline_id = uuid.uuid4()
        handler = RetryHandler(
            feed_url="https://example.com/rss",
            pipeline_id=pipeline_id,
            max_attempts=2,
        )

        # Mock the database session
        mock_pipeline = MagicMock()
        mock_pipeline.status = "active"

        mock_db = AsyncMock()
        mock_db.get = AsyncMock(return_value=mock_pipeline)
        mock_db.commit = AsyncMock()
        mock_db.add = MagicMock()

        mock_func = AsyncMock(side_effect=httpx.ConnectError("DNS failed"))

        with pytest.raises(httpx.ConnectError):
            await handler.execute_with_retry(mock_func, db=mock_db)

        # Verify pipeline was marked disabled
        assert mock_pipeline.status == "disabled"
        # Verify alert was emitted
        mock_db.add.assert_called_once()

    @pytest.mark.asyncio
    @patch("app.services.ingestion.retry_handler.asyncio.sleep", new_callable=AsyncMock)
    async def test_connect_error_is_retried(self, mock_sleep):
        """Test that DNS/connection errors are retried."""
        handler = RetryHandler(
            feed_url="https://example.com/rss",
            max_attempts=3,
        )

        mock_func = AsyncMock(
            side_effect=[
                httpx.ConnectError("DNS resolution failed"),
                "success",
            ]
        )

        result = await handler.execute_with_retry(mock_func)
        assert result == "success"
        assert mock_func.call_count == 2

    @pytest.mark.asyncio
    @patch("app.services.ingestion.retry_handler.asyncio.sleep", new_callable=AsyncMock)
    async def test_http_5xx_is_retried(self, mock_sleep):
        """Test that HTTP 5xx responses are retried."""
        handler = RetryHandler(
            feed_url="https://example.com/rss",
            max_attempts=3,
        )

        response = MagicMock()
        response.status_code = 503

        mock_func = AsyncMock(
            side_effect=[
                httpx.HTTPStatusError(
                    "Service Unavailable", request=MagicMock(), response=response
                ),
                "success",
            ]
        )

        result = await handler.execute_with_retry(mock_func)
        assert result == "success"
        assert mock_func.call_count == 2
