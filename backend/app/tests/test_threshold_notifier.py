"""Unit tests for the ThresholdNotifier service.

Tests cover:
- check_and_notify: threshold checking and notification triggering
- _send_notification: retry logic and alert creation
- Timeout enforcement
- Delivery failure logging on retry exhaustion

Requirements traced: 8.6, 8.8
"""

import asyncio
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.scoring.threshold_notifier import (
    MAX_NOTIFICATION_RETRIES,
    NOTIFICATION_TIMEOUT_SECONDS,
    RETRY_INTERVAL_SECONDS,
    ThresholdNotifier,
)


# ============================================================
# Helper utilities
# ============================================================


def _run(coro):
    """Run an async coroutine synchronously for test compatibility."""
    return asyncio.run(coro)


# ============================================================
# Tests for constants
# ============================================================


class TestConstants:
    """Verify configuration constants match requirements."""

    def test_notification_timeout_is_5_seconds(self):
        """Requirement 8.6: notify within 5 seconds of score computation."""
        assert NOTIFICATION_TIMEOUT_SECONDS == 5

    def test_max_retries_is_3(self):
        """Requirement 8.8: retry up to 3 attempts."""
        assert MAX_NOTIFICATION_RETRIES == 3

    def test_retry_interval_is_30_seconds(self):
        """Requirement 8.8: 30-second intervals between retries."""
        assert RETRY_INTERVAL_SECONDS == 30


# ============================================================
# Tests for check_and_notify
# ============================================================


class TestCheckAndNotify:
    """Tests for ThresholdNotifier.check_and_notify method."""

    def setup_method(self):
        """Set up the notifier and common test data."""
        self.notifier = ThresholdNotifier(critical_threshold=80)
        self.entity_id = uuid.uuid4()

    def _make_mock_db(self):
        """Create a mock async database session."""
        db = AsyncMock()
        db.add = MagicMock()
        db.flush = AsyncMock()
        return db

    def test_returns_true_when_score_below_threshold(self):
        """When score is below threshold, no notification is sent."""
        mock_db = self._make_mock_db()
        result = _run(self.notifier.check_and_notify(self.entity_id, 79, mock_db))
        assert result is True
        mock_db.add.assert_not_called()

    def test_returns_true_when_score_is_zero(self):
        """Score of 0 should not trigger notification."""
        mock_db = self._make_mock_db()
        result = _run(self.notifier.check_and_notify(self.entity_id, 0, mock_db))
        assert result is True
        mock_db.add.assert_not_called()

    def test_notifies_when_score_equals_threshold(self):
        """When score exactly equals threshold, notification IS sent."""
        mock_db = self._make_mock_db()
        result = _run(self.notifier.check_and_notify(self.entity_id, 80, mock_db))
        assert result is True
        mock_db.add.assert_called_once()

    def test_notifies_when_score_exceeds_threshold(self):
        """When score exceeds threshold, notification is sent."""
        mock_db = self._make_mock_db()
        result = _run(self.notifier.check_and_notify(self.entity_id, 95, mock_db))
        assert result is True
        mock_db.add.assert_called_once()

    def test_notifies_at_max_score(self):
        """Score of 100 should trigger notification."""
        mock_db = self._make_mock_db()
        result = _run(self.notifier.check_and_notify(self.entity_id, 100, mock_db))
        assert result is True
        mock_db.add.assert_called_once()

    def test_custom_threshold_triggers_at_boundary(self):
        """Custom threshold of 50 should trigger at score 50."""
        notifier = ThresholdNotifier(critical_threshold=50)
        mock_db = self._make_mock_db()
        result = _run(notifier.check_and_notify(self.entity_id, 50, mock_db))
        assert result is True
        mock_db.add.assert_called_once()

    def test_custom_threshold_no_trigger_below(self):
        """Custom threshold of 50 should NOT trigger at score 49."""
        notifier = ThresholdNotifier(critical_threshold=50)
        mock_db = self._make_mock_db()
        result = _run(notifier.check_and_notify(self.entity_id, 49, mock_db))
        assert result is True
        mock_db.add.assert_not_called()


# ============================================================
# Tests for _send_notification (alert creation)
# ============================================================


class TestSendNotification:
    """Tests for the notification sending and alert creation."""

    def setup_method(self):
        """Set up the notifier and common test data."""
        self.notifier = ThresholdNotifier(critical_threshold=80)
        self.entity_id = uuid.uuid4()

    def _make_mock_db(self):
        """Create a mock async database session."""
        db = AsyncMock()
        db.add = MagicMock()
        db.flush = AsyncMock()
        return db

    def test_creates_alert_with_correct_severity(self):
        """Alert should be created with severity='critical'."""
        mock_db = self._make_mock_db()
        _run(self.notifier.check_and_notify(self.entity_id, 85, mock_db))

        call_args = mock_db.add.call_args[0][0]
        assert call_args.severity == "critical"

    def test_creates_alert_with_correct_trigger_type(self):
        """Alert should have trigger_type='threat_score_threshold'."""
        mock_db = self._make_mock_db()
        _run(self.notifier.check_and_notify(self.entity_id, 85, mock_db))

        call_args = mock_db.add.call_args[0][0]
        assert call_args.trigger_type == "threat_score_threshold"

    def test_creates_alert_with_entity_reference(self):
        """Alert should include the entity_id in entity_references."""
        mock_db = self._make_mock_db()
        _run(self.notifier.check_and_notify(self.entity_id, 90, mock_db))

        call_args = mock_db.add.call_args[0][0]
        assert self.entity_id in call_args.entity_references

    def test_creates_alert_with_title_containing_score(self):
        """Alert title should contain the score value."""
        mock_db = self._make_mock_db()
        _run(self.notifier.check_and_notify(self.entity_id, 92, mock_db))

        call_args = mock_db.add.call_args[0][0]
        assert "92" in call_args.title

    def test_alert_summary_mentions_threshold(self):
        """Alert summary should mention the critical threshold."""
        mock_db = self._make_mock_db()
        _run(self.notifier.check_and_notify(self.entity_id, 85, mock_db))

        call_args = mock_db.add.call_args[0][0]
        assert "80" in call_args.summary


# ============================================================
# Tests for retry logic
# ============================================================


class TestRetryLogic:
    """Tests for notification retry behavior."""

    def setup_method(self):
        """Set up the notifier and common test data."""
        self.notifier = ThresholdNotifier(critical_threshold=80)
        self.entity_id = uuid.uuid4()

    def test_retries_on_db_failure(self):
        """Should retry when db.flush() raises an exception."""
        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        # Fail twice, succeed on third attempt
        mock_db.flush = AsyncMock(
            side_effect=[Exception("DB error"), Exception("DB error"), None]
        )

        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            result = _run(
                self.notifier._send_notification(self.entity_id, 85, mock_db)
            )

        assert result is True
        assert mock_db.flush.call_count == 3
        # Should have slept twice (between attempts 1-2 and 2-3)
        assert mock_sleep.call_count == 2
        mock_sleep.assert_called_with(RETRY_INTERVAL_SECONDS)

    def test_returns_false_after_all_retries_exhausted(self):
        """Returns False when all 3 retry attempts fail."""
        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock(side_effect=Exception("DB permanently down"))

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = _run(
                self.notifier._send_notification(self.entity_id, 90, mock_db)
            )

        assert result is False
        assert mock_db.flush.call_count == MAX_NOTIFICATION_RETRIES

    def test_succeeds_on_first_attempt(self):
        """Should succeed without retrying when first attempt works."""
        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()

        result = _run(
            self.notifier._send_notification(self.entity_id, 85, mock_db)
        )

        assert result is True
        assert mock_db.flush.call_count == 1

    def test_no_db_session_raises_and_retries(self):
        """Without a db session, all attempts should fail."""
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = _run(
                self.notifier._send_notification(self.entity_id, 85, None)
            )

        assert result is False

    def test_check_and_notify_returns_false_on_all_failures(self):
        """check_and_notify returns False when notification fails completely."""
        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock(side_effect=Exception("Connection refused"))

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = _run(
                self.notifier.check_and_notify(self.entity_id, 95, mock_db)
            )

        assert result is False


# ============================================================
# Tests for timeout enforcement
# ============================================================


class TestTimeoutEnforcement:
    """Tests for the 5-second notification timeout."""

    def test_timeout_returns_false(self):
        """If notification takes longer than 5 seconds, returns False."""
        notifier = ThresholdNotifier(critical_threshold=80)
        entity_id = uuid.uuid4()

        # Mock _send_notification to take too long
        async def slow_send(*args, **kwargs):
            await asyncio.sleep(10)
            return True

        notifier._send_notification = slow_send

        result = _run(notifier.check_and_notify(entity_id, 90, AsyncMock()))
        assert result is False
