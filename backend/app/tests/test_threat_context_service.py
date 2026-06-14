"""Unit tests for the ThreatContextService.

Tests cover:
- generate_threat_context: end-to-end context generation flow
- _call_llm_with_retry: exponential backoff retry logic
- _notify_analyst_of_failure: alert creation on LLM failure
- _truncate_to_max_words: word count enforcement
- _build_prompt: prompt construction
- Queue behavior on failure

Requirements traced: 9.5, 9.6
"""

import asyncio
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.reasoning.threat_context_service import (
    BASE_RETRY_DELAY,
    LOOKBACK_HOURS,
    MAX_CONTEXT_WORDS,
    MAX_LLM_RETRIES,
    LLMRetryExhaustedError,
    ThreatContextService,
)


# ============================================================
# Helper utilities
# ============================================================


def _run(coro):
    """Run an async coroutine synchronously for test compatibility."""
    return asyncio.run(coro)


def _make_score_change_event(previous_score=60, new_score=85):
    """Create a sample score change event dict."""
    return {
        "previous_score": previous_score,
        "new_score": new_score,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "top_factors": [
            {
                "category": "behavioral_patterns",
                "contribution": 25.0,
                "description": "Unusual communication pattern",
            },
            {
                "category": "relationship_network",
                "contribution": 20.0,
                "description": "New connections to flagged entities",
            },
        ],
    }


def _make_mock_db():
    """Create a mock async database session."""
    db = AsyncMock()
    db.add = MagicMock()
    db.flush = AsyncMock()
    db.execute = AsyncMock(return_value=MagicMock(all=MagicMock(return_value=[])))
    return db


# ============================================================
# Tests for constants
# ============================================================


class TestConstants:
    """Verify configuration constants match requirements."""

    def test_max_retries_is_5(self):
        """Requirement 9.5: max 5 retry attempts."""
        assert MAX_LLM_RETRIES == 5

    def test_base_retry_delay_is_2_seconds(self):
        """Requirement 9.5: exponential backoff starting at 2s."""
        assert BASE_RETRY_DELAY == 2.0

    def test_max_context_words_is_500(self):
        """Requirement 9.6: summary ≤500 words."""
        assert MAX_CONTEXT_WORDS == 500

    def test_lookback_hours_is_72(self):
        """Requirement 9.6: covers preceding 72 hours."""
        assert LOOKBACK_HOURS == 72


# ============================================================
# Tests for _call_llm_with_retry
# ============================================================


class TestCallLLMWithRetry:
    """Tests for the exponential backoff retry logic."""

    def setup_method(self):
        """Set up service with a controllable mock LLM caller."""
        self.mock_caller = AsyncMock()
        self.service = ThreatContextService(llm_caller=self.mock_caller)

    def test_succeeds_on_first_attempt(self):
        """Should return response without retries on first success."""
        self.mock_caller.return_value = "Context summary generated."
        result = _run(self.service._call_llm_with_retry("test prompt"))
        assert result == "Context summary generated."
        assert self.mock_caller.call_count == 1

    def test_retries_on_failure_then_succeeds(self):
        """Should retry and succeed on later attempt."""
        self.mock_caller.side_effect = [
            Exception("API timeout"),
            Exception("API timeout"),
            "Success on third attempt",
        ]
        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            result = _run(self.service._call_llm_with_retry("test prompt"))

        assert result == "Success on third attempt"
        assert self.mock_caller.call_count == 3
        # Verify exponential backoff delays: 2s, 4s
        assert mock_sleep.call_count == 2
        mock_sleep.assert_any_call(2.0)  # 2 * 2^0 = 2
        mock_sleep.assert_any_call(4.0)  # 2 * 2^1 = 4

    def test_raises_after_all_retries_exhausted(self):
        """Should raise LLMRetryExhaustedError after 5 failures."""
        self.mock_caller.side_effect = Exception("Persistent API failure")
        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            with pytest.raises(LLMRetryExhaustedError) as exc_info:
                _run(self.service._call_llm_with_retry("test prompt"))

        assert self.mock_caller.call_count == MAX_LLM_RETRIES
        assert "5" in str(exc_info.value)
        # Verify all 4 inter-attempt sleeps occurred (between 5 attempts)
        assert mock_sleep.call_count == 4

    def test_exponential_backoff_delays(self):
        """Verify backoff sequence: 2s, 4s, 8s, 16s (between 5 attempts)."""
        self.mock_caller.side_effect = Exception("Persistent failure")
        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            with pytest.raises(LLMRetryExhaustedError):
                _run(self.service._call_llm_with_retry("test prompt"))

        expected_delays = [2.0, 4.0, 8.0, 16.0]  # No sleep after last attempt
        actual_delays = [call.args[0] for call in mock_sleep.call_args_list]
        assert actual_delays == expected_delays

    def test_succeeds_on_fifth_attempt(self):
        """Should succeed when the final (5th) attempt works."""
        self.mock_caller.side_effect = [
            Exception("Fail 1"),
            Exception("Fail 2"),
            Exception("Fail 3"),
            Exception("Fail 4"),
            "Success on 5th attempt",
        ]
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = _run(self.service._call_llm_with_retry("test prompt"))

        assert result == "Success on 5th attempt"
        assert self.mock_caller.call_count == 5


# ============================================================
# Tests for generate_threat_context
# ============================================================


class TestGenerateThreatContext:
    """Tests for the main generate_threat_context method."""

    def setup_method(self):
        """Set up service with controllable mock."""
        self.mock_caller = AsyncMock(
            return_value="Threat context: entity showed elevated activity."
        )
        self.service = ThreatContextService(llm_caller=self.mock_caller)
        self.entity_id = uuid.uuid4()
        self.score_change_event = _make_score_change_event()

    def test_returns_summary_on_success(self):
        """Should return the LLM-generated summary on success."""
        mock_db = _make_mock_db()
        result = _run(
            self.service.generate_threat_context(
                self.entity_id, self.score_change_event, mock_db
            )
        )
        assert "elevated activity" in result

    def test_calls_llm_with_prompt(self):
        """Should call the LLM caller with a constructed prompt."""
        mock_db = _make_mock_db()
        _run(
            self.service.generate_threat_context(
                self.entity_id, self.score_change_event, mock_db
            )
        )
        assert self.mock_caller.call_count == 1
        prompt = self.mock_caller.call_args[0][0]
        assert str(self.entity_id) in prompt
        assert "500" in prompt  # max words instruction

    def test_truncates_to_500_words(self):
        """Should truncate the response to ≤500 words."""
        # Return a response with 600 words
        long_response = " ".join(["word"] * 600)
        self.mock_caller.return_value = long_response
        mock_db = _make_mock_db()

        result = _run(
            self.service.generate_threat_context(
                self.entity_id, self.score_change_event, mock_db
            )
        )
        assert len(result.split()) <= MAX_CONTEXT_WORDS

    def test_notifies_analyst_on_llm_failure(self):
        """Should create alert when all LLM retries fail."""
        self.mock_caller.side_effect = Exception("API down")
        mock_db = _make_mock_db()

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = _run(
                self.service.generate_threat_context(
                    self.entity_id, self.score_change_event, mock_db
                )
            )

        # Should contain failure indication
        assert "failed" in result.lower()
        # Alert should have been created
        mock_db.add.assert_called_once()
        alert = mock_db.add.call_args[0][0]
        assert alert.severity == "high"
        assert alert.trigger_type == "llm_critical_finding"
        assert self.entity_id in alert.entity_references

    def test_queues_failed_request(self):
        """Should queue the request when all retries fail."""
        self.mock_caller.side_effect = Exception("API down")
        mock_db = _make_mock_db()

        with patch("asyncio.sleep", new_callable=AsyncMock):
            _run(
                self.service.generate_threat_context(
                    self.entity_id, self.score_change_event, mock_db
                )
            )

        assert len(self.service.failed_queue) == 1
        queued = self.service.failed_queue[0]
        assert queued["entity_id"] == str(self.entity_id)


# ============================================================
# Tests for _notify_analyst_of_failure
# ============================================================


class TestNotifyAnalystOfFailure:
    """Tests for analyst failure notification."""

    def setup_method(self):
        """Set up service."""
        self.mock_caller = AsyncMock()
        self.service = ThreatContextService(llm_caller=self.mock_caller)
        self.entity_id = uuid.uuid4()

    def test_creates_high_severity_alert(self):
        """Should create an alert with severity='high'."""
        mock_db = _make_mock_db()
        _run(
            self.service._notify_analyst_of_failure(
                self.entity_id, "Connection timeout", mock_db
            )
        )
        mock_db.add.assert_called_once()
        alert = mock_db.add.call_args[0][0]
        assert alert.severity == "high"

    def test_alert_has_correct_trigger_type(self):
        """Alert should have trigger_type='llm_critical_finding'."""
        mock_db = _make_mock_db()
        _run(
            self.service._notify_analyst_of_failure(
                self.entity_id, "API error", mock_db
            )
        )
        alert = mock_db.add.call_args[0][0]
        assert alert.trigger_type == "llm_critical_finding"

    def test_alert_references_entity(self):
        """Alert should include entity_id in entity_references."""
        mock_db = _make_mock_db()
        _run(
            self.service._notify_analyst_of_failure(
                self.entity_id, "Timeout", mock_db
            )
        )
        alert = mock_db.add.call_args[0][0]
        assert self.entity_id in alert.entity_references

    def test_alert_title_contains_entity_id(self):
        """Alert title should mention the entity ID."""
        mock_db = _make_mock_db()
        _run(
            self.service._notify_analyst_of_failure(
                self.entity_id, "Error", mock_db
            )
        )
        alert = mock_db.add.call_args[0][0]
        assert str(self.entity_id) in alert.title

    def test_alert_summary_contains_error(self):
        """Alert summary should include the error message."""
        mock_db = _make_mock_db()
        _run(
            self.service._notify_analyst_of_failure(
                self.entity_id, "Rate limit exceeded", mock_db
            )
        )
        alert = mock_db.add.call_args[0][0]
        assert "Rate limit exceeded" in alert.summary

    def test_handles_db_failure_gracefully(self):
        """Should not raise if alert creation fails."""
        mock_db = _make_mock_db()
        mock_db.flush.side_effect = Exception("DB unavailable")
        # Should not raise
        _run(
            self.service._notify_analyst_of_failure(
                self.entity_id, "Error", mock_db
            )
        )


# ============================================================
# Tests for _truncate_to_max_words
# ============================================================


class TestTruncateToMaxWords:
    """Tests for word count truncation."""

    def test_short_text_unchanged(self):
        """Text with fewer than 500 words should remain unchanged."""
        text = "Hello world this is a test"
        result = ThreatContextService._truncate_to_max_words(text)
        assert result == text

    def test_exactly_500_words_unchanged(self):
        """Text with exactly 500 words should remain unchanged."""
        text = " ".join(["word"] * 500)
        result = ThreatContextService._truncate_to_max_words(text)
        assert len(result.split()) == 500

    def test_over_500_words_truncated(self):
        """Text with more than 500 words should be truncated."""
        text = " ".join(["word"] * 700)
        result = ThreatContextService._truncate_to_max_words(text)
        assert len(result.split()) == 500

    def test_empty_text_returns_empty(self):
        """Empty text should return empty."""
        result = ThreatContextService._truncate_to_max_words("")
        assert result == ""


# ============================================================
# Tests for _build_prompt
# ============================================================


class TestBuildPrompt:
    """Tests for prompt construction."""

    def setup_method(self):
        """Set up service."""
        self.mock_caller = AsyncMock()
        self.service = ThreatContextService(llm_caller=self.mock_caller)
        self.entity_id = uuid.uuid4()

    def test_prompt_contains_entity_id(self):
        """Prompt should contain the entity ID."""
        event = _make_score_change_event()
        prompt = self.service._build_prompt(self.entity_id, event, [])
        assert str(self.entity_id) in prompt

    def test_prompt_contains_score_change(self):
        """Prompt should contain previous and new scores."""
        event = _make_score_change_event(previous_score=45, new_score=92)
        prompt = self.service._build_prompt(self.entity_id, event, [])
        assert "45" in prompt
        assert "92" in prompt

    def test_prompt_contains_max_word_instruction(self):
        """Prompt should instruct LLM to limit to 500 words."""
        event = _make_score_change_event()
        prompt = self.service._build_prompt(self.entity_id, event, [])
        assert "500" in prompt

    def test_prompt_includes_activity_data(self):
        """Prompt should include recent activity data when available."""
        event = _make_score_change_event()
        activity = [
            {
                "entity_text": "Test Entity",
                "entity_type": "Person",
                "confidence": 0.95,
                "extracted_at": "2024-01-01T00:00:00",
                "source_type": "news",
                "title": "Breaking News Article",
                "source_url": "https://example.com",
                "publication_date": "2024-01-01T00:00:00",
            }
        ]
        prompt = self.service._build_prompt(self.entity_id, event, activity)
        assert "Breaking News Article" in prompt
        assert "news" in prompt

    def test_prompt_with_no_activity(self):
        """Prompt should handle empty activity data gracefully."""
        event = _make_score_change_event()
        prompt = self.service._build_prompt(self.entity_id, event, [])
        assert "No recent activity data available" in prompt

    def test_prompt_contains_contributing_factors(self):
        """Prompt should include top contributing factors."""
        event = _make_score_change_event()
        prompt = self.service._build_prompt(self.entity_id, event, [])
        assert "behavioral_patterns" in prompt
        assert "Unusual communication pattern" in prompt


# ============================================================
# Tests for LLMRetryExhaustedError
# ============================================================


class TestLLMRetryExhaustedError:
    """Tests for the custom exception."""

    def test_is_exception(self):
        """Should be a subclass of Exception."""
        assert issubclass(LLMRetryExhaustedError, Exception)

    def test_contains_message(self):
        """Should carry the error message."""
        err = LLMRetryExhaustedError("Test failure after 5 attempts")
        assert "5 attempts" in str(err)
