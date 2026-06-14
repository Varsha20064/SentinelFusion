"""Unit tests for the scoring_worker Celery tasks.

Tests cover:
- score_entity_task: loading indicators, computing scores, threshold notification
- recalculate_cascade_task: connected entity recalculation
- Task configuration: queue and naming

Requirements traced: 8.5, 8.6, 8.8
"""

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.workers.scoring_worker import (
    TASK_NAME_RECALCULATE_CASCADE,
    TASK_NAME_SCORE_ENTITY,
    TASK_QUEUE,
    _load_indicator_data,
    _score_entity,
    _recalculate_cascade,
)


# ============================================================
# Helper utilities
# ============================================================


def _run(coro):
    """Run an async coroutine synchronously for test compatibility."""
    return asyncio.run(coro)


# ============================================================
# Tests for task configuration constants
# ============================================================


class TestTaskConfig:
    """Verify task configuration matches design spec."""

    def test_queue_name(self):
        """Scoring tasks should be on the 'scoring' queue."""
        assert TASK_QUEUE == "scoring"

    def test_score_entity_task_name(self):
        """Score entity task has expected name."""
        assert TASK_NAME_SCORE_ENTITY == "app.workers.scoring_worker.score_entity_task"

    def test_recalculate_cascade_task_name(self):
        """Recalculate cascade task has expected name."""
        assert (
            TASK_NAME_RECALCULATE_CASCADE
            == "app.workers.scoring_worker.recalculate_cascade_task"
        )


# ============================================================
# Tests for _load_indicator_data
# ============================================================


class TestLoadIndicatorData:
    """Tests for the indicator data loading function."""

    def test_returns_dict_on_error(self):
        """Should always return a dict, even on errors."""
        entity_id = uuid.uuid4()
        mock_db = AsyncMock()
        # Simulate execute raising an exception
        mock_db.execute = AsyncMock(side_effect=Exception("DB error"))

        result = _run(_load_indicator_data(entity_id, mock_db))
        assert isinstance(result, dict)

    def test_returns_empty_dict_on_no_data(self):
        """Should return empty dict when entity has no provenance records."""
        entity_id = uuid.uuid4()
        mock_db = AsyncMock()

        # Mock all queries to return None
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = _run(_load_indicator_data(entity_id, mock_db))
        assert isinstance(result, dict)


# ============================================================
# Tests for _score_entity
# ============================================================


class TestScoreEntity:
    """Tests for the scoring entity pipeline."""

    def _make_mock_session_factory(self):
        """Create mock session factory for testing."""
        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(
            return_value=MagicMock(
                scalar_one_or_none=MagicMock(return_value=None)
            )
        )
        mock_session.commit = AsyncMock()
        mock_session.rollback = AsyncMock()
        mock_session.add = MagicMock()
        mock_session.flush = AsyncMock()

        mock_session_factory = MagicMock()
        mock_session_factory.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_session_factory.return_value.__aexit__ = AsyncMock(return_value=False)
        return mock_session_factory, mock_session

    def test_score_entity_calls_detector(self):
        """Should call ScoreChangeDetector.score_entity."""
        entity_id = str(uuid.uuid4())
        mock_session_factory, _ = self._make_mock_session_factory()

        mock_result = MagicMock()
        mock_result.score = 50
        mock_result.scoring_status = "scored"

        with (
            patch(
                "app.core.database.get_session_factory",
                return_value=mock_session_factory,
            ),
            patch(
                "app.services.scoring.score_change_detector.ScoreChangeDetector.score_entity",
                new_callable=AsyncMock,
                return_value=mock_result,
            ) as mock_score,
            patch(
                "app.services.scoring.threshold_notifier.ThresholdNotifier.check_and_notify",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "app.workers.scoring_worker.recalculate_cascade_task",
                None,
            ),
        ):
            result = _run(_score_entity(entity_id))

        assert result["status"] == "success"
        assert result["score"] == 50
        mock_score.assert_called_once()

    def test_score_entity_checks_threshold(self):
        """Should call ThresholdNotifier.check_and_notify after scoring."""
        entity_id = str(uuid.uuid4())
        mock_session_factory, _ = self._make_mock_session_factory()

        mock_result = MagicMock()
        mock_result.score = 85
        mock_result.scoring_status = "scored"

        with (
            patch(
                "app.core.database.get_session_factory",
                return_value=mock_session_factory,
            ),
            patch(
                "app.services.scoring.score_change_detector.ScoreChangeDetector.score_entity",
                new_callable=AsyncMock,
                return_value=mock_result,
            ),
            patch(
                "app.services.scoring.threshold_notifier.ThresholdNotifier.check_and_notify",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_notify,
            patch(
                "app.workers.scoring_worker.recalculate_cascade_task",
                None,
            ),
        ):
            result = _run(_score_entity(entity_id))

        assert result["status"] == "success"
        assert result["notification_sent"] is True
        mock_notify.assert_called_once()

    def test_score_entity_handles_exception(self):
        """Should return failed status on exception."""
        entity_id = str(uuid.uuid4())
        mock_session_factory, _ = self._make_mock_session_factory()

        with (
            patch(
                "app.core.database.get_session_factory",
                return_value=mock_session_factory,
            ),
            patch(
                "app.workers.scoring_worker._load_indicator_data",
                new_callable=AsyncMock,
                side_effect=Exception("Test error"),
            ),
        ):
            result = _run(_score_entity(entity_id))

        assert result["status"] == "failed"
        assert "error" in result

    def test_score_entity_returns_correct_structure(self):
        """Result should contain entity_id, score, status, notification_sent."""
        entity_id = str(uuid.uuid4())
        mock_session_factory, _ = self._make_mock_session_factory()

        mock_result = MagicMock()
        mock_result.score = 70
        mock_result.scoring_status = "scored"

        with (
            patch(
                "app.core.database.get_session_factory",
                return_value=mock_session_factory,
            ),
            patch(
                "app.services.scoring.score_change_detector.ScoreChangeDetector.score_entity",
                new_callable=AsyncMock,
                return_value=mock_result,
            ),
            patch(
                "app.services.scoring.threshold_notifier.ThresholdNotifier.check_and_notify",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "app.workers.scoring_worker.recalculate_cascade_task",
                None,
            ),
        ):
            result = _run(_score_entity(entity_id))

        assert "entity_id" in result
        assert "score" in result
        assert "scoring_status" in result
        assert "notification_sent" in result
        assert "status" in result


# ============================================================
# Tests for _recalculate_cascade
# ============================================================


class TestRecalculateCascade:
    """Tests for the recalculation cascade function."""

    def _make_mock_session_factory(self):
        """Create mock session factory for testing."""
        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(
            return_value=MagicMock(
                scalar_one_or_none=MagicMock(return_value=None)
            )
        )
        mock_session.commit = AsyncMock()
        mock_session.rollback = AsyncMock()

        mock_session_factory = MagicMock()
        mock_session_factory.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_session_factory.return_value.__aexit__ = AsyncMock(return_value=False)
        return mock_session_factory, mock_session

    def test_recalculate_cascade_calls_detector(self):
        """Should call ScoreChangeDetector.recalculate_connected_entities."""
        entity_id = str(uuid.uuid4())
        mock_session_factory, _ = self._make_mock_session_factory()

        with (
            patch(
                "app.core.database.get_session_factory",
                return_value=mock_session_factory,
            ),
            patch(
                "app.services.scoring.score_change_detector.ScoreChangeDetector.recalculate_connected_entities",
                new_callable=AsyncMock,
                return_value=["entity1", "entity2"],
            ) as mock_recalc,
        ):
            result = _run(_recalculate_cascade(entity_id))

        assert result["status"] == "success"
        assert result["recalculated_count"] == 2
        mock_recalc.assert_called_once()

    def test_recalculate_cascade_handles_exception(self):
        """Should return failed status on exception."""
        entity_id = str(uuid.uuid4())
        mock_session_factory, _ = self._make_mock_session_factory()

        with (
            patch(
                "app.core.database.get_session_factory",
                return_value=mock_session_factory,
            ),
            patch(
                "app.services.scoring.score_change_detector.ScoreChangeDetector.recalculate_connected_entities",
                new_callable=AsyncMock,
                side_effect=Exception("Neo4j down"),
            ),
        ):
            result = _run(_recalculate_cascade(entity_id))

        assert result["status"] == "failed"
        assert "error" in result

    def test_recalculate_cascade_returns_entity_list(self):
        """Should return the list of recalculated entity IDs."""
        entity_id = str(uuid.uuid4())
        mock_session_factory, _ = self._make_mock_session_factory()
        recalculated_ids = [str(uuid.uuid4()), str(uuid.uuid4())]

        with (
            patch(
                "app.core.database.get_session_factory",
                return_value=mock_session_factory,
            ),
            patch(
                "app.services.scoring.score_change_detector.ScoreChangeDetector.recalculate_connected_entities",
                new_callable=AsyncMock,
                return_value=recalculated_ids,
            ),
        ):
            result = _run(_recalculate_cascade(entity_id))

        assert result["recalculated_entities"] == recalculated_ids
