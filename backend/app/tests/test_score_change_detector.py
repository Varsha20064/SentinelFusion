"""Unit tests for the ScoreChangeDetector service.

Tests cover:
- score_entity: score computation, storage, change detection
- explain_score: breakdown generation with percentages
- recalculate_connected_entities: Neo4j query and cascade
- Edge cases: no previous score, small changes, timeout handling

Requirements traced: 8.3, 8.4, 8.5
"""

import asyncio
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.scoring.threat_scorer import (
    IndicatorCategory,
    ScoringFactor,
    ScoringWeightConfig,
    ThreatScoreResult,
    ThreatScorer,
)
from app.services.scoring.score_change_detector import (
    EXPLAIN_TIMEOUT_SECONDS,
    MAX_TOP_FACTORS,
    RECALCULATE_TIMEOUT_SECONDS,
    SCORE_CHANGE_THRESHOLD,
    ScoreChangeDetector,
)


# ============================================================
# Helper fixtures and utilities
# ============================================================


def _run(coro):
    """Run an async coroutine synchronously for test compatibility."""
    return asyncio.run(coro)


def make_indicator_data(
    behavioral: float = 0.8,
    relationship: float = 0.6,
    historical: float = 0.5,
    source: float = 0.7,
    temporal: float = 0.4,
) -> dict:
    """Create a standard indicator data dict for testing."""
    return {
        "behavioral_patterns": behavioral,
        "relationship_network": relationship,
        "historical_activity": historical,
        "source_reliability": source,
        "temporal_recency": temporal,
    }


# ============================================================
# ScoreChangeDetector initialization tests
# ============================================================


class TestScoreChangeDetectorInit:
    """Tests for ScoreChangeDetector initialization."""

    def test_default_initialization(self) -> None:
        """Detector initializes with default ThreatScorer."""
        detector = ScoreChangeDetector()
        assert detector._scorer is not None
        assert isinstance(detector._scorer, ThreatScorer)

    def test_custom_scorer(self) -> None:
        """Detector accepts a custom ThreatScorer instance."""
        custom_scorer = ThreatScorer(lookback_days=30)
        detector = ScoreChangeDetector(scorer=custom_scorer)
        assert detector._scorer is custom_scorer

    def test_custom_neo4j_read_fn(self) -> None:
        """Detector accepts a custom Neo4j read function."""
        mock_fn = AsyncMock()
        detector = ScoreChangeDetector(neo4j_read_fn=mock_fn)
        assert detector._neo4j_read_fn is mock_fn


# ============================================================
# score_entity tests
# ============================================================


class TestScoreEntity:
    """Tests for the score_entity method."""

    def setup_method(self) -> None:
        """Set up detector and entity ID."""
        self.detector = ScoreChangeDetector()
        self.entity_id = uuid.uuid4()

    def test_computes_score(self) -> None:
        """score_entity returns a valid ThreatScoreResult."""
        indicator_data = make_indicator_data()
        result = _run(
            self.detector.score_entity(self.entity_id, indicator_data)
        )
        assert isinstance(result, ThreatScoreResult)
        assert result.entity_id == self.entity_id
        assert 0 <= result.score <= 100
        assert result.scoring_status == "scored"

    def test_insufficient_data(self) -> None:
        """score_entity handles insufficient data correctly."""
        indicator_data = {"behavioral_patterns": 0.8}
        result = _run(
            self.detector.score_entity(self.entity_id, indicator_data)
        )
        assert result.score == 0
        assert result.scoring_status == "insufficient_data"

    def test_stores_score_in_db(self) -> None:
        """score_entity calls store and previous score methods with DB."""
        db = MagicMock()
        indicator_data = make_indicator_data()

        mock_prev = AsyncMock(return_value=None)
        mock_store = AsyncMock()

        with patch.object(
            self.detector, "_get_previous_score", new=mock_prev
        ), patch.object(
            self.detector, "_store_score", new=mock_store
        ):
            result = _run(
                self.detector.score_entity(
                    self.entity_id, indicator_data, db=db
                )
            )
            mock_prev.assert_called_once()
            mock_store.assert_called_once()

    def test_detects_large_score_change(self) -> None:
        """score_entity records history when change > 10 points."""
        db = MagicMock()
        indicator_data = make_indicator_data(
            behavioral=0.9,
            relationship=0.8,
            historical=0.7,
            source=0.6,
            temporal=0.5,
        )

        mock_prev = AsyncMock(return_value=20)
        mock_store = AsyncMock()
        mock_record = AsyncMock()

        with patch.object(
            self.detector, "_get_previous_score", new=mock_prev
        ), patch.object(
            self.detector, "_store_score", new=mock_store
        ), patch.object(
            self.detector, "_record_score_change", new=mock_record
        ):
            result = _run(
                self.detector.score_entity(
                    self.entity_id, indicator_data, db=db
                )
            )
            # Score should be significantly higher than 20
            assert result.score > 30
            # Change > 10 so history should be recorded
            mock_record.assert_called_once()
            call_kwargs = mock_record.call_args[1]
            assert call_kwargs["previous_score"] == 20
            assert call_kwargs["new_score"] == result.score
            assert call_kwargs["change_magnitude"] == abs(
                result.score - 20
            )

    def test_no_history_for_small_change(self) -> None:
        """score_entity does NOT record history when change <= 10 points."""
        db = MagicMock()
        # Use low values to get a score close to 0
        indicator_data = make_indicator_data(
            behavioral=0.05,
            relationship=0.05,
            historical=0.05,
            source=0.05,
            temporal=0.05,
        )

        mock_prev = AsyncMock(return_value=3)
        mock_store = AsyncMock()
        mock_record = AsyncMock()

        with patch.object(
            self.detector, "_get_previous_score", new=mock_prev
        ), patch.object(
            self.detector, "_store_score", new=mock_store
        ), patch.object(
            self.detector, "_record_score_change", new=mock_record
        ):
            result = _run(
                self.detector.score_entity(
                    self.entity_id, indicator_data, db=db
                )
            )
            # Score should be ~5, change from 3 is ~2 (<=10)
            assert abs(result.score - 3) <= SCORE_CHANGE_THRESHOLD
            mock_record.assert_not_called()

    def test_no_history_when_no_previous_score(self) -> None:
        """score_entity does NOT record history for first-time scoring."""
        db = MagicMock()
        indicator_data = make_indicator_data()

        mock_prev = AsyncMock(return_value=None)
        mock_store = AsyncMock()
        mock_record = AsyncMock()

        with patch.object(
            self.detector, "_get_previous_score", new=mock_prev
        ), patch.object(
            self.detector, "_store_score", new=mock_store
        ), patch.object(
            self.detector, "_record_score_change", new=mock_record
        ):
            _run(
                self.detector.score_entity(
                    self.entity_id, indicator_data, db=db
                )
            )
            mock_record.assert_not_called()

    def test_top_factors_limited_to_5(self) -> None:
        """Top factors in history are limited to MAX_TOP_FACTORS (5)."""
        factors = [
            ScoringFactor(
                category=cat,
                raw_value=0.8,
                weight=20.0,
                contribution=0.16,
                description=f"Factor {cat.value}",
            )
            for cat in IndicatorCategory
        ]
        top = ScoreChangeDetector._get_top_factors(factors)
        assert len(top) == MAX_TOP_FACTORS

    def test_top_factors_sorted_by_contribution(self) -> None:
        """Top factors are sorted by absolute contribution magnitude."""
        factors = [
            ScoringFactor(
                category=IndicatorCategory.BEHAVIORAL_PATTERNS,
                raw_value=0.9,
                weight=25.0,
                contribution=0.225,
                description="High",
            ),
            ScoringFactor(
                category=IndicatorCategory.TEMPORAL_RECENCY,
                raw_value=0.1,
                weight=15.0,
                contribution=0.015,
                description="Low",
            ),
            ScoringFactor(
                category=IndicatorCategory.RELATIONSHIP_NETWORK,
                raw_value=0.5,
                weight=25.0,
                contribution=0.125,
                description="Medium",
            ),
        ]
        top = ScoreChangeDetector._get_top_factors(factors)
        contributions = [f["contribution"] for f in top]
        assert contributions == sorted(contributions, reverse=True)


# ============================================================
# explain_score tests
# ============================================================


class TestExplainScore:
    """Tests for the explain_score method."""

    def setup_method(self) -> None:
        """Set up detector."""
        self.detector = ScoreChangeDetector()
        self.entity_id = uuid.uuid4()

    def test_returns_breakdown(self) -> None:
        """explain_score returns a proper breakdown dictionary."""
        mock_score_data = {
            "score": 65,
            "scoring_status": "scored",
            "contributing_factors": [
                {
                    "category": "behavioral_patterns",
                    "raw_value": 0.8,
                    "weight": 25.0,
                    "contribution": 0.20,
                    "description": "High deviation",
                },
                {
                    "category": "relationship_network",
                    "raw_value": 0.6,
                    "weight": 25.0,
                    "contribution": 0.15,
                    "description": "Moderate connections",
                },
            ],
            "computed_at": datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc),
        }

        mock_load = AsyncMock(return_value=mock_score_data)
        with patch.object(
            self.detector, "_load_latest_score", new=mock_load
        ):
            result = _run(
                self.detector.explain_score(self.entity_id, db=None)
            )

        assert result["entity_id"] == str(self.entity_id)
        assert result["score"] == 65
        assert result["scoring_status"] == "scored"
        assert result["total_score"] == 65
        assert len(result["breakdown"]) == 2

    def test_breakdown_percentages_sum_to_100(self) -> None:
        """Breakdown percentages sum to approximately 100%."""
        mock_score_data = {
            "score": 75,
            "scoring_status": "scored",
            "contributing_factors": [
                {
                    "category": "behavioral_patterns",
                    "raw_value": 0.9,
                    "weight": 25.0,
                    "contribution": 0.225,
                    "description": "BP",
                },
                {
                    "category": "relationship_network",
                    "raw_value": 0.7,
                    "weight": 25.0,
                    "contribution": 0.175,
                    "description": "RN",
                },
                {
                    "category": "historical_activity",
                    "raw_value": 0.5,
                    "weight": 20.0,
                    "contribution": 0.100,
                    "description": "HA",
                },
                {
                    "category": "source_reliability",
                    "raw_value": 0.8,
                    "weight": 15.0,
                    "contribution": 0.120,
                    "description": "SR",
                },
                {
                    "category": "temporal_recency",
                    "raw_value": 0.6,
                    "weight": 15.0,
                    "contribution": 0.090,
                    "description": "TR",
                },
            ],
            "computed_at": datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc),
        }

        mock_load = AsyncMock(return_value=mock_score_data)
        with patch.object(
            self.detector, "_load_latest_score", new=mock_load
        ):
            result = _run(
                self.detector.explain_score(self.entity_id, db=None)
            )

        percentages = [item["percentage"] for item in result["breakdown"]]
        total = sum(percentages)
        assert abs(total - 100.0) < 0.1

    def test_raises_value_error_when_no_score(self) -> None:
        """explain_score raises ValueError when no score exists."""
        mock_load = AsyncMock(return_value=None)
        with patch.object(
            self.detector, "_load_latest_score", new=mock_load
        ):
            with pytest.raises(ValueError, match="No score found"):
                _run(
                    self.detector.explain_score(self.entity_id, db=None)
                )

    def test_breakdown_has_required_fields(self) -> None:
        """Each breakdown entry has all required fields."""
        mock_score_data = {
            "score": 50,
            "scoring_status": "scored",
            "contributing_factors": [
                {
                    "category": "behavioral_patterns",
                    "raw_value": 0.5,
                    "weight": 25.0,
                    "contribution": 0.125,
                    "description": "Test",
                },
            ],
            "computed_at": datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc),
        }

        mock_load = AsyncMock(return_value=mock_score_data)
        with patch.object(
            self.detector, "_load_latest_score", new=mock_load
        ):
            result = _run(
                self.detector.explain_score(self.entity_id, db=None)
            )

        entry = result["breakdown"][0]
        required_fields = {
            "category",
            "raw_value",
            "weight",
            "contribution",
            "percentage",
            "description",
        }
        assert required_fields.issubset(entry.keys())

    def test_explain_empty_factors(self) -> None:
        """explain_score handles empty contributing_factors gracefully."""
        mock_score_data = {
            "score": 0,
            "scoring_status": "insufficient_data",
            "contributing_factors": [],
            "computed_at": datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc),
        }

        mock_load = AsyncMock(return_value=mock_score_data)
        with patch.object(
            self.detector, "_load_latest_score", new=mock_load
        ):
            result = _run(
                self.detector.explain_score(self.entity_id, db=None)
            )

        assert result["score"] == 0
        assert result["breakdown"] == []


# ============================================================
# recalculate_connected_entities tests
# ============================================================


class TestRecalculateConnectedEntities:
    """Tests for the recalculate_connected_entities method."""

    def setup_method(self) -> None:
        """Set up detector with mocked Neo4j."""
        self.neo4j_read_fn = AsyncMock()
        self.detector = ScoreChangeDetector(
            neo4j_read_fn=self.neo4j_read_fn
        )
        self.entity_id = uuid.uuid4()

    def test_queries_neo4j_for_connected_entities(self) -> None:
        """Queries Neo4j with correct Cypher pattern."""
        self.neo4j_read_fn.return_value = []

        _run(
            self.detector.recalculate_connected_entities(
                self.entity_id, db=None
            )
        )

        self.neo4j_read_fn.assert_called_once()
        call_args = self.neo4j_read_fn.call_args
        query = call_args[0][0]
        params = call_args[0][1]
        assert "MATCH" in query
        assert "entity_id" in query
        assert params["entity_id"] == str(self.entity_id)

    def test_returns_recalculated_ids(self) -> None:
        """Returns list of recalculated entity IDs."""
        connected_id = str(uuid.uuid4())
        self.neo4j_read_fn.return_value = [
            {"entity_id": connected_id}
        ]

        mock_score = AsyncMock(
            return_value=ThreatScoreResult(
                entity_id=uuid.UUID(connected_id),
                score=50,
                scoring_status="scored",
            )
        )
        with patch.object(
            self.detector, "score_entity", new=mock_score
        ):
            result = _run(
                self.detector.recalculate_connected_entities(
                    self.entity_id, db=None
                )
            )

        assert connected_id in result

    def test_returns_empty_when_no_connections(self) -> None:
        """Returns empty list when no connected entities exist."""
        self.neo4j_read_fn.return_value = []

        result = _run(
            self.detector.recalculate_connected_entities(
                self.entity_id, db=None
            )
        )

        assert result == []

    def test_returns_empty_when_no_neo4j_fn(self) -> None:
        """Returns empty list when no neo4j_read_fn configured."""
        detector = ScoreChangeDetector(neo4j_read_fn=None)

        result = _run(
            detector.recalculate_connected_entities(
                self.entity_id, db=None
            )
        )

        assert result == []

    def test_uses_indicator_data_fn(self) -> None:
        """Uses indicator_data_fn to get data for connected entities."""
        connected_id = str(uuid.uuid4())
        self.neo4j_read_fn.return_value = [
            {"entity_id": connected_id}
        ]

        indicator_fn = AsyncMock(return_value=make_indicator_data())

        mock_score = AsyncMock(
            return_value=ThreatScoreResult(
                entity_id=uuid.UUID(connected_id),
                score=60,
                scoring_status="scored",
            )
        )
        with patch.object(
            self.detector, "score_entity", new=mock_score
        ):
            _run(
                self.detector.recalculate_connected_entities(
                    self.entity_id,
                    db=None,
                    indicator_data_fn=indicator_fn,
                )
            )

        indicator_fn.assert_called_once_with(uuid.UUID(connected_id))

    def test_handles_multiple_connected_entities(self) -> None:
        """Recalculates scores for multiple connected entities."""
        ids = [str(uuid.uuid4()) for _ in range(5)]
        self.neo4j_read_fn.return_value = [
            {"entity_id": eid} for eid in ids
        ]

        mock_score = AsyncMock(
            return_value=ThreatScoreResult(
                entity_id=uuid.uuid4(),
                score=50,
                scoring_status="scored",
            )
        )
        with patch.object(
            self.detector, "score_entity", new=mock_score
        ):
            result = _run(
                self.detector.recalculate_connected_entities(
                    self.entity_id, db=None
                )
            )

        assert len(result) == 5
        assert mock_score.call_count == 5

    def test_handles_neo4j_query_error(self) -> None:
        """Returns empty list if Neo4j query fails."""
        self.neo4j_read_fn.side_effect = Exception("Neo4j unavailable")

        result = _run(
            self.detector.recalculate_connected_entities(
                self.entity_id, db=None
            )
        )

        assert result == []

    def test_continues_on_individual_entity_failure(self) -> None:
        """Continues recalculating even if one entity fails."""
        id1 = str(uuid.uuid4())
        id2 = str(uuid.uuid4())
        id3 = str(uuid.uuid4())
        self.neo4j_read_fn.return_value = [
            {"entity_id": id1},
            {"entity_id": id2},
            {"entity_id": id3},
        ]

        call_count = [0]

        async def mock_score_entity(eid, data, db=None):
            call_count[0] += 1
            if call_count[0] == 2:
                raise Exception("Score computation failed")
            return ThreatScoreResult(
                entity_id=eid,
                score=50,
                scoring_status="scored",
            )

        with patch.object(
            self.detector, "score_entity", new=mock_score_entity
        ):
            result = _run(
                self.detector.recalculate_connected_entities(
                    self.entity_id, db=None
                )
            )

        # Should have 2 successful recalculations (1st and 3rd)
        assert len(result) == 2


# ============================================================
# Constants and configuration tests
# ============================================================


class TestConstants:
    """Tests for module-level constants."""

    def test_score_change_threshold(self) -> None:
        """Score change threshold is 10 points."""
        assert SCORE_CHANGE_THRESHOLD == 10

    def test_max_top_factors(self) -> None:
        """Max top factors is 5."""
        assert MAX_TOP_FACTORS == 5

    def test_explain_timeout(self) -> None:
        """Explain score timeout is 5 seconds."""
        assert EXPLAIN_TIMEOUT_SECONDS == 5.0

    def test_recalculate_timeout(self) -> None:
        """Recalculate timeout is 120 seconds."""
        assert RECALCULATE_TIMEOUT_SECONDS == 120.0


# ============================================================
# Helper method tests
# ============================================================


class TestHelperMethods:
    """Tests for internal helper methods."""

    def test_serialize_factors(self) -> None:
        """_serialize_factors produces correct dict format."""
        factors = [
            ScoringFactor(
                category=IndicatorCategory.BEHAVIORAL_PATTERNS,
                raw_value=0.8,
                weight=25.0,
                contribution=0.20,
                description="Test BP",
            ),
            ScoringFactor(
                category=IndicatorCategory.RELATIONSHIP_NETWORK,
                raw_value=0.6,
                weight=25.0,
                contribution=0.15,
                description="Test RN",
            ),
        ]
        result = ScoreChangeDetector._serialize_factors(factors)
        assert len(result) == 2
        assert result[0]["category"] == "behavioral_patterns"
        assert result[0]["raw_value"] == 0.8
        assert result[0]["weight"] == 25.0
        assert result[0]["contribution"] == 0.20
        assert result[0]["description"] == "Test BP"

    def test_get_top_factors_with_fewer_than_5(self) -> None:
        """_get_top_factors works when fewer than 5 factors exist."""
        factors = [
            ScoringFactor(
                category=IndicatorCategory.BEHAVIORAL_PATTERNS,
                raw_value=0.8,
                weight=25.0,
                contribution=0.20,
                description="Only one",
            ),
        ]
        top = ScoreChangeDetector._get_top_factors(factors)
        assert len(top) == 1

    def test_get_top_factors_empty(self) -> None:
        """_get_top_factors handles empty list."""
        top = ScoreChangeDetector._get_top_factors([])
        assert top == []
