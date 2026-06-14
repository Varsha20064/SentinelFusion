"""Unit tests for the ThreatScorer service.

Tests cover:
- Default weight configuration
- Custom weight configuration and validation
- Score computation with full data
- Score computation with partial data
- Insufficient data handling (< 2 categories)
- Temporal decay computation
- Score clamping to [0, 100]
- ScoringFactor and ThreatScoreResult dataclass behavior

Requirements traced: 8.1, 8.2, 8.7
"""

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from app.services.scoring.threat_scorer import (
    IndicatorCategory,
    ScoringFactor,
    ScoringWeightConfig,
    ThreatScoreResult,
    ThreatScorer,
)


# ============================================================
# ScoringWeightConfig tests
# ============================================================


class TestScoringWeightConfig:
    """Tests for the ScoringWeightConfig dataclass."""

    def test_default_weights_sum_to_100(self) -> None:
        """Default weight configuration sums to 100%."""
        config = ScoringWeightConfig()
        assert abs(config.total_weight() - 100.0) < 0.01

    def test_default_weights_values(self) -> None:
        """Default weights match spec: 25, 25, 20, 15, 15."""
        config = ScoringWeightConfig()
        assert config.behavioral_patterns == 25.0
        assert config.relationship_network == 25.0
        assert config.historical_activity == 20.0
        assert config.source_reliability == 15.0
        assert config.temporal_recency == 15.0

    def test_custom_weights_valid(self) -> None:
        """Custom weights that sum to 100% are accepted."""
        config = ScoringWeightConfig(
            behavioral_patterns=30.0,
            relationship_network=30.0,
            historical_activity=20.0,
            source_reliability=10.0,
            temporal_recency=10.0,
        )
        assert abs(config.total_weight() - 100.0) < 0.01

    def test_custom_weights_invalid_sum(self) -> None:
        """Custom weights that don't sum to 100% raise ValueError."""
        with pytest.raises(ValueError, match="Weights must sum to 100%"):
            ScoringWeightConfig(
                behavioral_patterns=30.0,
                relationship_network=30.0,
                historical_activity=30.0,
                source_reliability=30.0,
                temporal_recency=30.0,
            )

    def test_negative_weight_raises_error(self) -> None:
        """Negative weights raise ValueError."""
        with pytest.raises(ValueError):
            ScoringWeightConfig(
                behavioral_patterns=-10.0,
                relationship_network=40.0,
                historical_activity=30.0,
                source_reliability=20.0,
                temporal_recency=20.0,
            )

    def test_get_weight_for_each_category(self) -> None:
        """get_weight returns correct weight for each category."""
        config = ScoringWeightConfig()
        assert config.get_weight(IndicatorCategory.BEHAVIORAL_PATTERNS) == 25.0
        assert config.get_weight(IndicatorCategory.RELATIONSHIP_NETWORK) == 25.0
        assert config.get_weight(IndicatorCategory.HISTORICAL_ACTIVITY) == 20.0
        assert config.get_weight(IndicatorCategory.SOURCE_RELIABILITY) == 15.0
        assert config.get_weight(IndicatorCategory.TEMPORAL_RECENCY) == 15.0


# ============================================================
# Temporal Decay tests
# ============================================================


class TestTemporalDecay:
    """Tests for the temporal decay computation."""

    def setup_method(self) -> None:
        """Set up scorer with default config."""
        self.scorer = ThreatScorer(lookback_days=90)
        self.now = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    def test_current_event_has_full_decay(self) -> None:
        """An event at the reference time has decay=1.0."""
        decay = self.scorer.compute_temporal_decay(self.now, self.now)
        assert decay == 1.0

    def test_none_timestamp_returns_full_decay(self) -> None:
        """A None timestamp is treated as current (decay=1.0)."""
        decay = self.scorer.compute_temporal_decay(None, self.now)
        assert decay == 1.0

    def test_event_at_lookback_boundary_has_zero_decay(self) -> None:
        """An event exactly at the lookback boundary has decay=0.0."""
        event_time = self.now - timedelta(days=90)
        decay = self.scorer.compute_temporal_decay(event_time, self.now)
        assert decay == 0.0

    def test_event_beyond_lookback_has_zero_decay(self) -> None:
        """An event older than the lookback window has decay=0.0."""
        event_time = self.now - timedelta(days=120)
        decay = self.scorer.compute_temporal_decay(event_time, self.now)
        assert decay == 0.0

    def test_event_at_half_lookback(self) -> None:
        """An event at half the lookback window has decay~0.5."""
        event_time = self.now - timedelta(days=45)
        decay = self.scorer.compute_temporal_decay(event_time, self.now)
        assert abs(decay - 0.5) < 0.01

    def test_future_event_has_full_decay(self) -> None:
        """A future event gets full weight (decay=1.0)."""
        event_time = self.now + timedelta(days=5)
        decay = self.scorer.compute_temporal_decay(event_time, self.now)
        assert decay == 1.0

    def test_linear_decay_progression(self) -> None:
        """Decay decreases linearly with age."""
        decays = []
        for days in [0, 30, 60, 90]:
            event_time = self.now - timedelta(days=days)
            decays.append(self.scorer.compute_temporal_decay(event_time, self.now))
        # Should be 1.0, ~0.667, ~0.333, 0.0
        assert decays[0] == 1.0
        assert abs(decays[1] - 2 / 3) < 0.01
        assert abs(decays[2] - 1 / 3) < 0.01
        assert decays[3] == 0.0

    def test_custom_lookback_window(self) -> None:
        """Custom lookback_days affects decay calculation."""
        scorer = ThreatScorer(lookback_days=30)
        # 15 days ago with 30-day window = 0.5 decay
        event_time = self.now - timedelta(days=15)
        decay = scorer.compute_temporal_decay(event_time, self.now)
        assert abs(decay - 0.5) < 0.01

    def test_naive_timestamp_treated_as_utc(self) -> None:
        """A naive (no timezone) timestamp is treated as UTC."""
        naive_time = datetime(2024, 6, 1, 12, 0, 0)
        aware_ref = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        decay = self.scorer.compute_temporal_decay(naive_time, aware_ref)
        assert decay == 1.0


# ============================================================
# Score Computation tests
# ============================================================


class TestComputeScore:
    """Tests for the compute_score method."""

    def setup_method(self) -> None:
        """Set up scorer and entity ID."""
        self.scorer = ThreatScorer()
        self.entity_id = uuid.uuid4()
        self.now = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    def test_all_categories_max_value(self) -> None:
        """All categories at max value (1.0) produces score=100."""
        indicator_data = {
            "behavioral_patterns": 1.0,
            "relationship_network": 1.0,
            "historical_activity": 1.0,
            "source_reliability": 1.0,
            "temporal_recency": 1.0,
        }
        result = self.scorer.compute_score(self.entity_id, indicator_data, self.now)
        assert result.score == 100
        assert result.scoring_status == "scored"

    def test_all_categories_zero_value(self) -> None:
        """All categories at zero value produces score=0."""
        indicator_data = {
            "behavioral_patterns": 0.0,
            "relationship_network": 0.0,
            "historical_activity": 0.0,
            "source_reliability": 0.0,
            "temporal_recency": 0.0,
        }
        result = self.scorer.compute_score(self.entity_id, indicator_data, self.now)
        assert result.score == 0
        assert result.scoring_status == "scored"

    def test_partial_categories_computes_score(self) -> None:
        """With 3 categories having data, computes weighted score."""
        indicator_data = {
            "behavioral_patterns": 0.8,
            "relationship_network": 0.6,
            "historical_activity": 0.4,
        }
        result = self.scorer.compute_score(self.entity_id, indicator_data, self.now)
        # Expected: 0.8*25/100 + 0.6*25/100 + 0.4*20/100 = 0.20 + 0.15 + 0.08 = 0.43 → 43
        expected = round((0.8 * 25 + 0.6 * 25 + 0.4 * 20) / 100 * 100)
        assert result.score == expected
        assert result.scoring_status == "scored"

    def test_insufficient_data_zero_categories(self) -> None:
        """Empty indicator data results in insufficient_data."""
        result = self.scorer.compute_score(self.entity_id, {}, self.now)
        assert result.score == 0
        assert result.scoring_status == "insufficient_data"

    def test_insufficient_data_one_category(self) -> None:
        """Only one category with data results in insufficient_data."""
        indicator_data = {"behavioral_patterns": 0.9}
        result = self.scorer.compute_score(self.entity_id, indicator_data, self.now)
        assert result.score == 0
        assert result.scoring_status == "insufficient_data"

    def test_two_categories_is_sufficient(self) -> None:
        """Two categories with data is sufficient for scoring."""
        indicator_data = {
            "behavioral_patterns": 0.5,
            "relationship_network": 0.5,
        }
        result = self.scorer.compute_score(self.entity_id, indicator_data, self.now)
        assert result.scoring_status == "scored"
        assert result.score > 0

    def test_dict_format_indicator_data(self) -> None:
        """Indicator data in dict format with value and description."""
        indicator_data = {
            "behavioral_patterns": {
                "value": 0.7,
                "description": "High frequency deviation",
            },
            "relationship_network": {
                "value": 0.5,
                "description": "Moderate connections to threats",
            },
            "source_reliability": {
                "value": 0.9,
                "description": "High reliability sources",
            },
        }
        result = self.scorer.compute_score(self.entity_id, indicator_data, self.now)
        assert result.scoring_status == "scored"
        # Verify descriptions are captured
        descs = [f.description for f in result.contributing_factors]
        assert "High frequency deviation" in descs

    def test_temporal_decay_applied(self) -> None:
        """Temporal decay reduces contribution of older indicators."""
        # Fresh data (no decay)
        fresh_data = {
            "behavioral_patterns": {"value": 1.0, "timestamp": self.now},
            "relationship_network": {"value": 1.0, "timestamp": self.now},
        }
        fresh_result = self.scorer.compute_score(self.entity_id, fresh_data, self.now)

        # Old data (45 days old, ~0.5 decay)
        old_time = self.now - timedelta(days=45)
        old_data = {
            "behavioral_patterns": {"value": 1.0, "timestamp": old_time},
            "relationship_network": {"value": 1.0, "timestamp": old_time},
        }
        old_result = self.scorer.compute_score(self.entity_id, old_data, self.now)

        # Old data should produce a lower score
        assert old_result.score < fresh_result.score

    def test_score_clamped_to_100(self) -> None:
        """Score is clamped to maximum of 100."""
        # Even with values at 1.0, score should not exceed 100
        indicator_data = {
            "behavioral_patterns": 1.0,
            "relationship_network": 1.0,
            "historical_activity": 1.0,
            "source_reliability": 1.0,
            "temporal_recency": 1.0,
        }
        result = self.scorer.compute_score(self.entity_id, indicator_data, self.now)
        assert result.score <= 100

    def test_score_clamped_to_0(self) -> None:
        """Score is clamped to minimum of 0."""
        indicator_data = {
            "behavioral_patterns": 0.0,
            "relationship_network": 0.0,
            "historical_activity": 0.0,
            "source_reliability": 0.0,
            "temporal_recency": 0.0,
        }
        result = self.scorer.compute_score(self.entity_id, indicator_data, self.now)
        assert result.score >= 0

    def test_raw_value_clamped_to_unit_range(self) -> None:
        """Raw values outside [0, 1] are clamped."""
        indicator_data = {
            "behavioral_patterns": 1.5,  # Should be clamped to 1.0
            "relationship_network": -0.5,  # Should be clamped to 0.0
        }
        result = self.scorer.compute_score(self.entity_id, indicator_data, self.now)
        assert result.scoring_status == "scored"
        # behavioral_patterns factor should have raw_value=1.0
        bp_factor = next(
            f
            for f in result.contributing_factors
            if f.category == IndicatorCategory.BEHAVIORAL_PATTERNS
        )
        assert bp_factor.raw_value == 1.0
        # relationship_network factor should have raw_value=0.0
        rn_factor = next(
            f
            for f in result.contributing_factors
            if f.category == IndicatorCategory.RELATIONSHIP_NETWORK
        )
        assert rn_factor.raw_value == 0.0

    def test_entity_id_preserved_in_result(self) -> None:
        """The entity_id is correctly preserved in the result."""
        indicator_data = {
            "behavioral_patterns": 0.5,
            "relationship_network": 0.5,
        }
        result = self.scorer.compute_score(self.entity_id, indicator_data, self.now)
        assert result.entity_id == self.entity_id

    def test_contributing_factors_populated(self) -> None:
        """Contributing factors list is populated with correct data."""
        indicator_data = {
            "behavioral_patterns": 0.8,
            "relationship_network": 0.6,
            "source_reliability": 0.4,
        }
        result = self.scorer.compute_score(self.entity_id, indicator_data, self.now)
        assert len(result.contributing_factors) == 3
        categories = {f.category for f in result.contributing_factors}
        assert IndicatorCategory.BEHAVIORAL_PATTERNS in categories
        assert IndicatorCategory.RELATIONSHIP_NETWORK in categories
        assert IndicatorCategory.SOURCE_RELIABILITY in categories

    def test_custom_weight_config(self) -> None:
        """Custom weight configuration affects score computation."""
        # All weight on behavioral_patterns
        config = ScoringWeightConfig(
            behavioral_patterns=60.0,
            relationship_network=10.0,
            historical_activity=10.0,
            source_reliability=10.0,
            temporal_recency=10.0,
        )
        scorer = ThreatScorer(weight_config=config)
        indicator_data = {
            "behavioral_patterns": 1.0,
            "relationship_network": 0.0,
            "historical_activity": 0.0,
            "source_reliability": 0.0,
            "temporal_recency": 0.0,
        }
        result = scorer.compute_score(self.entity_id, indicator_data, self.now)
        # Should be 1.0 * 60/100 * 100 = 60
        assert result.score == 60

    def test_none_values_treated_as_no_data(self) -> None:
        """None values in indicator_data are treated as missing."""
        indicator_data = {
            "behavioral_patterns": 0.8,
            "relationship_network": None,
            "historical_activity": 0.4,
        }
        result = self.scorer.compute_score(self.entity_id, indicator_data, self.now)
        assert result.scoring_status == "scored"
        # Only 2 factors should be counted
        assert len(result.contributing_factors) == 2

    def test_invalid_data_type_skipped(self) -> None:
        """Non-numeric, non-dict data types are skipped."""
        indicator_data = {
            "behavioral_patterns": "invalid",
            "relationship_network": 0.5,
            "source_reliability": 0.5,
        }
        result = self.scorer.compute_score(self.entity_id, indicator_data, self.now)
        # "invalid" string should be skipped, leaving 2 categories
        assert result.scoring_status == "scored"
        assert len(result.contributing_factors) == 2


# ============================================================
# ThreatScoreResult tests
# ============================================================


class TestThreatScoreResult:
    """Tests for ThreatScoreResult serialization."""

    def test_to_dict_serialization(self) -> None:
        """to_dict produces correct JSON-serializable output."""
        entity_id = uuid.uuid4()
        factors = [
            ScoringFactor(
                category=IndicatorCategory.BEHAVIORAL_PATTERNS,
                raw_value=0.8,
                weight=25.0,
                contribution=0.2,
                description="Test factor",
            )
        ]
        result = ThreatScoreResult(
            entity_id=entity_id,
            score=75,
            scoring_status="scored",
            contributing_factors=factors,
        )
        d = result.to_dict()
        assert d["entity_id"] == str(entity_id)
        assert d["score"] == 75
        assert d["scoring_status"] == "scored"
        assert len(d["contributing_factors"]) == 1
        assert d["contributing_factors"][0]["category"] == "behavioral_patterns"
        assert d["contributing_factors"][0]["raw_value"] == 0.8


# ============================================================
# Integration-style tests
# ============================================================


class TestThreatScorerIntegration:
    """Integration-style tests combining multiple features."""

    def test_full_scoring_pipeline(self) -> None:
        """Complete scoring pipeline with all categories and temporal decay."""
        scorer = ThreatScorer(lookback_days=90)
        entity_id = uuid.uuid4()
        now = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

        indicator_data = {
            "behavioral_patterns": {
                "value": 0.9,
                "timestamp": now - timedelta(days=5),
                "description": "Frequent deviation from baseline",
            },
            "relationship_network": {
                "value": 0.7,
                "timestamp": now - timedelta(days=10),
                "description": "Connected to 3 flagged entities",
            },
            "historical_activity": {
                "value": 0.5,
                "timestamp": now - timedelta(days=30),
                "description": "Moderate historical involvement",
            },
            "source_reliability": {
                "value": 0.8,
                "timestamp": now,
                "description": "High reliability sources",
            },
            "temporal_recency": {
                "value": 0.6,
                "timestamp": now - timedelta(days=60),
                "description": "Recent activity detected",
            },
        }

        result = scorer.compute_score(entity_id, indicator_data, now)

        assert result.entity_id == entity_id
        assert result.scoring_status == "scored"
        assert 0 <= result.score <= 100
        assert len(result.contributing_factors) == 5

        # Verify factors are ordered by category enum order
        factor_categories = [f.category for f in result.contributing_factors]
        assert IndicatorCategory.BEHAVIORAL_PATTERNS in factor_categories
        assert IndicatorCategory.TEMPORAL_RECENCY in factor_categories

    def test_scoring_with_mixed_fresh_and_stale_data(self) -> None:
        """Mix of fresh and stale data correctly applies decay."""
        scorer = ThreatScorer(lookback_days=90)
        entity_id = uuid.uuid4()
        now = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

        indicator_data = {
            "behavioral_patterns": {
                "value": 1.0,
                "timestamp": now,  # Fresh: decay=1.0
            },
            "relationship_network": {
                "value": 1.0,
                "timestamp": now - timedelta(days=90),  # At boundary: decay=0.0
            },
            "historical_activity": {
                "value": 1.0,
                "timestamp": now - timedelta(days=45),  # Half: decay≈0.5
            },
        }

        result = scorer.compute_score(entity_id, indicator_data, now)

        # behavioral: 1.0 * 1.0 * 25/100 = 0.25
        # relationship: 1.0 * 0.0 * 25/100 = 0.0
        # historical: 1.0 * 0.5 * 20/100 = 0.10
        # Total = 0.35, score = 35
        assert result.scoring_status == "scored"
        assert result.score == 35

    def test_lookback_days_configurable(self) -> None:
        """Different lookback_days values change scoring behavior."""
        entity_id = uuid.uuid4()
        now = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

        indicator_data = {
            "behavioral_patterns": {
                "value": 1.0,
                "timestamp": now - timedelta(days=30),
            },
            "relationship_network": {
                "value": 1.0,
                "timestamp": now - timedelta(days=30),
            },
        }

        # With 90-day window: 30 days → decay ≈ 0.667
        scorer_90 = ThreatScorer(lookback_days=90)
        result_90 = scorer_90.compute_score(entity_id, indicator_data, now)

        # With 30-day window: 30 days → decay = 0.0
        scorer_30 = ThreatScorer(lookback_days=30)
        result_30 = scorer_30.compute_score(entity_id, indicator_data, now)

        # 90-day window should produce higher score since data is still within window
        assert result_90.score > result_30.score
