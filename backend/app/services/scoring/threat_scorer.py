"""Threat scoring engine for canonical entities.

Computes integer threat scores (0-100) using a weighted linear combination
of indicator categories with temporal decay. Supports configurable weights,
lookback windows, and insufficient data detection.

Requirements traced: 8.1, 8.2, 8.7
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class IndicatorCategory(str, Enum):
    """Indicator categories used in threat score computation."""

    BEHAVIORAL_PATTERNS = "behavioral_patterns"
    RELATIONSHIP_NETWORK = "relationship_network"
    HISTORICAL_ACTIVITY = "historical_activity"
    SOURCE_RELIABILITY = "source_reliability"
    TEMPORAL_RECENCY = "temporal_recency"


@dataclass
class ScoringWeightConfig:
    """Configuration for indicator category weights.

    All weights are expressed as percentages (0-100) and must sum to 100.
    Default weights:
      - behavioral_patterns: 25%
      - relationship_network: 25%
      - historical_activity: 20%
      - source_reliability: 15%
      - temporal_recency: 15%
    """

    behavioral_patterns: float = 25.0
    relationship_network: float = 25.0
    historical_activity: float = 20.0
    source_reliability: float = 15.0
    temporal_recency: float = 15.0

    def __post_init__(self) -> None:
        """Validate that weights sum to 100%."""
        total = self.total_weight()
        if abs(total - 100.0) > 0.01:
            raise ValueError(
                f"Weights must sum to 100%, got {total:.2f}%"
            )
        # Validate no negative weights
        for category in IndicatorCategory:
            weight = self.get_weight(category)
            if weight < 0:
                raise ValueError(
                    f"Weight for {category.value} must be non-negative, got {weight}"
                )

    def total_weight(self) -> float:
        """Return the sum of all weights."""
        return (
            self.behavioral_patterns
            + self.relationship_network
            + self.historical_activity
            + self.source_reliability
            + self.temporal_recency
        )

    def get_weight(self, category: IndicatorCategory) -> float:
        """Get the weight for a specific indicator category."""
        weight_map = {
            IndicatorCategory.BEHAVIORAL_PATTERNS: self.behavioral_patterns,
            IndicatorCategory.RELATIONSHIP_NETWORK: self.relationship_network,
            IndicatorCategory.HISTORICAL_ACTIVITY: self.historical_activity,
            IndicatorCategory.SOURCE_RELIABILITY: self.source_reliability,
            IndicatorCategory.TEMPORAL_RECENCY: self.temporal_recency,
        }
        return weight_map[category]


@dataclass
class ScoringFactor:
    """A single factor contributing to a threat score.

    Attributes:
        category: The indicator category.
        raw_value: The raw indicator value (0.0-1.0 normalized).
        weight: The weight percentage for this category.
        contribution: The weighted contribution (raw_value * weight / 100).
        description: Human-readable description of this factor.
    """

    category: IndicatorCategory
    raw_value: float
    weight: float
    contribution: float
    description: str


@dataclass
class ThreatScoreResult:
    """Result of a threat score computation.

    Attributes:
        entity_id: The UUID of the scored entity.
        score: Integer threat score (0-100).
        scoring_status: 'scored' or 'insufficient_data'.
        contributing_factors: List of factors that contributed to the score.
    """

    entity_id: uuid.UUID
    score: int
    scoring_status: str
    contributing_factors: list[ScoringFactor] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the result to a dictionary for storage."""
        return {
            "entity_id": str(self.entity_id),
            "score": self.score,
            "scoring_status": self.scoring_status,
            "contributing_factors": [
                {
                    "category": f.category.value,
                    "raw_value": f.raw_value,
                    "weight": f.weight,
                    "contribution": f.contribution,
                    "description": f.description,
                }
                for f in self.contributing_factors
            ],
        }


class ThreatScorer:
    """Computes threat scores for entities using weighted indicator categories.

    The scorer uses a weighted linear combination across five indicator
    categories. Each indicator provides a raw value (0.0-1.0) that is
    multiplied by its category weight and an optional temporal decay factor.

    Temporal decay is linear: a value from today has decay=1.0, a value
    from lookback_days ago has decay=0.0, and values older than the lookback
    window are fully decayed (decay=0.0).

    If fewer than 2 indicator categories contain data, the entity receives
    a score of 0 with status 'insufficient_data'.

    Args:
        weight_config: Optional custom weight configuration. Defaults to
            standard weights (25/25/20/15/15).
        lookback_days: Configurable lookback window for temporal decay.
            Defaults to 90 days.
    """

    MINIMUM_CATEGORIES_REQUIRED = 2

    def __init__(
        self,
        weight_config: ScoringWeightConfig | None = None,
        lookback_days: int = 90,
    ) -> None:
        """Initialize the ThreatScorer.

        Args:
            weight_config: Custom weight configuration. If None, uses defaults.
            lookback_days: Number of days for the temporal decay lookback window.
        """
        self.weight_config = weight_config or ScoringWeightConfig()
        self.lookback_days = lookback_days

    def compute_temporal_decay(
        self,
        event_timestamp: datetime | None,
        reference_time: datetime | None = None,
    ) -> float:
        """Compute the linear temporal decay factor for a given timestamp.

        Decay is 1.0 for events at reference_time (now), linearly decreasing
        to 0.0 at lookback_days ago. Events older than the lookback window
        receive a decay of 0.0.

        Args:
            event_timestamp: The timestamp of the event/indicator.
                If None, returns 1.0 (treat as current).
            reference_time: The reference time to compute decay from.
                If None, uses current UTC time.

        Returns:
            Float between 0.0 and 1.0 representing the decay factor.
        """
        if event_timestamp is None:
            return 1.0

        if reference_time is None:
            reference_time = datetime.now(timezone.utc)

        # Ensure both timestamps are timezone-aware for comparison
        if event_timestamp.tzinfo is None:
            event_timestamp = event_timestamp.replace(tzinfo=timezone.utc)
        if reference_time.tzinfo is None:
            reference_time = reference_time.replace(tzinfo=timezone.utc)

        # Calculate age in days
        age_delta = reference_time - event_timestamp
        age_days = age_delta.total_seconds() / 86400.0

        # Future events get full weight
        if age_days <= 0:
            return 1.0

        # Events older than lookback window get zero weight
        if age_days >= self.lookback_days:
            return 0.0

        # Linear decay: 1.0 at age=0, 0.0 at age=lookback_days
        decay = 1.0 - (age_days / self.lookback_days)
        return max(0.0, min(1.0, decay))

    def compute_score(
        self,
        entity_id: uuid.UUID,
        indicator_data: dict[str, Any],
        reference_time: datetime | None = None,
    ) -> ThreatScoreResult:
        """Compute the threat score for an entity.

        The indicator_data dictionary should have indicator category names as
        keys (matching IndicatorCategory values). Each value should be either:
          - A float (0.0-1.0) representing the raw indicator value (no decay applied)
          - A dict with keys:
              - 'value': float (0.0-1.0) - the raw indicator value
              - 'timestamp': datetime (optional) - when the indicator was observed
              - 'description': str (optional) - human-readable description

        Categories not present in indicator_data or with None values are
        considered as having no data.

        Args:
            entity_id: UUID of the entity being scored.
            indicator_data: Dictionary of indicator category data.
            reference_time: Optional reference time for temporal decay.
                If None, uses current UTC time.

        Returns:
            ThreatScoreResult with the computed score, status, and factors.
        """
        if reference_time is None:
            reference_time = datetime.now(timezone.utc)

        # Count categories that have data
        categories_with_data = 0
        contributing_factors: list[ScoringFactor] = []
        total_weighted_score = 0.0

        for category in IndicatorCategory:
            category_key = category.value
            data = indicator_data.get(category_key)

            if data is None:
                continue

            # Parse indicator data
            if isinstance(data, (int, float)):
                raw_value = float(data)
                timestamp = None
                description = f"{category.value} indicator"
            elif isinstance(data, dict):
                raw_value = float(data.get("value", 0.0))
                timestamp = data.get("timestamp")
                description = data.get("description", f"{category.value} indicator")
            else:
                continue

            # Clamp raw_value to [0.0, 1.0]
            raw_value = max(0.0, min(1.0, raw_value))

            # Compute temporal decay
            decay = self.compute_temporal_decay(timestamp, reference_time)

            # Get weight for this category (as a fraction of 100)
            weight = self.weight_config.get_weight(category)

            # Compute contribution: raw_value * decay * (weight / 100)
            # The final score is sum of contributions * 100 to map to 0-100 range
            contribution = raw_value * decay * (weight / 100.0)

            categories_with_data += 1
            total_weighted_score += contribution

            contributing_factors.append(
                ScoringFactor(
                    category=category,
                    raw_value=raw_value,
                    weight=weight,
                    contribution=contribution,
                    description=description,
                )
            )

        # Check insufficient data condition
        if categories_with_data < self.MINIMUM_CATEGORIES_REQUIRED:
            return ThreatScoreResult(
                entity_id=entity_id,
                score=0,
                scoring_status="insufficient_data",
                contributing_factors=contributing_factors,
            )

        # Convert to 0-100 integer score
        # total_weighted_score is already in [0, 1.0] range since weights sum to 100%
        # and raw_values are in [0, 1.0]
        final_score = total_weighted_score * 100.0

        # Clamp to [0, 100] and round to integer
        final_score = max(0.0, min(100.0, final_score))
        score_int = round(final_score)

        return ThreatScoreResult(
            entity_id=entity_id,
            score=score_int,
            scoring_status="scored",
            contributing_factors=contributing_factors,
        )
