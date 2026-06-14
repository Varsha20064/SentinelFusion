"""Threat scoring service package.

Computes and manages threat scores for canonical entities based on
weighted behavioral indicators. Includes score change detection,
explainability, cascade recalculation, and threshold notification.
"""

from .threat_scorer import (  # noqa: F401
    IndicatorCategory,
    ScoringFactor,
    ScoringWeightConfig,
    ThreatScoreResult,
    ThreatScorer,
)
from .score_change_detector import (  # noqa: F401
    ScoreChangeDetector,
    SCORE_CHANGE_THRESHOLD,
    MAX_TOP_FACTORS,
    EXPLAIN_TIMEOUT_SECONDS,
    RECALCULATE_TIMEOUT_SECONDS,
)
from .threshold_notifier import (  # noqa: F401
    ThresholdNotifier,
    NOTIFICATION_TIMEOUT_SECONDS,
    MAX_NOTIFICATION_RETRIES,
    RETRY_INTERVAL_SECONDS,
)

__all__ = [
    "IndicatorCategory",
    "ScoringFactor",
    "ScoringWeightConfig",
    "ThreatScoreResult",
    "ThreatScorer",
    "ScoreChangeDetector",
    "SCORE_CHANGE_THRESHOLD",
    "MAX_TOP_FACTORS",
    "EXPLAIN_TIMEOUT_SECONDS",
    "RECALCULATE_TIMEOUT_SECONDS",
    "ThresholdNotifier",
    "NOTIFICATION_TIMEOUT_SECONDS",
    "MAX_NOTIFICATION_RETRIES",
    "RETRY_INTERVAL_SECONDS",
]
