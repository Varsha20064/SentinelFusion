"""SentinelFusion data ingestion services.

This package provides collectors for various open-source intelligence data sources
including news feeds (RSS/Atom), social media, flight tracking, and maritime tracking.

Modules:
    - news_collector: RSS/Atom news feed polling and ingestion
    - social_media_collector: Multi-platform social media monitoring and ingestion
    - social_media_rate_limiter: Per-platform rate limiting and request queuing
    - social_media_token_manager: Token refresh retry logic for social media APIs
    - engagement_tracker: Engagement metric tracking for recent posts
    - duplicate_detector: URL and content hash deduplication
    - retry_handler: Exponential backoff retry with feed unavailability handling
    - flight_tracker: ADS-B flight position data collection and validation
    - flight_event_detector: ADS-B flight event detection (boundary crossings, signal loss, routes)
    - maritime_tracker: AIS maritime vessel position data collection and validation
    - maritime_event_detector: AIS maritime event detection (boundary crossings, signal loss, dark vessel, voyages)
    - pipeline_monitor: Pipeline failure detection, auto-disable, and connection validation
"""

from .duplicate_detector import is_duplicate
from .engagement_tracker import EngagementTracker
from .flight_tracker import FlightTracker
from .maritime_event_detector import (
    classify_dark_vessel,
    compute_vessel_voyage,
    detect_vessel_boundary_crossings,
    detect_vessel_signal_loss,
    determine_vessel_status,
)
from .maritime_tracker import MaritimeTracker
from .news_collector import NewsCollector
from .pipeline_monitor import (
    MAX_CONSECUTIVE_FAILURES,
    VALIDATION_TIMEOUT_SECONDS,
    PipelineMonitor,
    PipelineValidationResult,
    ValidationError,
)
from .retry_handler import RetryHandler
from .social_media_collector import (
    PlatformAdapter,
    SocialMediaCollector,
    register_platform_adapter,
)
from .social_media_rate_limiter import SocialMediaRateLimiter
from .social_media_token_manager import TokenManager, TokenRefreshError

__all__ = [
    "EngagementTracker",
    "FlightTracker",
    "MAX_CONSECUTIVE_FAILURES",
    "MaritimeTracker",
    "NewsCollector",
    "PipelineMonitor",
    "PipelineValidationResult",
    "PlatformAdapter",
    "RetryHandler",
    "SocialMediaCollector",
    "SocialMediaRateLimiter",
    "TokenManager",
    "TokenRefreshError",
    "VALIDATION_TIMEOUT_SECONDS",
    "ValidationError",
    "classify_dark_vessel",
    "compute_vessel_voyage",
    "detect_vessel_boundary_crossings",
    "detect_vessel_signal_loss",
    "determine_vessel_status",
    "is_duplicate",
    "register_platform_adapter",
]
