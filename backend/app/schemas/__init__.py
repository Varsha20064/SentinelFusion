"""Pydantic schemas for SentinelFusion API and internal data models.

Exports all schema classes and serialization utilities.
"""

from .auth import (
    LoginRequest,
    RefreshTokenRequest,
    TokenPayload,
    TokenResponse,
)
from .entities import (
    CanonicalEntitySchema,
    EntityMentionSchema,
)
from .ingestion import (
    FlightPositionSchema,
    NormalizedRecord,
    VesselPositionSchema,
)
from .intelligence_report import (
    ConfidenceLevelSchema,
    EvidenceChainSchema,
    HypothesisSchema,
    IntelligenceReportCreateRequest,
    IntelligenceReportListResponse,
    IntelligenceReportSchema,
    PatternSchema,
    SourceCitationSchema,
)
from .serialization import (
    MAX_PAYLOAD_SIZE,
    PayloadTooLargeError,
    RoundTripError,
    serialize_to_json,
    validate_payload_size,
    verify_round_trip,
)

__all__ = [
    # Auth schemas
    "LoginRequest",
    "RefreshTokenRequest",
    "TokenPayload",
    "TokenResponse",
    # Ingestion schemas
    "NormalizedRecord",
    "FlightPositionSchema",
    "VesselPositionSchema",
    # Entity schemas
    "EntityMentionSchema",
    "CanonicalEntitySchema",
    # Intelligence Report schemas
    "ConfidenceLevelSchema",
    "SourceCitationSchema",
    "HypothesisSchema",
    "PatternSchema",
    "EvidenceChainSchema",
    "IntelligenceReportSchema",
    "IntelligenceReportCreateRequest",
    "IntelligenceReportListResponse",
    # Serialization utilities
    "MAX_PAYLOAD_SIZE",
    "PayloadTooLargeError",
    "RoundTripError",
    "serialize_to_json",
    "validate_payload_size",
    "verify_round_trip",
]
