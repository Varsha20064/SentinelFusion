"""LLM Reasoning Engine for SentinelFusion.

This module implements the multi-step analytical reasoning pipeline
using a directed graph workflow (modeled after LangGraph) to produce
Intelligence Reports from fused intelligence data.

Key components:
- LLMReasoner: Orchestrates the reasoning pipeline
- IntelligenceReport: Structured output of the reasoning process
- ReasoningState: Tracks pipeline state across nodes
- ThreatContextService: Auto-generates threat context on critical score changes
"""

from .llm_reasoner import (
    ConfidenceLevel,
    EvidenceChain,
    Hypothesis,
    IdentifiedPattern,
    IntelligenceReport,
    LLMReasoner,
    ReasoningState,
    SourceCitation,
)
from .threat_context_service import (
    BASE_RETRY_DELAY,
    LOOKBACK_HOURS,
    MAX_CONTEXT_WORDS,
    MAX_LLM_RETRIES,
    LLMRetryExhaustedError,
    ThreatContextService,
)

__all__ = [
    "BASE_RETRY_DELAY",
    "ConfidenceLevel",
    "EvidenceChain",
    "Hypothesis",
    "IdentifiedPattern",
    "IntelligenceReport",
    "LLMReasoner",
    "LLMRetryExhaustedError",
    "LOOKBACK_HOURS",
    "MAX_CONTEXT_WORDS",
    "MAX_LLM_RETRIES",
    "ReasoningState",
    "SourceCitation",
    "ThreatContextService",
]
