"""Unit tests for the LLM Reasoning Engine.

Tests cover:
- Pipeline routing logic (conditional loopback on low confidence)
- State management across reasoning nodes
- Timeout enforcement for single entity and cluster assessments
- Hypothesis count constraints (1-10)
- Recommended steps constraints (1-5)
- Report generation end-to-end with mocked LLM
- classify_confidence utility function

All tests use a mock LLM provider to avoid actual API calls.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any
from uuid import UUID

import pytest

from app.services.reasoning.llm_reasoner import (
    ConfidenceLevel,
    EvidenceChain,
    Hypothesis,
    IdentifiedPattern,
    IntelligenceReport,
    LLMReasoner,
    ReasoningGraph,
    ReasoningNode,
    ReasoningState,
    ReportType,
    SourceCitation,
    classify_confidence,
)


# ---------------------------------------------------------------------------
# Helper to run async tests
# ---------------------------------------------------------------------------


def run_async(coro):
    """Run an async coroutine synchronously for testing."""
    return asyncio.get_event_loop().run_until_complete(coro)


# ---------------------------------------------------------------------------
# Mock LLM Provider
# ---------------------------------------------------------------------------


class MockLLMProvider:
    """Mock LLM provider for testing the reasoning pipeline.

    Allows configuring return values and tracking call counts
    for each reasoning step.
    """

    def __init__(
        self,
        confidence_sequence: list[ConfidenceLevel] | None = None,
        pattern_count: int = 2,
        hypothesis_count: int = 3,
        delay: float = 0.0,
    ) -> None:
        """Initialize mock provider.

        Args:
            confidence_sequence: Sequence of confidence levels to return
                on successive evaluate_evidence calls. If None, defaults
                to [MEDIUM].
            pattern_count: Number of patterns to return.
            hypothesis_count: Number of hypotheses to return.
            delay: Artificial delay in seconds for each node (for timeout testing).
        """
        self.confidence_sequence = confidence_sequence or [ConfidenceLevel.MEDIUM]
        self.pattern_count = pattern_count
        self.hypothesis_count = hypothesis_count
        self.delay = delay

        # Call tracking
        self.gather_context_calls = 0
        self.identify_patterns_calls = 0
        self.generate_hypotheses_calls = 0
        self.evaluate_evidence_calls = 0
        self.synthesize_report_calls = 0

    async def gather_context(
        self,
        entity_ids: list[UUID],
        context_data: dict[str, Any],
        iteration: int,
    ) -> dict[str, Any]:
        """Mock gather context - returns structured context data."""
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        self.gather_context_calls += 1
        return {
            "entities": [str(eid) for eid in entity_ids],
            "sources": context_data.get("sources", []),
            "iteration": iteration,
            "synthesized": True,
        }

    async def identify_patterns(
        self,
        gathered_context: dict[str, Any],
        entity_ids: list[UUID],
    ) -> list[IdentifiedPattern]:
        """Mock identify patterns - returns configured number of patterns."""
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        self.identify_patterns_calls += 1
        return [
            IdentifiedPattern(
                pattern_id=str(uuid.uuid4()),
                description=f"Test pattern {i + 1}",
                entities_involved=[str(eid) for eid in entity_ids],
                evidence_count=i + 1,
            )
            for i in range(self.pattern_count)
        ]

    async def generate_hypotheses(
        self,
        patterns: list[IdentifiedPattern],
        gathered_context: dict[str, Any],
    ) -> list[Hypothesis]:
        """Mock generate hypotheses - returns configured number."""
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        self.generate_hypotheses_calls += 1
        return [
            Hypothesis(
                hypothesis_id=str(uuid.uuid4()),
                statement=f"Test hypothesis {i + 1}",
                confidence=ConfidenceLevel.MEDIUM,
                supporting_sources=[
                    SourceCitation(
                        record_id=str(uuid.uuid4()),
                        source_type="news",
                        excerpt=f"Source {i + 1}",
                    )
                ],
                source_categories={"news", "social_media"},
            )
            for i in range(self.hypothesis_count)
        ]

    async def evaluate_evidence(
        self,
        hypotheses: list[Hypothesis],
        gathered_context: dict[str, Any],
    ) -> tuple[list[EvidenceChain], ConfidenceLevel]:
        """Mock evaluate evidence - returns from confidence sequence."""
        if self.delay > 0:
            await asyncio.sleep(self.delay)

        # Pick confidence from sequence based on call count
        idx = min(self.evaluate_evidence_calls, len(self.confidence_sequence) - 1)
        confidence = self.confidence_sequence[idx]
        self.evaluate_evidence_calls += 1

        chains = [
            EvidenceChain(
                chain_id=str(uuid.uuid4()),
                hypothesis_id=h.hypothesis_id,
                links=[
                    SourceCitation(
                        record_id=str(uuid.uuid4()),
                        source_type="news",
                        excerpt="Supporting evidence",
                    )
                ],
                summary=f"Evidence chain for: {h.statement}",
            )
            for h in hypotheses
        ]
        return chains, confidence

    async def synthesize_report(
        self,
        state: ReasoningState,
    ) -> tuple[str, list[str]]:
        """Mock synthesize report - returns summary and steps."""
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        self.synthesize_report_calls += 1
        summary = (
            f"Analysis of {len(state.entity_ids)} entities identified "
            f"{len(state.patterns)} patterns and generated "
            f"{len(state.hypotheses)} hypotheses."
        )
        steps = [
            "Monitor entity communications for next 48 hours",
            "Cross-reference with maritime tracking data",
            "Escalate to senior analyst for review",
        ]
        return summary, steps


# ---------------------------------------------------------------------------
# Test: classify_confidence utility
# ---------------------------------------------------------------------------


class TestClassifyConfidence:
    """Tests for the classify_confidence utility function."""

    def test_low_confidence_single_source(self):
        """One source from one category should be LOW."""
        assert classify_confidence(source_count=1, category_count=1) == ConfidenceLevel.LOW

    def test_low_confidence_multiple_sources_single_category(self):
        """Multiple sources from single category should be LOW."""
        assert classify_confidence(source_count=5, category_count=1) == ConfidenceLevel.LOW

    def test_medium_confidence_two_sources_two_categories(self):
        """2 sources from 2 categories should be MEDIUM."""
        assert classify_confidence(source_count=2, category_count=2) == ConfidenceLevel.MEDIUM

    def test_medium_confidence_three_sources_two_categories(self):
        """3 sources from 2 categories should be MEDIUM."""
        assert classify_confidence(source_count=3, category_count=2) == ConfidenceLevel.MEDIUM

    def test_high_confidence_four_sources_three_categories(self):
        """4 sources from 3 categories should be HIGH."""
        assert classify_confidence(source_count=4, category_count=3) == ConfidenceLevel.HIGH

    def test_high_confidence_many_sources_many_categories(self):
        """Many sources from many categories should be HIGH."""
        assert classify_confidence(source_count=10, category_count=5) == ConfidenceLevel.HIGH

    def test_low_confidence_zero_sources(self):
        """Zero sources should be LOW."""
        assert classify_confidence(source_count=0, category_count=0) == ConfidenceLevel.LOW

    def test_medium_boundary_not_high(self):
        """3 sources from 2 categories is MEDIUM, not HIGH."""
        assert classify_confidence(source_count=3, category_count=2) == ConfidenceLevel.MEDIUM

    def test_high_boundary_exactly_four_and_three(self):
        """Exactly 4 sources and 3 categories is the HIGH boundary."""
        assert classify_confidence(source_count=4, category_count=3) == ConfidenceLevel.HIGH

    def test_four_sources_two_categories_is_medium(self):
        """4 sources from only 2 categories should be MEDIUM, not HIGH."""
        assert classify_confidence(source_count=4, category_count=2) == ConfidenceLevel.MEDIUM


# ---------------------------------------------------------------------------
# Test: ReasoningState
# ---------------------------------------------------------------------------


class TestReasoningState:
    """Tests for the ReasoningState dataclass."""

    def test_default_initialization(self):
        """State initializes with correct defaults."""
        entity_id = uuid.uuid4()
        state = ReasoningState(
            entity_ids=[entity_id],
            context_data={"key": "value"},
        )
        assert state.entity_ids == [entity_id]
        assert state.context_data == {"key": "value"}
        assert state.report_type == ReportType.SINGLE_ENTITY
        assert state.gathered_context == {}
        assert state.patterns == []
        assert state.hypotheses == []
        assert state.evidence_chains == []
        assert state.confidence_level == ConfidenceLevel.LOW
        assert state.situation_summary == ""
        assert state.recommended_steps == []
        assert state.loop_count == 0
        assert state.max_loops == 2
        assert state.current_node == ""
        assert state.errors == []

    def test_state_tracks_loop_count(self):
        """State correctly tracks loop iterations."""
        state = ReasoningState(
            entity_ids=[uuid.uuid4()],
            context_data={},
        )
        assert state.loop_count == 0
        state.loop_count += 1
        assert state.loop_count == 1


# ---------------------------------------------------------------------------
# Test: ReasoningGraph
# ---------------------------------------------------------------------------


class TestReasoningGraph:
    """Tests for the ReasoningGraph directed graph execution."""

    def test_linear_execution(self):
        """Graph executes nodes in linear order following edges."""
        execution_order = []

        async def node_a(state: ReasoningState) -> ReasoningState:
            execution_order.append("A")
            return state

        async def node_b(state: ReasoningState) -> ReasoningState:
            execution_order.append("B")
            return state

        async def node_c(state: ReasoningState) -> ReasoningState:
            execution_order.append("C")
            return state

        graph = ReasoningGraph()
        graph.add_node("A", node_a)
        graph.add_node("B", node_b)
        graph.add_node("C", node_c)
        graph.add_edge("A", "B")
        graph.add_edge("B", "C")
        graph.set_entry_point("A")

        state = ReasoningState(entity_ids=[uuid.uuid4()], context_data={})
        state = run_async(graph.execute(state, timeout=10.0))

        assert execution_order == ["A", "B", "C"]

    def test_conditional_routing(self):
        """Graph follows conditional edges correctly."""
        execution_order = []
        call_count = [0]

        async def node_start(state: ReasoningState) -> ReasoningState:
            execution_order.append("start")
            call_count[0] += 1
            return state

        async def node_end(state: ReasoningState) -> ReasoningState:
            execution_order.append("end")
            return state

        async def router(state: ReasoningState) -> str | None:
            if call_count[0] < 3:
                return "start"
            return "end"

        graph = ReasoningGraph()
        graph.add_node("start", node_start)
        graph.add_node("end", node_end)
        graph.add_conditional_edge("start", router)
        graph.set_entry_point("start")

        state = ReasoningState(entity_ids=[uuid.uuid4()], context_data={})
        state = run_async(graph.execute(state, timeout=10.0))

        assert execution_order == ["start", "start", "start", "end"]

    def test_timeout_enforcement(self):
        """Graph respects timeout and records error."""

        async def slow_node(state: ReasoningState) -> ReasoningState:
            await asyncio.sleep(5.0)
            return state

        graph = ReasoningGraph()
        graph.add_node("slow", slow_node)
        graph.set_entry_point("slow")

        state = ReasoningState(entity_ids=[uuid.uuid4()], context_data={})
        state = run_async(graph.execute(state, timeout=0.1))

        assert len(state.errors) == 1
        assert "exceeded timeout" in state.errors[0]

    def test_terminal_node(self):
        """Graph stops at terminal node (no outgoing edges)."""
        execution_order = []

        async def node_only(state: ReasoningState) -> ReasoningState:
            execution_order.append("only")
            return state

        graph = ReasoningGraph()
        graph.add_node("only", node_only)
        graph.set_entry_point("only")

        state = ReasoningState(entity_ids=[uuid.uuid4()], context_data={})
        state = run_async(graph.execute(state, timeout=10.0))

        assert execution_order == ["only"]


# ---------------------------------------------------------------------------
# Test: LLMReasoner Pipeline Routing
# ---------------------------------------------------------------------------


class TestLLMReasonerRouting:
    """Tests for the LLMReasoner conditional routing logic."""

    def test_low_confidence_loops_back(self):
        """Low confidence routes back to gather_context."""
        mock_provider = MockLLMProvider(
            confidence_sequence=[ConfidenceLevel.LOW, ConfidenceLevel.MEDIUM],
        )
        reasoner = LLMReasoner(
            openai_api_key="test-key",
            model="test-model",
            llm_provider=mock_provider,
            max_loops=2,
        )

        entity_id = uuid.uuid4()
        report = run_async(
            reasoner.generate_report(
                entity_ids=[entity_id],
                context_data={"sources": ["news_001"]},
            )
        )

        # gather_context called twice (initial + 1 loop)
        assert mock_provider.gather_context_calls == 2
        # identify_patterns called twice
        assert mock_provider.identify_patterns_calls == 2
        # generate_hypotheses called twice
        assert mock_provider.generate_hypotheses_calls == 2
        # evaluate_evidence called twice
        assert mock_provider.evaluate_evidence_calls == 2
        # synthesize_report called once
        assert mock_provider.synthesize_report_calls == 1

    def test_max_loops_enforced(self):
        """Pipeline stops looping after max_loops even with low confidence."""
        mock_provider = MockLLMProvider(
            confidence_sequence=[
                ConfidenceLevel.LOW,
                ConfidenceLevel.LOW,
                ConfidenceLevel.LOW,
            ],
        )
        reasoner = LLMReasoner(
            openai_api_key="test-key",
            model="test-model",
            llm_provider=mock_provider,
            max_loops=2,
        )

        entity_id = uuid.uuid4()
        report = run_async(
            reasoner.generate_report(
                entity_ids=[entity_id],
                context_data={},
            )
        )

        # With max_loops=2, gather_context should be called 3 times
        # (initial + 2 loops)
        assert mock_provider.gather_context_calls == 3
        # After 2 loops, even with low confidence, it proceeds to synthesize
        assert mock_provider.synthesize_report_calls == 1

    def test_sufficient_confidence_no_loop(self):
        """Medium/High confidence proceeds directly to synthesize."""
        mock_provider = MockLLMProvider(
            confidence_sequence=[ConfidenceLevel.HIGH],
        )
        reasoner = LLMReasoner(
            openai_api_key="test-key",
            model="test-model",
            llm_provider=mock_provider,
            max_loops=2,
        )

        entity_id = uuid.uuid4()
        report = run_async(
            reasoner.generate_report(
                entity_ids=[entity_id],
                context_data={},
            )
        )

        # No looping - each step called exactly once
        assert mock_provider.gather_context_calls == 1
        assert mock_provider.identify_patterns_calls == 1
        assert mock_provider.generate_hypotheses_calls == 1
        assert mock_provider.evaluate_evidence_calls == 1
        assert mock_provider.synthesize_report_calls == 1

    def test_medium_confidence_no_loop(self):
        """Medium confidence also proceeds without looping."""
        mock_provider = MockLLMProvider(
            confidence_sequence=[ConfidenceLevel.MEDIUM],
        )
        reasoner = LLMReasoner(
            openai_api_key="test-key",
            model="test-model",
            llm_provider=mock_provider,
            max_loops=2,
        )

        entity_id = uuid.uuid4()
        report = run_async(
            reasoner.generate_report(
                entity_ids=[entity_id],
                context_data={},
            )
        )

        assert mock_provider.gather_context_calls == 1
        assert mock_provider.synthesize_report_calls == 1


# ---------------------------------------------------------------------------
# Test: LLMReasoner Report Generation
# ---------------------------------------------------------------------------


class TestLLMReasonerReportGeneration:
    """Tests for the complete report generation flow."""

    def test_generates_valid_report(self):
        """Report contains all required fields."""
        mock_provider = MockLLMProvider(
            confidence_sequence=[ConfidenceLevel.MEDIUM],
            pattern_count=3,
            hypothesis_count=5,
        )
        reasoner = LLMReasoner(
            openai_api_key="test-key",
            model="test-model",
            llm_provider=mock_provider,
        )

        entity_id = uuid.uuid4()
        report = run_async(
            reasoner.generate_report(
                entity_ids=[entity_id],
                context_data={"sources": ["news_001", "social_002"]},
            )
        )

        assert isinstance(report, IntelligenceReport)
        assert report.report_id is not None
        assert report.entity_ids == [entity_id]
        assert len(report.situation_summary) > 0
        assert len(report.patterns) == 3
        assert len(report.hypotheses) == 5
        assert len(report.evidence_chains) == 5
        assert 1 <= len(report.recommended_steps) <= 5
        assert report.generated_at is not None
        assert report.generation_time_seconds >= 0

    def test_report_to_dict_serialization(self):
        """Report can be serialized to dictionary."""
        mock_provider = MockLLMProvider(
            confidence_sequence=[ConfidenceLevel.HIGH],
        )
        reasoner = LLMReasoner(
            openai_api_key="test-key",
            model="test-model",
            llm_provider=mock_provider,
        )

        entity_id = uuid.uuid4()
        report = run_async(
            reasoner.generate_report(
                entity_ids=[entity_id],
                context_data={},
            )
        )

        report_dict = report.to_dict()
        assert "report_id" in report_dict
        assert "entity_ids" in report_dict
        assert "situation_summary" in report_dict
        assert "patterns" in report_dict
        assert "hypotheses" in report_dict
        assert "evidence_chains" in report_dict
        assert "recommended_steps" in report_dict
        assert "generated_at" in report_dict
        assert "generation_time_seconds" in report_dict

    def test_cluster_assessment_multiple_entities(self):
        """Cluster assessment works with multiple entities."""
        mock_provider = MockLLMProvider(
            confidence_sequence=[ConfidenceLevel.MEDIUM],
        )
        reasoner = LLMReasoner(
            openai_api_key="test-key",
            model="test-model",
            llm_provider=mock_provider,
        )

        entity_ids = [uuid.uuid4() for _ in range(10)]
        report = run_async(
            reasoner.generate_report(
                entity_ids=entity_ids,
                context_data={"cluster": True},
            )
        )

        assert len(report.entity_ids) == 10
        assert report.generation_time_seconds >= 0

    def test_max_25_entities_allowed(self):
        """Exactly 25 entities is allowed."""
        mock_provider = MockLLMProvider(
            confidence_sequence=[ConfidenceLevel.MEDIUM],
        )
        reasoner = LLMReasoner(
            openai_api_key="test-key",
            model="test-model",
            llm_provider=mock_provider,
        )

        entity_ids = [uuid.uuid4() for _ in range(25)]
        report = run_async(
            reasoner.generate_report(
                entity_ids=entity_ids,
                context_data={},
            )
        )

        assert len(report.entity_ids) == 25


# ---------------------------------------------------------------------------
# Test: LLMReasoner Input Validation
# ---------------------------------------------------------------------------


class TestLLMReasonerValidation:
    """Tests for input validation."""

    def test_empty_entity_ids_raises(self):
        """Empty entity_ids raises ValueError."""
        mock_provider = MockLLMProvider()
        reasoner = LLMReasoner(
            openai_api_key="test-key",
            model="test-model",
            llm_provider=mock_provider,
        )

        with pytest.raises(ValueError, match="must not be empty"):
            run_async(reasoner.generate_report(entity_ids=[], context_data={}))

    def test_exceeding_25_entities_raises(self):
        """More than 25 entities raises ValueError."""
        mock_provider = MockLLMProvider()
        reasoner = LLMReasoner(
            openai_api_key="test-key",
            model="test-model",
            llm_provider=mock_provider,
        )

        entity_ids = [uuid.uuid4() for _ in range(26)]
        with pytest.raises(ValueError, match="must not exceed 25"):
            run_async(reasoner.generate_report(entity_ids=entity_ids, context_data={}))


# ---------------------------------------------------------------------------
# Test: Timeout Enforcement
# ---------------------------------------------------------------------------


class TestLLMReasonerTimeout:
    """Tests for timeout enforcement."""

    def test_single_entity_timeout_value(self):
        """Single entity assessment uses 120s timeout."""
        assert LLMReasoner.SINGLE_ENTITY_TIMEOUT == 120.0

    def test_cluster_timeout_value(self):
        """Cluster assessment uses 300s timeout."""
        assert LLMReasoner.CLUSTER_TIMEOUT == 300.0

    def test_timeout_produces_partial_report(self):
        """When timeout occurs, a partial report is still returned."""
        # Use a provider with very long delays
        mock_provider = MockLLMProvider(
            confidence_sequence=[ConfidenceLevel.MEDIUM],
            delay=2.0,  # 2s per node
        )
        reasoner = LLMReasoner(
            openai_api_key="test-key",
            model="test-model",
            llm_provider=mock_provider,
        )

        # Override timeouts for testing (monkey-patch)
        original_timeout = LLMReasoner.SINGLE_ENTITY_TIMEOUT
        LLMReasoner.SINGLE_ENTITY_TIMEOUT = 0.5  # Very short timeout

        try:
            entity_id = uuid.uuid4()
            report = run_async(
                reasoner.generate_report(
                    entity_ids=[entity_id],
                    context_data={},
                )
            )
            # Report is still generated even on timeout
            assert isinstance(report, IntelligenceReport)
            assert report.entity_ids == [entity_id]
        finally:
            LLMReasoner.SINGLE_ENTITY_TIMEOUT = original_timeout


# ---------------------------------------------------------------------------
# Test: Hypothesis Constraints
# ---------------------------------------------------------------------------


class TestHypothesisConstraints:
    """Tests for hypothesis count enforcement (1-10)."""

    def test_hypotheses_capped_at_10(self):
        """More than 10 hypotheses are truncated to 10."""
        mock_provider = MockLLMProvider(
            confidence_sequence=[ConfidenceLevel.HIGH],
            hypothesis_count=15,  # Provider returns 15
        )
        reasoner = LLMReasoner(
            openai_api_key="test-key",
            model="test-model",
            llm_provider=mock_provider,
        )

        entity_id = uuid.uuid4()
        report = run_async(
            reasoner.generate_report(
                entity_ids=[entity_id],
                context_data={},
            )
        )

        assert len(report.hypotheses) == 10

    def test_minimum_one_hypothesis(self):
        """At least 1 hypothesis is always generated."""
        mock_provider = MockLLMProvider(
            confidence_sequence=[ConfidenceLevel.MEDIUM],
            hypothesis_count=0,  # Provider returns 0
        )
        reasoner = LLMReasoner(
            openai_api_key="test-key",
            model="test-model",
            llm_provider=mock_provider,
        )

        entity_id = uuid.uuid4()
        report = run_async(
            reasoner.generate_report(
                entity_ids=[entity_id],
                context_data={},
            )
        )

        assert len(report.hypotheses) >= 1


# ---------------------------------------------------------------------------
# Test: Data Classes Serialization
# ---------------------------------------------------------------------------


class TestDataClassSerialization:
    """Tests for data class serialization methods."""

    def test_hypothesis_to_dict(self):
        """Hypothesis serializes correctly."""
        h = Hypothesis(
            hypothesis_id="h-001",
            statement="Entity X is involved in smuggling",
            confidence=ConfidenceLevel.HIGH,
            supporting_sources=[
                SourceCitation(
                    record_id="rec-001",
                    source_type="news",
                    excerpt="Article about seizure",
                ),
                SourceCitation(
                    record_id="rec-002",
                    source_type="maritime",
                    excerpt="Vessel tracking data",
                ),
            ],
            source_categories={"news", "maritime", "social_media"},
        )
        d = h.to_dict()
        assert d["hypothesis_id"] == "h-001"
        assert d["confidence"] == "high"
        assert len(d["supporting_sources"]) == 2
        assert "news" in d["source_categories"]

    def test_identified_pattern_to_dict(self):
        """IdentifiedPattern serializes correctly."""
        p = IdentifiedPattern(
            pattern_id="p-001",
            description="Frequent vessel movements near restricted zone",
            entities_involved=["ent-001", "ent-002"],
            evidence_count=5,
        )
        d = p.to_dict()
        assert d["pattern_id"] == "p-001"
        assert d["evidence_count"] == 5
        assert len(d["entities_involved"]) == 2

    def test_evidence_chain_to_dict(self):
        """EvidenceChain serializes correctly."""
        ec = EvidenceChain(
            chain_id="ec-001",
            hypothesis_id="h-001",
            links=[
                SourceCitation(
                    record_id="rec-003",
                    source_type="flight",
                    excerpt="Flight path deviation",
                ),
            ],
            summary="Flight deviation corroborates smuggling hypothesis",
        )
        d = ec.to_dict()
        assert d["chain_id"] == "ec-001"
        assert d["hypothesis_id"] == "h-001"
        assert len(d["links"]) == 1
        assert d["links"][0]["source_type"] == "flight"

    def test_intelligence_report_to_dict(self):
        """IntelligenceReport serializes all fields."""
        from datetime import datetime, timezone

        report = IntelligenceReport(
            report_id="rpt-001",
            entity_ids=[uuid.uuid4()],
            situation_summary="Test summary",
            patterns=[],
            hypotheses=[],
            evidence_chains=[],
            recommended_steps=["Step 1"],
            generated_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
            generation_time_seconds=5.5,
        )
        d = report.to_dict()
        assert d["report_id"] == "rpt-001"
        assert d["situation_summary"] == "Test summary"
        assert d["recommended_steps"] == ["Step 1"]
        assert d["generation_time_seconds"] == 5.5
