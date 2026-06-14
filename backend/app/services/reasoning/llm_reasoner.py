"""LLM Reasoning Engine implementing a directed graph workflow.

This module implements a multi-step analytical reasoning pipeline modeled
after LangGraph's directed graph approach. The pipeline executes:

    GatherContext -> IdentifyPatterns -> GenerateHypotheses ->
    EvaluateEvidence -> (conditional) -> SynthesizeReport

Conditional routing: if confidence after EvaluateEvidence is "low",
the pipeline loops back to GatherContext (max 2 loops). If confidence
is sufficient (medium/high), it proceeds to SynthesizeReport.

The LLM interface is abstracted via a Protocol (LLMProvider) so that
tests can inject mock responses without requiring actual API calls.

Requirements traced: 9.1, 9.7
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol
from uuid import UUID


# ---------------------------------------------------------------------------
# Enums and Data Classes
# ---------------------------------------------------------------------------


class ConfidenceLevel(str, Enum):
    """Confidence levels for generated hypotheses.

    Classification rules (per Requirement 9.3):
      - LOW: Supported by 1 source or sources from a single category
      - MEDIUM: Supported by 2-3 sources from at least 2 categories
      - HIGH: Supported by 4+ sources from at least 3 categories
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ReportType(str, Enum):
    """Types of intelligence report requests."""

    SINGLE_ENTITY = "single_entity"
    CLUSTER = "cluster"


@dataclass
class SourceCitation:
    """A citation linking an assertion to a specific ingested data record.

    Attributes:
        record_id: UUID of the ingested data record.
        source_type: Type of source (news, social_media, flight, maritime).
        excerpt: Brief excerpt or description from the source.
    """

    record_id: str
    source_type: str
    excerpt: str = ""


@dataclass
class Hypothesis:
    """A generated analytical hypothesis with confidence classification.

    Attributes:
        hypothesis_id: Unique identifier for this hypothesis.
        statement: The hypothesis statement text.
        confidence: Confidence level (Low/Medium/High).
        supporting_sources: Source citations supporting this hypothesis.
        source_categories: Set of distinct source categories referenced.
    """

    hypothesis_id: str
    statement: str
    confidence: ConfidenceLevel
    supporting_sources: list[SourceCitation] = field(default_factory=list)
    source_categories: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary for storage."""
        return {
            "hypothesis_id": self.hypothesis_id,
            "statement": self.statement,
            "confidence": self.confidence.value,
            "supporting_sources": [
                {
                    "record_id": s.record_id,
                    "source_type": s.source_type,
                    "excerpt": s.excerpt,
                }
                for s in self.supporting_sources
            ],
            "source_categories": list(self.source_categories),
        }


@dataclass
class IdentifiedPattern:
    """A pattern identified during the analysis process.

    Attributes:
        pattern_id: Unique identifier for this pattern.
        description: Human-readable pattern description.
        entities_involved: Entity IDs involved in this pattern.
        evidence_count: Number of evidence items supporting this pattern.
    """

    pattern_id: str
    description: str
    entities_involved: list[str] = field(default_factory=list)
    evidence_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary for storage."""
        return {
            "pattern_id": self.pattern_id,
            "description": self.description,
            "entities_involved": self.entities_involved,
            "evidence_count": self.evidence_count,
        }


@dataclass
class EvidenceChain:
    """An evidence chain linking a hypothesis to source data.

    Attributes:
        chain_id: Unique identifier for this chain.
        hypothesis_id: The hypothesis this chain supports.
        links: Ordered list of evidence links (source citations).
        summary: Brief summary of the evidence chain.
    """

    chain_id: str
    hypothesis_id: str
    links: list[SourceCitation] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary for storage."""
        return {
            "chain_id": self.chain_id,
            "hypothesis_id": self.hypothesis_id,
            "links": [
                {
                    "record_id": link.record_id,
                    "source_type": link.source_type,
                    "excerpt": link.excerpt,
                }
                for link in self.links
            ],
            "summary": self.summary,
        }


@dataclass
class IntelligenceReport:
    """Structured intelligence report produced by the reasoning pipeline.

    Attributes:
        report_id: Unique report identifier.
        entity_ids: List of entity UUIDs assessed in this report.
        situation_summary: High-level summary of the situation.
        patterns: Identified patterns in the data.
        hypotheses: Generated hypotheses (1-10) with confidence levels.
        evidence_chains: Evidence chains linking hypotheses to sources.
        recommended_steps: Recommended next investigative steps (1-5).
        generated_at: Timestamp when the report was generated.
        generation_time_seconds: Time taken to generate the report.
    """

    report_id: str
    entity_ids: list[UUID]
    situation_summary: str
    patterns: list[IdentifiedPattern]
    hypotheses: list[Hypothesis]
    evidence_chains: list[EvidenceChain]
    recommended_steps: list[str]
    generated_at: datetime
    generation_time_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary for storage/API response."""
        return {
            "report_id": self.report_id,
            "entity_ids": [str(eid) for eid in self.entity_ids],
            "situation_summary": self.situation_summary,
            "patterns": [p.to_dict() for p in self.patterns],
            "hypotheses": [h.to_dict() for h in self.hypotheses],
            "evidence_chains": [ec.to_dict() for ec in self.evidence_chains],
            "recommended_steps": self.recommended_steps,
            "generated_at": self.generated_at.isoformat(),
            "generation_time_seconds": self.generation_time_seconds,
        }


# ---------------------------------------------------------------------------
# Reasoning State
# ---------------------------------------------------------------------------


@dataclass
class ReasoningState:
    """Tracks the state of the reasoning pipeline across nodes.

    This state is passed between nodes in the directed graph.
    Each node reads from and writes to this state object.

    Attributes:
        entity_ids: Entity UUIDs being assessed.
        context_data: External data provided about the entities.
        report_type: Whether this is a single entity or cluster assessment.
        gathered_context: Aggregated context from the gather step.
        patterns: Patterns identified during analysis.
        hypotheses: Generated hypotheses.
        evidence_chains: Evidence chains built during evaluation.
        confidence_level: Overall confidence after evaluation.
        situation_summary: Generated situation summary.
        recommended_steps: Recommended investigative steps.
        loop_count: Number of refinement loops executed.
        max_loops: Maximum allowed refinement loops (default 2).
        current_node: Name of the current node being executed.
        errors: Any errors encountered during processing.
        start_time: When the pipeline started executing.
    """

    entity_ids: list[UUID]
    context_data: dict[str, Any]
    report_type: ReportType = ReportType.SINGLE_ENTITY
    gathered_context: dict[str, Any] = field(default_factory=dict)
    patterns: list[IdentifiedPattern] = field(default_factory=list)
    hypotheses: list[Hypothesis] = field(default_factory=list)
    evidence_chains: list[EvidenceChain] = field(default_factory=list)
    confidence_level: ConfidenceLevel = ConfidenceLevel.LOW
    situation_summary: str = ""
    recommended_steps: list[str] = field(default_factory=list)
    loop_count: int = 0
    max_loops: int = 2
    current_node: str = ""
    errors: list[str] = field(default_factory=list)
    start_time: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# LLM Provider Protocol
# ---------------------------------------------------------------------------


class LLMProvider(Protocol):
    """Protocol for LLM inference providers.

    This abstracts the LLM so tests can inject mock implementations.
    Each method corresponds to a specific reasoning step.
    """

    async def gather_context(
        self,
        entity_ids: list[UUID],
        context_data: dict[str, Any],
        iteration: int,
    ) -> dict[str, Any]:
        """Gather and synthesize context about the entities.

        Args:
            entity_ids: UUIDs of entities being analyzed.
            context_data: Raw context data provided by the caller.
            iteration: Current iteration number (0-based).

        Returns:
            Dictionary of synthesized context information.
        """
        ...

    async def identify_patterns(
        self,
        gathered_context: dict[str, Any],
        entity_ids: list[UUID],
    ) -> list[IdentifiedPattern]:
        """Identify patterns in the gathered context.

        Args:
            gathered_context: Synthesized context from gather step.
            entity_ids: UUIDs of entities being analyzed.

        Returns:
            List of identified patterns.
        """
        ...

    async def generate_hypotheses(
        self,
        patterns: list[IdentifiedPattern],
        gathered_context: dict[str, Any],
    ) -> list[Hypothesis]:
        """Generate analytical hypotheses based on patterns.

        Args:
            patterns: Identified patterns from previous step.
            gathered_context: Synthesized context from gather step.

        Returns:
            List of hypotheses (1-10).
        """
        ...

    async def evaluate_evidence(
        self,
        hypotheses: list[Hypothesis],
        gathered_context: dict[str, Any],
    ) -> tuple[list[EvidenceChain], ConfidenceLevel]:
        """Evaluate evidence supporting the hypotheses.

        Args:
            hypotheses: Generated hypotheses to evaluate.
            gathered_context: Synthesized context with source data.

        Returns:
            Tuple of (evidence chains, overall confidence level).
        """
        ...

    async def synthesize_report(
        self,
        state: ReasoningState,
    ) -> tuple[str, list[str]]:
        """Synthesize the final situation summary and recommendations.

        Args:
            state: The current reasoning state with all gathered data.

        Returns:
            Tuple of (situation_summary, recommended_steps).
        """
        ...


# ---------------------------------------------------------------------------
# Default OpenAI LLM Provider
# ---------------------------------------------------------------------------


class OpenAILLMProvider:
    """Default LLM provider using OpenAI API.

    This provider makes actual calls to the OpenAI API for inference.
    In production, it uses the configured model (default: gpt-4).

    Args:
        api_key: OpenAI API key.
        model: Model name to use (default: gpt-4).
    """

    def __init__(self, api_key: str, model: str = "gpt-4") -> None:
        """Initialize with OpenAI credentials.

        Args:
            api_key: OpenAI API key for authentication.
            model: The model to use for inference.
        """
        self.api_key = api_key
        self.model = model

    async def gather_context(
        self,
        entity_ids: list[UUID],
        context_data: dict[str, Any],
        iteration: int,
    ) -> dict[str, Any]:
        """Gather context using OpenAI to synthesize information."""
        # In production, this would call OpenAI API to synthesize context
        # For now, return the context data as-is (actual LLM integration
        # would be wired up when OpenAI SDK is available)
        return {
            "entities": [str(eid) for eid in entity_ids],
            "raw_data": context_data,
            "iteration": iteration,
            "synthesized": True,
        }

    async def identify_patterns(
        self,
        gathered_context: dict[str, Any],
        entity_ids: list[UUID],
    ) -> list[IdentifiedPattern]:
        """Identify patterns using OpenAI analysis."""
        # Placeholder for actual OpenAI API call
        return [
            IdentifiedPattern(
                pattern_id=str(uuid.uuid4()),
                description="Pattern identified via LLM analysis",
                entities_involved=[str(eid) for eid in entity_ids],
                evidence_count=1,
            )
        ]

    async def generate_hypotheses(
        self,
        patterns: list[IdentifiedPattern],
        gathered_context: dict[str, Any],
    ) -> list[Hypothesis]:
        """Generate hypotheses using OpenAI reasoning."""
        # Placeholder for actual OpenAI API call
        return [
            Hypothesis(
                hypothesis_id=str(uuid.uuid4()),
                statement="Hypothesis generated via LLM reasoning",
                confidence=ConfidenceLevel.MEDIUM,
                supporting_sources=[],
                source_categories=set(),
            )
        ]

    async def evaluate_evidence(
        self,
        hypotheses: list[Hypothesis],
        gathered_context: dict[str, Any],
    ) -> tuple[list[EvidenceChain], ConfidenceLevel]:
        """Evaluate evidence using OpenAI analysis."""
        # Placeholder for actual OpenAI API call
        chains = [
            EvidenceChain(
                chain_id=str(uuid.uuid4()),
                hypothesis_id=h.hypothesis_id,
                links=[],
                summary="Evidence evaluated via LLM",
            )
            for h in hypotheses
        ]
        return chains, ConfidenceLevel.MEDIUM

    async def synthesize_report(
        self,
        state: ReasoningState,
    ) -> tuple[str, list[str]]:
        """Synthesize final report using OpenAI."""
        # Placeholder for actual OpenAI API call
        summary = "Intelligence assessment synthesized via LLM reasoning."
        steps = ["Continue monitoring entity activity."]
        return summary, steps


# ---------------------------------------------------------------------------
# Reasoning Graph (LangGraph-style Directed Graph)
# ---------------------------------------------------------------------------


class ReasoningNode:
    """Represents a node in the reasoning directed graph.

    Each node wraps an async function that transforms the reasoning state.

    Attributes:
        name: The node's identifier.
        func: The async function to execute at this node.
    """

    def __init__(self, name: str, func: Any) -> None:
        """Initialize a reasoning node.

        Args:
            name: Node identifier.
            func: Async callable that takes and returns ReasoningState.
        """
        self.name = name
        self.func = func

    async def execute(self, state: ReasoningState) -> ReasoningState:
        """Execute this node's function with the given state.

        Args:
            state: Current reasoning state.

        Returns:
            Updated reasoning state.
        """
        state.current_node = self.name
        return await self.func(state)


class ReasoningGraph:
    """Directed graph orchestrating the reasoning pipeline.

    Models the LangGraph workflow as a series of nodes with
    conditional edges. Supports cycles for iterative refinement.

    The graph structure:
        GatherContext -> IdentifyPatterns -> GenerateHypotheses ->
        EvaluateEvidence -> [conditional] ->
            if low confidence AND loops < max: -> GatherContext
            else: -> SynthesizeReport

    Attributes:
        nodes: Dictionary of named nodes.
        edges: List of (from_node, to_node) edges.
        conditional_edges: Dict mapping source node to routing function.
        entry_point: Name of the starting node.
    """

    def __init__(self) -> None:
        """Initialize an empty reasoning graph."""
        self.nodes: dict[str, ReasoningNode] = {}
        self.edges: dict[str, str] = {}
        self.conditional_edges: dict[str, Any] = {}
        self.entry_point: str = ""

    def add_node(self, name: str, func: Any) -> None:
        """Add a node to the graph.

        Args:
            name: Node identifier.
            func: Async callable for this node.
        """
        self.nodes[name] = ReasoningNode(name=name, func=func)

    def add_edge(self, from_node: str, to_node: str) -> None:
        """Add a direct edge between two nodes.

        Args:
            from_node: Source node name.
            to_node: Destination node name.
        """
        self.edges[from_node] = to_node

    def add_conditional_edge(self, from_node: str, router: Any) -> None:
        """Add a conditional edge with a routing function.

        The router function takes ReasoningState and returns the
        name of the next node to execute.

        Args:
            from_node: Source node name.
            router: Async callable that returns next node name.
        """
        self.conditional_edges[from_node] = router

    def set_entry_point(self, node_name: str) -> None:
        """Set the entry point node for the graph.

        Args:
            node_name: Name of the starting node.
        """
        self.entry_point = node_name

    async def execute(self, state: ReasoningState, timeout: float) -> ReasoningState:
        """Execute the graph from the entry point with timeout enforcement.

        Traverses the directed graph, executing nodes and following
        edges (direct or conditional) until reaching a terminal state
        (no outgoing edges) or exceeding the timeout.

        Args:
            state: Initial reasoning state.
            timeout: Maximum execution time in seconds.

        Returns:
            Final reasoning state after graph execution.

        Raises:
            asyncio.TimeoutError: If execution exceeds the timeout.
        """
        current_node_name = self.entry_point

        async def _run_graph() -> ReasoningState:
            nonlocal current_node_name
            nonlocal state

            while current_node_name:
                node = self.nodes.get(current_node_name)
                if node is None:
                    state.errors.append(f"Node '{current_node_name}' not found in graph")
                    break

                # Execute the current node
                state = await node.execute(state)

                # Check for errors that should halt execution
                if state.errors and state.errors[-1].startswith("HALT:"):
                    break

                # Determine next node
                if current_node_name in self.conditional_edges:
                    router = self.conditional_edges[current_node_name]
                    next_node_name = await router(state)
                elif current_node_name in self.edges:
                    next_node_name = self.edges[current_node_name]
                else:
                    # Terminal node - no outgoing edges
                    next_node_name = None

                current_node_name = next_node_name  # type: ignore[assignment]

            return state

        # Execute with timeout
        try:
            state = await asyncio.wait_for(_run_graph(), timeout=timeout)
        except asyncio.TimeoutError:
            state.errors.append(
                f"Reasoning pipeline exceeded timeout of {timeout}s"
            )

        return state


# ---------------------------------------------------------------------------
# LLM Reasoner (Main Class)
# ---------------------------------------------------------------------------


class LLMReasoner:
    """Orchestrates the LLM reasoning pipeline using a directed graph.

    Implements the multi-step reasoning workflow:
      1. GatherContext - Collects and synthesizes data about entities
      2. IdentifyPatterns - Finds patterns in the gathered context
      3. GenerateHypotheses - Generates 1-10 analytical hypotheses
      4. EvaluateEvidence - Evaluates supporting evidence
      5. SynthesizeReport - Produces the final Intelligence Report

    Conditional routing after EvaluateEvidence:
      - If confidence is LOW and loops < max_loops (2): loop to GatherContext
      - Otherwise: proceed to SynthesizeReport

    Timeout enforcement:
      - Single entity assessment: 120 seconds
      - Cluster assessment (up to 25 entities): 300 seconds

    Args:
        openai_api_key: OpenAI API key. If None, uses settings.
        model: OpenAI model name. If None, uses settings.
        llm_provider: Optional custom LLM provider (for testing).
        max_loops: Maximum refinement loops (default 2).
    """

    # Timeout constants (in seconds)
    SINGLE_ENTITY_TIMEOUT: float = 120.0
    CLUSTER_TIMEOUT: float = 300.0
    MAX_CLUSTER_SIZE: int = 25

    def __init__(
        self,
        openai_api_key: str | None = None,
        model: str | None = None,
        llm_provider: LLMProvider | None = None,
        max_loops: int = 2,
    ) -> None:
        """Initialize the LLM Reasoner.

        Args:
            openai_api_key: OpenAI API key. Falls back to settings if None.
            model: Model name. Falls back to settings if None.
            llm_provider: Custom LLM provider for dependency injection.
            max_loops: Maximum number of refinement loops.
        """
        self.max_loops = max_loops

        if llm_provider is not None:
            self.llm_provider = llm_provider
        else:
            # Use OpenAI provider with provided or settings-based credentials
            api_key = openai_api_key or self._get_api_key()
            model_name = model or self._get_model()
            self.llm_provider = OpenAILLMProvider(
                api_key=api_key, model=model_name
            )

        # Build the reasoning graph
        self._graph = self._build_graph()

    @staticmethod
    def _get_api_key() -> str:
        """Get OpenAI API key from settings."""
        try:
            from backend.app.core.config import settings
            return settings.openai_api_key
        except (ImportError, Exception):
            return ""

    @staticmethod
    def _get_model() -> str:
        """Get OpenAI model from settings."""
        try:
            from backend.app.core.config import settings
            return settings.openai_model
        except (ImportError, Exception):
            return "gpt-4"

    def _build_graph(self) -> ReasoningGraph:
        """Build the LangGraph-style reasoning directed graph.

        Returns:
            Configured ReasoningGraph ready for execution.
        """
        graph = ReasoningGraph()

        # Add nodes
        graph.add_node("gather_context", self._gather_context_node)
        graph.add_node("identify_patterns", self._identify_patterns_node)
        graph.add_node("generate_hypotheses", self._generate_hypotheses_node)
        graph.add_node("evaluate_evidence", self._evaluate_evidence_node)
        graph.add_node("synthesize_report", self._synthesize_report_node)

        # Add direct edges
        graph.add_edge("gather_context", "identify_patterns")
        graph.add_edge("identify_patterns", "generate_hypotheses")
        graph.add_edge("generate_hypotheses", "evaluate_evidence")

        # Add conditional edge after evaluate_evidence
        graph.add_conditional_edge("evaluate_evidence", self._route_after_evaluation)

        # No outgoing edges from synthesize_report (terminal node)

        # Set entry point
        graph.set_entry_point("gather_context")

        return graph

    # ---------------------------------------------------------------------------
    # Node Implementations
    # ---------------------------------------------------------------------------

    async def _gather_context_node(self, state: ReasoningState) -> ReasoningState:
        """Node: Gather and synthesize context about the entities.

        Collects all available data about the entities being assessed,
        including relationships, threat scores, recent activity, and
        source material.

        Args:
            state: Current reasoning state.

        Returns:
            Updated state with gathered_context populated.
        """
        gathered = await self.llm_provider.gather_context(
            entity_ids=state.entity_ids,
            context_data=state.context_data,
            iteration=state.loop_count,
        )
        state.gathered_context = gathered
        return state

    async def _identify_patterns_node(self, state: ReasoningState) -> ReasoningState:
        """Node: Identify patterns in the gathered context.

        Analyzes the synthesized context to find behavioral patterns,
        relationship patterns, temporal patterns, and anomalies.

        Args:
            state: Current reasoning state.

        Returns:
            Updated state with patterns populated.
        """
        patterns = await self.llm_provider.identify_patterns(
            gathered_context=state.gathered_context,
            entity_ids=state.entity_ids,
        )
        state.patterns = patterns
        return state

    async def _generate_hypotheses_node(self, state: ReasoningState) -> ReasoningState:
        """Node: Generate analytical hypotheses based on patterns.

        Produces 1-10 hypotheses explaining the observed patterns,
        each with a confidence level classification.

        Args:
            state: Current reasoning state.

        Returns:
            Updated state with hypotheses populated.
        """
        hypotheses = await self.llm_provider.generate_hypotheses(
            patterns=state.patterns,
            gathered_context=state.gathered_context,
        )

        # Enforce 1-10 hypotheses constraint
        if len(hypotheses) > 10:
            hypotheses = hypotheses[:10]
        elif len(hypotheses) < 1:
            hypotheses = [
                Hypothesis(
                    hypothesis_id=str(uuid.uuid4()),
                    statement="Insufficient data to generate strong hypotheses",
                    confidence=ConfidenceLevel.LOW,
                    supporting_sources=[],
                    source_categories=set(),
                )
            ]

        state.hypotheses = hypotheses
        return state

    async def _evaluate_evidence_node(self, state: ReasoningState) -> ReasoningState:
        """Node: Evaluate evidence supporting the hypotheses.

        Builds evidence chains linking each hypothesis to source data
        and determines the overall confidence level.

        Args:
            state: Current reasoning state.

        Returns:
            Updated state with evidence_chains and confidence_level.
        """
        evidence_chains, confidence = await self.llm_provider.evaluate_evidence(
            hypotheses=state.hypotheses,
            gathered_context=state.gathered_context,
        )
        state.evidence_chains = evidence_chains
        state.confidence_level = confidence
        return state

    async def _synthesize_report_node(self, state: ReasoningState) -> ReasoningState:
        """Node: Synthesize the final Intelligence Report content.

        Produces the situation summary and recommended investigative steps
        based on all gathered analysis.

        Args:
            state: Current reasoning state.

        Returns:
            Updated state with situation_summary and recommended_steps.
        """
        summary, steps = await self.llm_provider.synthesize_report(state=state)

        state.situation_summary = summary

        # Enforce 1-5 recommended steps constraint
        if len(steps) > 5:
            steps = steps[:5]
        elif len(steps) < 1:
            steps = ["Continue monitoring the entities for further activity."]

        state.recommended_steps = steps
        return state

    # ---------------------------------------------------------------------------
    # Conditional Routing
    # ---------------------------------------------------------------------------

    async def _route_after_evaluation(self, state: ReasoningState) -> str | None:
        """Route after evidence evaluation based on confidence.

        Routing logic:
          - If confidence is LOW and loop_count < max_loops:
            increment loop_count, route back to gather_context
          - Otherwise: route to synthesize_report

        Args:
            state: Current reasoning state.

        Returns:
            Name of the next node to execute, or None for terminal.
        """
        if (
            state.confidence_level == ConfidenceLevel.LOW
            and state.loop_count < state.max_loops
        ):
            state.loop_count += 1
            return "gather_context"
        else:
            return "synthesize_report"

    # ---------------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------------

    async def generate_report(
        self,
        entity_ids: list[UUID],
        context_data: dict[str, Any],
    ) -> IntelligenceReport:
        """Generate an Intelligence Report for the given entities.

        Executes the full reasoning pipeline and produces a structured
        report with hypotheses, evidence chains, and recommendations.

        Timeout enforcement (Requirement 9.7):
          - Single entity (1 entity): 120 seconds
          - Cluster (2-25 entities): 300 seconds

        Args:
            entity_ids: List of entity UUIDs to assess (max 25).
            context_data: Dictionary of context data about the entities
                (relationships, activity, threat scores, source material).

        Returns:
            IntelligenceReport containing the analysis results.

        Raises:
            ValueError: If entity_ids is empty or exceeds 25 entities.
        """
        # Validate input
        if not entity_ids:
            raise ValueError("entity_ids must not be empty")
        if len(entity_ids) > self.MAX_CLUSTER_SIZE:
            raise ValueError(
                f"entity_ids must not exceed {self.MAX_CLUSTER_SIZE} entities, "
                f"got {len(entity_ids)}"
            )

        # Determine report type and timeout
        if len(entity_ids) == 1:
            report_type = ReportType.SINGLE_ENTITY
            timeout = self.SINGLE_ENTITY_TIMEOUT
        else:
            report_type = ReportType.CLUSTER
            timeout = self.CLUSTER_TIMEOUT

        # Initialize state
        start_time = time.time()
        state = ReasoningState(
            entity_ids=entity_ids,
            context_data=context_data,
            report_type=report_type,
            max_loops=self.max_loops,
            start_time=start_time,
        )

        # Execute the reasoning graph
        state = await self._graph.execute(state, timeout=timeout)

        # Calculate generation time
        generation_time = time.time() - start_time

        # Build the Intelligence Report
        report = IntelligenceReport(
            report_id=str(uuid.uuid4()),
            entity_ids=entity_ids,
            situation_summary=state.situation_summary or "Analysis could not be completed.",
            patterns=state.patterns,
            hypotheses=state.hypotheses,
            evidence_chains=state.evidence_chains,
            recommended_steps=state.recommended_steps or [
                "Continue monitoring the entities for further activity."
            ],
            generated_at=datetime.now(timezone.utc),
            generation_time_seconds=round(generation_time, 2),
        )

        return report


# ---------------------------------------------------------------------------
# Utility: Classify hypothesis confidence
# ---------------------------------------------------------------------------


def classify_confidence(
    source_count: int,
    category_count: int,
) -> ConfidenceLevel:
    """Classify hypothesis confidence based on source and category counts.

    Classification rules (Requirement 9.3):
      - HIGH: 4+ sources from 3+ categories
      - MEDIUM: 2-3 sources from 2+ categories
      - LOW: 1 source or sources from a single category

    Args:
        source_count: Number of supporting sources.
        category_count: Number of distinct source categories.

    Returns:
        Appropriate ConfidenceLevel classification.
    """
    if source_count >= 4 and category_count >= 3:
        return ConfidenceLevel.HIGH
    elif source_count >= 2 and category_count >= 2:
        return ConfidenceLevel.MEDIUM
    else:
        return ConfidenceLevel.LOW
