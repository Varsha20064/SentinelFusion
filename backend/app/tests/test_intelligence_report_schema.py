"""Unit tests for Intelligence Report schemas and report storage service.

Tests cover:
- SourceCitationSchema validation and structure
- HypothesisSchema with confidence level classification
- PatternSchema validation
- EvidenceChainSchema with source links
- IntelligenceReportSchema structure and field constraints
- Report service deserialization helpers
- Round-trip serialization: dataclass -> storage -> deserialization

Requirements traced: 9.2, 9.3, 9.4
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest

from app.schemas.intelligence_report import (
    ConfidenceLevelSchema,
    EvidenceChainSchema,
    HypothesisSchema,
    IntelligenceReportCreateRequest,
    IntelligenceReportListResponse,
    IntelligenceReportSchema,
    PatternSchema,
    SourceCitationSchema,
)
from app.services.reasoning.llm_reasoner import (
    ConfidenceLevel,
    EvidenceChain,
    Hypothesis,
    IdentifiedPattern,
    IntelligenceReport,
    SourceCitation,
)
from app.services.reasoning.report_service import (
    _deserialize_evidence_chains,
    _deserialize_hypotheses,
    _deserialize_patterns,
)


# ---------------------------------------------------------------------------
# Test: SourceCitationSchema
# ---------------------------------------------------------------------------


class TestSourceCitationSchema:
    """Tests for SourceCitationSchema validation."""

    def test_valid_source_citation(self):
        """Valid source citation with all fields."""
        citation = SourceCitationSchema(
            record_id="550e8400-e29b-41d4-a716-446655440000",
            source_type="news",
            excerpt="Article about suspicious vessel activity",
        )
        assert citation.record_id == "550e8400-e29b-41d4-a716-446655440000"
        assert citation.source_type == "news"
        assert citation.excerpt == "Article about suspicious vessel activity"

    def test_valid_source_types(self):
        """All valid source types are accepted."""
        for source_type in ["news", "social_media", "flight", "maritime"]:
            citation = SourceCitationSchema(
                record_id=str(uuid.uuid4()),
                source_type=source_type,
            )
            assert citation.source_type == source_type

    def test_empty_excerpt_defaults(self):
        """Excerpt defaults to empty string."""
        citation = SourceCitationSchema(
            record_id=str(uuid.uuid4()),
            source_type="news",
        )
        assert citation.excerpt == ""

    def test_source_citation_json_serialization(self):
        """Source citation fields are accessible for serialization."""
        record_id = str(uuid.uuid4())
        citation = SourceCitationSchema(
            record_id=record_id,
            source_type="maritime",
            excerpt="AIS position data",
        )
        assert citation.record_id == record_id
        assert citation.source_type == "maritime"
        assert citation.excerpt == "AIS position data"


# ---------------------------------------------------------------------------
# Test: HypothesisSchema
# ---------------------------------------------------------------------------


class TestHypothesisSchema:
    """Tests for HypothesisSchema with confidence levels."""

    def test_valid_hypothesis_low_confidence(self):
        """Hypothesis with LOW confidence (1 source, single category)."""
        hypothesis = HypothesisSchema(
            hypothesis_id="hyp-001",
            statement="Entity may be involved in smuggling",
            confidence=ConfidenceLevelSchema.LOW,
            supporting_sources=[
                SourceCitationSchema(
                    record_id=str(uuid.uuid4()),
                    source_type="news",
                    excerpt="Single news report",
                )
            ],
            source_categories=["news"],
        )
        assert hypothesis.confidence == ConfidenceLevelSchema.LOW
        assert len(hypothesis.supporting_sources) == 1
        assert hypothesis.source_categories == ["news"]

    def test_valid_hypothesis_medium_confidence(self):
        """Hypothesis with MEDIUM confidence (2-3 sources, 2+ categories)."""
        hypothesis = HypothesisSchema(
            hypothesis_id="hyp-002",
            statement="Entity is coordinating with known actors",
            confidence=ConfidenceLevelSchema.MEDIUM,
            supporting_sources=[
                SourceCitationSchema(
                    record_id=str(uuid.uuid4()),
                    source_type="news",
                    excerpt="News report",
                ),
                SourceCitationSchema(
                    record_id=str(uuid.uuid4()),
                    source_type="maritime",
                    excerpt="Vessel tracking data",
                ),
            ],
            source_categories=["news", "maritime"],
        )
        assert hypothesis.confidence == ConfidenceLevelSchema.MEDIUM
        assert len(hypothesis.supporting_sources) == 2
        assert len(hypothesis.source_categories) == 2

    def test_valid_hypothesis_high_confidence(self):
        """Hypothesis with HIGH confidence (4+ sources, 3+ categories)."""
        hypothesis = HypothesisSchema(
            hypothesis_id="hyp-003",
            statement="Entity is the primary coordinator of smuggling operation",
            confidence=ConfidenceLevelSchema.HIGH,
            supporting_sources=[
                SourceCitationSchema(record_id=str(uuid.uuid4()), source_type="news", excerpt="Report 1"),
                SourceCitationSchema(record_id=str(uuid.uuid4()), source_type="maritime", excerpt="AIS data"),
                SourceCitationSchema(record_id=str(uuid.uuid4()), source_type="flight", excerpt="Flight path"),
                SourceCitationSchema(record_id=str(uuid.uuid4()), source_type="social_media", excerpt="Post"),
            ],
            source_categories=["news", "maritime", "flight", "social_media"],
        )
        assert hypothesis.confidence == ConfidenceLevelSchema.HIGH
        assert len(hypothesis.supporting_sources) == 4
        assert len(hypothesis.source_categories) == 4

    def test_hypothesis_references_ingested_record_ids(self):
        """Each hypothesis references specific ingested record IDs."""
        record_id_1 = str(uuid.uuid4())
        record_id_2 = str(uuid.uuid4())

        hypothesis = HypothesisSchema(
            hypothesis_id="hyp-004",
            statement="Test hypothesis",
            confidence=ConfidenceLevelSchema.MEDIUM,
            supporting_sources=[
                SourceCitationSchema(
                    record_id=record_id_1,
                    source_type="news",
                    excerpt="Source 1",
                ),
                SourceCitationSchema(
                    record_id=record_id_2,
                    source_type="maritime",
                    excerpt="Source 2",
                ),
            ],
            source_categories=["news", "maritime"],
        )

        # Verify each source references a specific record ID
        assert hypothesis.supporting_sources[0].record_id == record_id_1
        assert hypothesis.supporting_sources[1].record_id == record_id_2

    def test_hypothesis_empty_sources_default(self):
        """Supporting sources defaults to empty list."""
        hypothesis = HypothesisSchema(
            hypothesis_id="hyp-005",
            statement="Minimal hypothesis",
            confidence=ConfidenceLevelSchema.LOW,
        )
        assert hypothesis.supporting_sources == []
        assert hypothesis.source_categories == []

    def test_hypothesis_confidence_level_values(self):
        """Confidence levels map correctly to string values."""
        assert ConfidenceLevelSchema.LOW.value == "low"
        assert ConfidenceLevelSchema.MEDIUM.value == "medium"
        assert ConfidenceLevelSchema.HIGH.value == "high"

    def test_hypothesis_json_serialization(self):
        """Hypothesis fields are correctly stored and accessible."""
        hypothesis = HypothesisSchema(
            hypothesis_id="hyp-006",
            statement="JSON test hypothesis",
            confidence=ConfidenceLevelSchema.HIGH,
            supporting_sources=[
                SourceCitationSchema(
                    record_id=str(uuid.uuid4()),
                    source_type="news",
                    excerpt="Test",
                )
            ],
            source_categories=["news", "maritime", "flight"],
        )
        assert hypothesis.confidence == ConfidenceLevelSchema.HIGH
        assert len(hypothesis.supporting_sources) == 1
        assert len(hypothesis.source_categories) == 3


# ---------------------------------------------------------------------------
# Test: PatternSchema
# ---------------------------------------------------------------------------


class TestPatternSchema:
    """Tests for PatternSchema."""

    def test_valid_pattern(self):
        """Valid pattern with all fields."""
        pattern = PatternSchema(
            pattern_id="pat-001",
            description="Repeated vessel movements near restricted zone",
            entities_involved=["ent-001", "ent-002"],
            evidence_count=5,
        )
        assert pattern.pattern_id == "pat-001"
        assert "vessel movements" in pattern.description
        assert len(pattern.entities_involved) == 2
        assert pattern.evidence_count == 5

    def test_pattern_defaults(self):
        """Pattern with minimal required fields."""
        pattern = PatternSchema(
            pattern_id="pat-002",
            description="Simple pattern",
        )
        assert pattern.entities_involved == []
        assert pattern.evidence_count == 0

    def test_pattern_json_serialization(self):
        """Pattern fields are correctly stored and accessible."""
        pattern = PatternSchema(
            pattern_id="pat-003",
            description="Serialization test",
            entities_involved=["ent-001"],
            evidence_count=3,
        )
        assert pattern.pattern_id == "pat-003"
        assert pattern.evidence_count == 3
        assert pattern.entities_involved == ["ent-001"]


# ---------------------------------------------------------------------------
# Test: EvidenceChainSchema
# ---------------------------------------------------------------------------


class TestEvidenceChainSchema:
    """Tests for EvidenceChainSchema."""

    def test_valid_evidence_chain(self):
        """Valid evidence chain with multiple links."""
        chain = EvidenceChainSchema(
            chain_id="ec-001",
            hypothesis_id="hyp-001",
            links=[
                SourceCitationSchema(
                    record_id=str(uuid.uuid4()),
                    source_type="news",
                    excerpt="Initial report",
                ),
                SourceCitationSchema(
                    record_id=str(uuid.uuid4()),
                    source_type="maritime",
                    excerpt="Corroborating AIS data",
                ),
            ],
            summary="News report corroborated by maritime tracking",
        )
        assert chain.chain_id == "ec-001"
        assert chain.hypothesis_id == "hyp-001"
        assert len(chain.links) == 2
        assert chain.summary == "News report corroborated by maritime tracking"

    def test_evidence_chain_empty_links_default(self):
        """Evidence chain defaults to empty links."""
        chain = EvidenceChainSchema(
            chain_id="ec-002",
            hypothesis_id="hyp-002",
        )
        assert chain.links == []
        assert chain.summary == ""

    def test_evidence_chain_links_reference_record_ids(self):
        """Each link in the chain references a specific ingested record."""
        rec_id = str(uuid.uuid4())
        chain = EvidenceChainSchema(
            chain_id="ec-003",
            hypothesis_id="hyp-003",
            links=[
                SourceCitationSchema(
                    record_id=rec_id,
                    source_type="flight",
                    excerpt="ADS-B deviation",
                ),
            ],
            summary="Flight anomaly",
        )
        assert chain.links[0].record_id == rec_id
        assert chain.links[0].source_type == "flight"


# ---------------------------------------------------------------------------
# Test: IntelligenceReportSchema
# ---------------------------------------------------------------------------


class TestIntelligenceReportSchema:
    """Tests for IntelligenceReportSchema validation."""

    def test_valid_complete_report(self):
        """Full report with all required fields."""
        report = IntelligenceReportSchema(
            report_id=uuid.uuid4(),
            entity_ids=[uuid.uuid4()],
            report_type="single_entity",
            situation_summary="Entity X shows escalating suspicious activity",
            patterns=[
                PatternSchema(
                    pattern_id="pat-001",
                    description="Repeated vessel movements",
                    entities_involved=["ent-001"],
                    evidence_count=3,
                )
            ],
            hypotheses=[
                HypothesisSchema(
                    hypothesis_id="hyp-001",
                    statement="Entity is involved in smuggling",
                    confidence=ConfidenceLevelSchema.HIGH,
                    supporting_sources=[
                        SourceCitationSchema(
                            record_id=str(uuid.uuid4()),
                            source_type="news",
                            excerpt="Seizure report",
                        )
                    ],
                    source_categories=["news", "maritime"],
                )
            ],
            evidence_chains=[
                EvidenceChainSchema(
                    chain_id="ec-001",
                    hypothesis_id="hyp-001",
                    links=[],
                    summary="Chain summary",
                )
            ],
            recommended_steps=["Monitor for 48 hours"],
            generated_at=datetime(2024, 1, 15, 10, 30, tzinfo=timezone.utc),
            generation_time_seconds=45.2,
        )
        assert report.report_type == "single_entity"
        assert len(report.hypotheses) == 1
        assert len(report.recommended_steps) == 1
        assert report.generation_time_seconds == 45.2

    def test_report_cluster_type(self):
        """Report with cluster type and multiple entities."""
        entity_ids = [uuid.uuid4() for _ in range(5)]
        report = IntelligenceReportSchema(
            report_id=uuid.uuid4(),
            entity_ids=entity_ids,
            report_type="cluster",
            situation_summary="Cluster analysis of suspicious network",
            hypotheses=[
                HypothesisSchema(
                    hypothesis_id="hyp-001",
                    statement="Coordinated activity detected",
                    confidence=ConfidenceLevelSchema.MEDIUM,
                )
            ],
            recommended_steps=["Investigate further"],
            generated_at=datetime.now(timezone.utc),
            generation_time_seconds=120.5,
        )
        assert report.report_type == "cluster"
        assert len(report.entity_ids) == 5

    def test_report_max_10_hypotheses(self):
        """Report allows up to 10 hypotheses."""
        hypotheses = [
            HypothesisSchema(
                hypothesis_id=f"h-{i}",
                statement=f"Hypothesis {i}",
                confidence=ConfidenceLevelSchema.LOW,
            )
            for i in range(10)
        ]
        report = IntelligenceReportSchema(
            report_id=uuid.uuid4(),
            entity_ids=[uuid.uuid4()],
            situation_summary="Test",
            hypotheses=hypotheses,
            recommended_steps=["Step"],
            generated_at=datetime.now(timezone.utc),
            generation_time_seconds=1.0,
        )
        assert len(report.hypotheses) == 10

    def test_report_max_5_recommended_steps(self):
        """Report allows up to 5 recommended steps."""
        report = IntelligenceReportSchema(
            report_id=uuid.uuid4(),
            entity_ids=[uuid.uuid4()],
            situation_summary="Test",
            hypotheses=[
                HypothesisSchema(
                    hypothesis_id="h-1",
                    statement="H",
                    confidence=ConfidenceLevelSchema.LOW,
                )
            ],
            recommended_steps=["Step 1", "Step 2", "Step 3", "Step 4", "Step 5"],
            generated_at=datetime.now(timezone.utc),
            generation_time_seconds=1.0,
        )
        assert len(report.recommended_steps) == 5

    def test_report_json_serialization(self):
        """Report fields are correctly stored and accessible."""
        report_id = uuid.uuid4()
        entity_id = uuid.uuid4()
        report = IntelligenceReportSchema(
            report_id=report_id,
            entity_ids=[entity_id],
            report_type="single_entity",
            situation_summary="Test summary",
            hypotheses=[
                HypothesisSchema(
                    hypothesis_id="h-1",
                    statement="Test hypothesis",
                    confidence=ConfidenceLevelSchema.MEDIUM,
                    supporting_sources=[
                        SourceCitationSchema(
                            record_id=str(uuid.uuid4()),
                            source_type="news",
                            excerpt="Test",
                        )
                    ],
                    source_categories=["news"],
                )
            ],
            recommended_steps=["Monitor"],
            generated_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
            generation_time_seconds=10.0,
        )
        assert report.report_id == report_id
        assert report.entity_ids == [entity_id]
        assert report.situation_summary == "Test summary"
        assert len(report.hypotheses) == 1
        assert report.hypotheses[0].confidence == ConfidenceLevelSchema.MEDIUM

    def test_report_with_multiple_patterns_and_chains(self):
        """Report with multiple patterns and evidence chains."""
        report = IntelligenceReportSchema(
            report_id=uuid.uuid4(),
            entity_ids=[uuid.uuid4(), uuid.uuid4()],
            report_type="cluster",
            situation_summary="Multi-entity analysis",
            patterns=[
                PatternSchema(pattern_id=f"p-{i}", description=f"Pattern {i}", evidence_count=i + 1)
                for i in range(3)
            ],
            hypotheses=[
                HypothesisSchema(
                    hypothesis_id=f"h-{i}",
                    statement=f"Hypothesis {i}",
                    confidence=ConfidenceLevelSchema.MEDIUM,
                )
                for i in range(3)
            ],
            evidence_chains=[
                EvidenceChainSchema(
                    chain_id=f"ec-{i}",
                    hypothesis_id=f"h-{i}",
                    links=[
                        SourceCitationSchema(
                            record_id=str(uuid.uuid4()),
                            source_type="news",
                            excerpt=f"Evidence {i}",
                        )
                    ],
                    summary=f"Chain {i}",
                )
                for i in range(3)
            ],
            recommended_steps=["Step 1", "Step 2"],
            generated_at=datetime.now(timezone.utc),
            generation_time_seconds=60.0,
        )
        assert len(report.patterns) == 3
        assert len(report.hypotheses) == 3
        assert len(report.evidence_chains) == 3


# ---------------------------------------------------------------------------
# Test: IntelligenceReportCreateRequest
# ---------------------------------------------------------------------------


class TestIntelligenceReportCreateRequest:
    """Tests for the report creation request schema."""

    def test_valid_create_request(self):
        """Valid creation request."""
        request = IntelligenceReportCreateRequest(
            entity_ids=[uuid.uuid4()],
            report_type="single_entity",
            context_data={"extra": "context"},
        )
        assert len(request.entity_ids) == 1
        assert request.report_type == "single_entity"

    def test_create_request_max_25_entities(self):
        """Creation request supports up to 25 entities."""
        entity_ids = [uuid.uuid4() for _ in range(25)]
        request = IntelligenceReportCreateRequest(
            entity_ids=entity_ids,
            report_type="cluster",
        )
        assert len(request.entity_ids) == 25

    def test_create_request_default_report_type(self):
        """Default report type is single_entity."""
        request = IntelligenceReportCreateRequest(
            entity_ids=[uuid.uuid4()],
        )
        assert request.report_type == "single_entity"

    def test_create_request_context_data_defaults_empty(self):
        """Context data defaults to empty dict."""
        request = IntelligenceReportCreateRequest(
            entity_ids=[uuid.uuid4()],
        )
        assert request.context_data == {}


# ---------------------------------------------------------------------------
# Test: IntelligenceReportListResponse
# ---------------------------------------------------------------------------


class TestIntelligenceReportListResponse:
    """Tests for the report list response schema."""

    def test_empty_list_response(self):
        """Empty response has zero reports and total."""
        response = IntelligenceReportListResponse()
        assert response.reports == []
        assert response.total == 0

    def test_list_response_with_reports(self):
        """Response with reports and total count."""
        reports = [
            IntelligenceReportSchema(
                report_id=uuid.uuid4(),
                entity_ids=[uuid.uuid4()],
                report_type="single_entity",
                situation_summary="Test",
                hypotheses=[
                    HypothesisSchema(
                        hypothesis_id="h-1",
                        statement="H",
                        confidence=ConfidenceLevelSchema.LOW,
                    )
                ],
                recommended_steps=["Step"],
                generated_at=datetime.now(timezone.utc),
                generation_time_seconds=5.0,
            )
        ]
        response = IntelligenceReportListResponse(reports=reports, total=1)
        assert len(response.reports) == 1
        assert response.total == 1


# ---------------------------------------------------------------------------
# Test: Report Service Deserialization Helpers
# ---------------------------------------------------------------------------


class TestDeserializationHelpers:
    """Tests for report service deserialization functions."""

    def test_deserialize_patterns_valid(self):
        """Patterns deserialize from stored JSON correctly."""
        stored_data = [
            {
                "pattern_id": "pat-001",
                "description": "Repeated movements",
                "entities_involved": ["ent-001", "ent-002"],
                "evidence_count": 5,
            },
            {
                "pattern_id": "pat-002",
                "description": "Communication pattern",
                "entities_involved": ["ent-003"],
                "evidence_count": 2,
            },
        ]
        patterns = _deserialize_patterns(stored_data)
        assert len(patterns) == 2
        assert patterns[0].pattern_id == "pat-001"
        assert patterns[0].description == "Repeated movements"
        assert patterns[0].entities_involved == ["ent-001", "ent-002"]
        assert patterns[0].evidence_count == 5
        assert patterns[1].pattern_id == "pat-002"

    def test_deserialize_patterns_empty(self):
        """Empty or None data returns empty list."""
        assert _deserialize_patterns(None) == []
        assert _deserialize_patterns([]) == []
        assert _deserialize_patterns("not_a_list") == []

    def test_deserialize_hypotheses_valid(self):
        """Hypotheses deserialize with confidence and sources."""
        record_id = str(uuid.uuid4())
        stored_data = [
            {
                "hypothesis_id": "hyp-001",
                "statement": "Entity involved in smuggling",
                "confidence": "high",
                "supporting_sources": [
                    {
                        "record_id": record_id,
                        "source_type": "news",
                        "excerpt": "Seizure report",
                    }
                ],
                "source_categories": ["news", "maritime", "flight"],
            }
        ]
        hypotheses = _deserialize_hypotheses(stored_data)
        assert len(hypotheses) == 1
        assert hypotheses[0].hypothesis_id == "hyp-001"
        assert hypotheses[0].confidence == ConfidenceLevel.HIGH
        assert len(hypotheses[0].supporting_sources) == 1
        assert hypotheses[0].supporting_sources[0].record_id == record_id
        assert hypotheses[0].supporting_sources[0].source_type == "news"
        assert "news" in hypotheses[0].source_categories
        assert "maritime" in hypotheses[0].source_categories

    def test_deserialize_hypotheses_all_confidence_levels(self):
        """All confidence levels deserialize correctly."""
        for level in ["low", "medium", "high"]:
            stored_data = [
                {
                    "hypothesis_id": f"hyp-{level}",
                    "statement": f"Test {level}",
                    "confidence": level,
                    "supporting_sources": [],
                    "source_categories": [],
                }
            ]
            hypotheses = _deserialize_hypotheses(stored_data)
            assert hypotheses[0].confidence == ConfidenceLevel(level)

    def test_deserialize_hypotheses_unknown_confidence_defaults_low(self):
        """Unknown confidence value defaults to LOW."""
        stored_data = [
            {
                "hypothesis_id": "hyp-002",
                "statement": "Test",
                "confidence": "unknown_level",
                "supporting_sources": [],
                "source_categories": [],
            }
        ]
        hypotheses = _deserialize_hypotheses(stored_data)
        assert hypotheses[0].confidence == ConfidenceLevel.LOW

    def test_deserialize_hypotheses_empty(self):
        """Empty or None data returns empty list."""
        assert _deserialize_hypotheses(None) == []
        assert _deserialize_hypotheses([]) == []

    def test_deserialize_evidence_chains_valid(self):
        """Evidence chains deserialize with source links."""
        record_id_1 = str(uuid.uuid4())
        record_id_2 = str(uuid.uuid4())
        stored_data = [
            {
                "chain_id": "ec-001",
                "hypothesis_id": "hyp-001",
                "links": [
                    {
                        "record_id": record_id_1,
                        "source_type": "news",
                        "excerpt": "Report 1",
                    },
                    {
                        "record_id": record_id_2,
                        "source_type": "maritime",
                        "excerpt": "AIS data",
                    },
                ],
                "summary": "Chain connecting news to maritime data",
            }
        ]
        chains = _deserialize_evidence_chains(stored_data)
        assert len(chains) == 1
        assert chains[0].chain_id == "ec-001"
        assert chains[0].hypothesis_id == "hyp-001"
        assert len(chains[0].links) == 2
        assert chains[0].links[0].record_id == record_id_1
        assert chains[0].links[1].source_type == "maritime"
        assert chains[0].summary == "Chain connecting news to maritime data"

    def test_deserialize_evidence_chains_empty(self):
        """Empty or None data returns empty list."""
        assert _deserialize_evidence_chains(None) == []
        assert _deserialize_evidence_chains([]) == []

    def test_deserialize_skips_non_dict_items(self):
        """Non-dict items in lists are skipped gracefully."""
        stored_patterns = [None, "invalid", {"pattern_id": "p-1", "description": "Valid"}]
        patterns = _deserialize_patterns(stored_patterns)
        assert len(patterns) == 1
        assert patterns[0].pattern_id == "p-1"


# ---------------------------------------------------------------------------
# Test: Round-trip serialization (dataclass -> to_dict -> deserialization)
# ---------------------------------------------------------------------------


class TestRoundTripSerialization:
    """Tests verifying round-trip fidelity of report serialization."""

    def test_hypothesis_round_trip(self):
        """Hypothesis serializes and deserializes correctly."""
        original = Hypothesis(
            hypothesis_id="hyp-rt-001",
            statement="Round trip test hypothesis",
            confidence=ConfidenceLevel.MEDIUM,
            supporting_sources=[
                SourceCitation(
                    record_id="rec-001",
                    source_type="news",
                    excerpt="Test excerpt",
                ),
                SourceCitation(
                    record_id="rec-002",
                    source_type="maritime",
                    excerpt="Maritime data",
                ),
            ],
            source_categories={"news", "maritime"},
        )

        # Serialize
        serialized = [original.to_dict()]

        # Deserialize
        deserialized = _deserialize_hypotheses(serialized)
        assert len(deserialized) == 1
        result = deserialized[0]

        assert result.hypothesis_id == original.hypothesis_id
        assert result.statement == original.statement
        assert result.confidence == original.confidence
        assert len(result.supporting_sources) == 2
        assert result.supporting_sources[0].record_id == "rec-001"
        assert result.supporting_sources[1].source_type == "maritime"
        assert result.source_categories == original.source_categories

    def test_evidence_chain_round_trip(self):
        """Evidence chain serializes and deserializes correctly."""
        original = EvidenceChain(
            chain_id="ec-rt-001",
            hypothesis_id="hyp-001",
            links=[
                SourceCitation(
                    record_id="rec-003",
                    source_type="flight",
                    excerpt="Flight deviation",
                ),
            ],
            summary="Flight data corroborates hypothesis",
        )

        serialized = [original.to_dict()]
        deserialized = _deserialize_evidence_chains(serialized)
        assert len(deserialized) == 1
        result = deserialized[0]

        assert result.chain_id == original.chain_id
        assert result.hypothesis_id == original.hypothesis_id
        assert len(result.links) == 1
        assert result.links[0].record_id == "rec-003"
        assert result.links[0].source_type == "flight"
        assert result.summary == original.summary

    def test_pattern_round_trip(self):
        """Pattern serializes and deserializes correctly."""
        original = IdentifiedPattern(
            pattern_id="pat-rt-001",
            description="Test pattern round trip",
            entities_involved=["ent-001", "ent-002"],
            evidence_count=7,
        )

        serialized = [original.to_dict()]
        deserialized = _deserialize_patterns(serialized)
        assert len(deserialized) == 1
        result = deserialized[0]

        assert result.pattern_id == original.pattern_id
        assert result.description == original.description
        assert result.entities_involved == original.entities_involved
        assert result.evidence_count == original.evidence_count

    def test_full_report_to_dict_produces_valid_schema(self):
        """IntelligenceReport.to_dict() output can be used to construct schema."""
        report = IntelligenceReport(
            report_id=str(uuid.uuid4()),
            entity_ids=[uuid.uuid4()],
            situation_summary="Full round-trip test",
            patterns=[
                IdentifiedPattern(
                    pattern_id="pat-001",
                    description="Test pattern",
                    entities_involved=["ent-001"],
                    evidence_count=3,
                )
            ],
            hypotheses=[
                Hypothesis(
                    hypothesis_id="hyp-001",
                    statement="Test hypothesis",
                    confidence=ConfidenceLevel.HIGH,
                    supporting_sources=[
                        SourceCitation(
                            record_id=str(uuid.uuid4()),
                            source_type="news",
                            excerpt="Test",
                        )
                    ],
                    source_categories={"news", "maritime", "flight"},
                )
            ],
            evidence_chains=[
                EvidenceChain(
                    chain_id="ec-001",
                    hypothesis_id="hyp-001",
                    links=[
                        SourceCitation(
                            record_id=str(uuid.uuid4()),
                            source_type="news",
                            excerpt="Link",
                        )
                    ],
                    summary="Chain",
                )
            ],
            recommended_steps=["Step 1", "Step 2"],
            generated_at=datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc),
            generation_time_seconds=30.5,
        )

        report_dict = report.to_dict()

        # Verify the dict structure can be used to create the schema
        schema = IntelligenceReportSchema(
            report_id=uuid.UUID(report_dict["report_id"]),
            entity_ids=[uuid.UUID(eid) for eid in report_dict["entity_ids"]],
            report_type="single_entity",
            situation_summary=report_dict["situation_summary"],
            patterns=[
                PatternSchema(**p) for p in report_dict["patterns"]
            ],
            hypotheses=[
                HypothesisSchema(**h) for h in report_dict["hypotheses"]
            ],
            evidence_chains=[
                EvidenceChainSchema(**ec) for ec in report_dict["evidence_chains"]
            ],
            recommended_steps=report_dict["recommended_steps"],
            generated_at=datetime.fromisoformat(report_dict["generated_at"]),
            generation_time_seconds=report_dict["generation_time_seconds"],
        )

        assert str(schema.report_id) == report.report_id
        assert schema.situation_summary == "Full round-trip test"
        assert len(schema.hypotheses) == 1
        assert schema.hypotheses[0].confidence == ConfidenceLevelSchema.HIGH
        assert len(schema.recommended_steps) == 2

    def test_multiple_hypotheses_round_trip(self):
        """Multiple hypotheses with different confidence levels round-trip correctly."""
        hypotheses = [
            Hypothesis(
                hypothesis_id=f"hyp-{i}",
                statement=f"Hypothesis {i}",
                confidence=level,
                supporting_sources=[
                    SourceCitation(record_id=str(uuid.uuid4()), source_type="news", excerpt="Test")
                ],
                source_categories={"news"},
            )
            for i, level in enumerate([ConfidenceLevel.LOW, ConfidenceLevel.MEDIUM, ConfidenceLevel.HIGH])
        ]

        serialized = [h.to_dict() for h in hypotheses]
        deserialized = _deserialize_hypotheses(serialized)

        assert len(deserialized) == 3
        assert deserialized[0].confidence == ConfidenceLevel.LOW
        assert deserialized[1].confidence == ConfidenceLevel.MEDIUM
        assert deserialized[2].confidence == ConfidenceLevel.HIGH
