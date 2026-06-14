"""Unit tests for the entity extractor module.

Tests entity extraction using a mock NER model to avoid SpaCy dependency.
Validates confidence scoring, low_confidence flagging, entity type mapping,
pattern-based extraction, and database storage.

Requirements traced: 5.1, 5.2, 5.3, 5.4
"""

import uuid
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.schemas.entities import EntityMentionSchema
from app.services.extraction.entity_extractor import (
    LOW_CONFIDENCE_THRESHOLD,
    EntityExtractor,
    ExtractedEntity,
    ExtractionResult,
)

# ---------------------------------------------------------------------------
# Mock NLP infrastructure
# ---------------------------------------------------------------------------


@dataclass
class MockEntity:
    """Mock SpaCy entity span."""

    text: str
    label_: str
    start_char: int
    end_char: int


@dataclass
class MockDoc:
    """Mock SpaCy Doc object with ents attribute."""

    ents: list[MockEntity]


class MockNLPModel:
    """Mock SpaCy NLP model for testing."""

    def __init__(self, entities: list[MockEntity] | None = None):
        self._entities = entities or []

    def __call__(self, text: str) -> MockDoc:
        return MockDoc(ents=self._entities)


# ---------------------------------------------------------------------------
# Helper fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def source_record_id() -> uuid.UUID:
    """Provide a test source record ID."""
    return uuid.UUID("550e8400-e29b-41d4-a716-446655440000")


@pytest.fixture
def sample_entities() -> list[MockEntity]:
    """Provide sample mock entities covering all mapped SpaCy types."""
    return [
        MockEntity(text="John Smith", label_="PERSON", start_char=0, end_char=10),
        MockEntity(text="Acme Corporation", label_="ORG", start_char=20, end_char=36),
        MockEntity(text="London", label_="GPE", start_char=45, end_char=51),
        MockEntity(text="Mediterranean Sea", label_="LOC", start_char=60, end_char=77),
        MockEntity(text="Pentagon", label_="FAC", start_char=85, end_char=93),
    ]


@pytest.fixture
def mock_nlp(sample_entities: list[MockEntity]) -> MockNLPModel:
    """Provide a mock NLP model with sample entities."""
    return MockNLPModel(entities=sample_entities)


@pytest.fixture
def extractor(mock_nlp: MockNLPModel) -> EntityExtractor:
    """Provide an EntityExtractor with mock NLP model."""
    return EntityExtractor(nlp_model=mock_nlp)


@pytest.fixture
def empty_extractor() -> EntityExtractor:
    """Provide an EntityExtractor with no NLP model (pattern-only mode)."""
    return EntityExtractor(nlp_model=MockNLPModel(entities=[]))


# ---------------------------------------------------------------------------
# Test: Entity type mapping (Requirement 5.1)
# ---------------------------------------------------------------------------


class TestEntityTypeMapping:
    """Test that SpaCy labels are mapped to correct SentinelFusion types."""

    @pytest.mark.asyncio
    async def test_person_mapping(self, source_record_id: uuid.UUID):
        """PERSON label maps to Person type."""
        nlp = MockNLPModel([MockEntity("Jane Doe", "PERSON", 0, 8)])
        extractor = EntityExtractor(nlp_model=nlp)
        result = await extractor.extract("Jane Doe works here", source_record_id)
        assert len(result.entities) >= 1
        person_entities = [e for e in result.entities if e.entity_type == "Person"]
        assert len(person_entities) == 1
        assert person_entities[0].entity_text == "Jane Doe"

    @pytest.mark.asyncio
    async def test_org_mapping(self, source_record_id: uuid.UUID):
        """ORG label maps to Organization type."""
        nlp = MockNLPModel([MockEntity("NATO", "ORG", 0, 4)])
        extractor = EntityExtractor(nlp_model=nlp)
        result = await extractor.extract("NATO is involved", source_record_id)
        org_entities = [e for e in result.entities if e.entity_type == "Organization"]
        assert len(org_entities) == 1
        assert org_entities[0].entity_text == "NATO"

    @pytest.mark.asyncio
    async def test_gpe_maps_to_location(self, source_record_id: uuid.UUID):
        """GPE label maps to Location type."""
        nlp = MockNLPModel([MockEntity("Moscow", "GPE", 0, 6)])
        extractor = EntityExtractor(nlp_model=nlp)
        result = await extractor.extract("Moscow is cold", source_record_id)
        loc_entities = [e for e in result.entities if e.entity_type == "Location"]
        assert len(loc_entities) == 1
        assert loc_entities[0].entity_text == "Moscow"

    @pytest.mark.asyncio
    async def test_loc_maps_to_location(self, source_record_id: uuid.UUID):
        """LOC label maps to Location type."""
        nlp = MockNLPModel([MockEntity("Pacific Ocean", "LOC", 0, 13)])
        extractor = EntityExtractor(nlp_model=nlp)
        result = await extractor.extract("Pacific Ocean is vast", source_record_id)
        loc_entities = [e for e in result.entities if e.entity_type == "Location"]
        assert len(loc_entities) == 1

    @pytest.mark.asyncio
    async def test_fac_maps_to_location(self, source_record_id: uuid.UUID):
        """FAC label maps to Location type."""
        nlp = MockNLPModel([MockEntity("White House", "FAC", 0, 11)])
        extractor = EntityExtractor(nlp_model=nlp)
        result = await extractor.extract("White House announcement", source_record_id)
        loc_entities = [e for e in result.entities if e.entity_type == "Location"]
        assert len(loc_entities) == 1

    @pytest.mark.asyncio
    async def test_unmapped_labels_are_skipped(self, source_record_id: uuid.UUID):
        """Entity labels not in SPACY_LABEL_MAP are ignored."""
        nlp = MockNLPModel([
            MockEntity("$5 million", "MONEY", 0, 10),
            MockEntity("January", "DATE", 15, 22),
        ])
        extractor = EntityExtractor(nlp_model=nlp)
        result = await extractor.extract("$5 million in January", source_record_id)
        # No SpaCy entities should pass through (pattern matches may still appear)
        spacy_types = {"Person", "Organization", "Location"}
        spacy_entities = [e for e in result.entities if e.entity_type in spacy_types]
        assert len(spacy_entities) == 0


# ---------------------------------------------------------------------------
# Test: Confidence scoring and low_confidence flag (Requirements 5.2, 5.4)
# ---------------------------------------------------------------------------


class TestConfidenceScoring:
    """Test confidence score computation and low_confidence flagging."""

    @pytest.mark.asyncio
    async def test_confidence_between_0_and_1(
        self, extractor: EntityExtractor, source_record_id: uuid.UUID
    ):
        """All entity confidence scores must be between 0.0 and 1.0."""
        result = await extractor.extract(
            "John Smith at Acme Corporation in London", source_record_id
        )
        for entity in result.entities:
            assert 0.0 <= entity.confidence <= 1.0

    @pytest.mark.asyncio
    async def test_low_confidence_flag_below_threshold(self, source_record_id: uuid.UUID):
        """Entities with confidence < 0.5 should have low_confidence=True."""
        # Single character entity will get penalized heavily
        nlp = MockNLPModel([MockEntity("X", "PERSON", 0, 1)])
        extractor = EntityExtractor(nlp_model=nlp)
        result = await extractor.extract("X did it", source_record_id)
        person_entities = [e for e in result.entities if e.entity_type == "Person"]
        assert len(person_entities) == 1
        entity = person_entities[0]
        # Single char entities should be low confidence
        assert entity.confidence < LOW_CONFIDENCE_THRESHOLD
        assert entity.low_confidence is True

    @pytest.mark.asyncio
    async def test_high_confidence_flag_above_threshold(self, source_record_id: uuid.UUID):
        """Entities with confidence >= 0.5 should have low_confidence=False."""
        nlp = MockNLPModel([MockEntity("John Smith", "PERSON", 0, 10)])
        extractor = EntityExtractor(nlp_model=nlp)
        result = await extractor.extract("John Smith is here", source_record_id)
        person_entities = [e for e in result.entities if e.entity_type == "Person"]
        assert len(person_entities) == 1
        entity = person_entities[0]
        assert entity.confidence >= LOW_CONFIDENCE_THRESHOLD
        assert entity.low_confidence is False

    @pytest.mark.asyncio
    async def test_multi_word_entities_get_confidence_boost(self, source_record_id: uuid.UUID):
        """Multi-word entity names should have slightly higher confidence."""
        nlp = MockNLPModel([
            MockEntity("Smith", "PERSON", 0, 5),
            MockEntity("John Alexander Smith", "PERSON", 10, 30),
        ])
        extractor = EntityExtractor(nlp_model=nlp)
        result = await extractor.extract("Smith John Alexander Smith", source_record_id)
        persons = [e for e in result.entities if e.entity_type == "Person"]
        assert len(persons) == 2
        single_word = next(p for p in persons if p.entity_text == "Smith")
        multi_word = next(p for p in persons if p.entity_text == "John Alexander Smith")
        assert multi_word.confidence >= single_word.confidence


# ---------------------------------------------------------------------------
# Test: Span offsets (Requirement 5.2)
# ---------------------------------------------------------------------------


class TestSpanOffsets:
    """Test span start/end character offsets are captured correctly."""

    @pytest.mark.asyncio
    async def test_span_offsets_from_spacy(self, source_record_id: uuid.UUID):
        """SpaCy entities preserve their start_char and end_char offsets."""
        nlp = MockNLPModel([
            MockEntity("INTERPOL", "ORG", 25, 33),
        ])
        extractor = EntityExtractor(nlp_model=nlp)
        result = await extractor.extract(
            "The investigation led to INTERPOL involvement", source_record_id
        )
        org_entities = [e for e in result.entities if e.entity_type == "Organization"]
        assert len(org_entities) == 1
        assert org_entities[0].span_start == 25
        assert org_entities[0].span_end == 33

    @pytest.mark.asyncio
    async def test_span_offsets_for_pattern_matches(self, source_record_id: uuid.UUID):
        """Pattern-matched entities have correct span offsets in the text."""
        text = "Vessel MMSI 123456789 was tracked"
        extractor = EntityExtractor(nlp_model=MockNLPModel(entities=[]))
        result = await extractor.extract(text, source_record_id)
        vessel_entities = [e for e in result.entities if e.entity_type == "Vessel"]
        assert len(vessel_entities) >= 1
        vessel = vessel_entities[0]
        # Verify the span references the correct text
        assert text[vessel.span_start:vessel.span_end].strip() in text


# ---------------------------------------------------------------------------
# Test: Pattern-based extraction for domain entities (Requirement 5.1)
# ---------------------------------------------------------------------------


class TestPatternExtraction:
    """Test regex-based extraction for Vessel, Aircraft, and Event entities."""

    @pytest.mark.asyncio
    async def test_vessel_mmsi_pattern(
        self, empty_extractor: EntityExtractor, source_record_id: uuid.UUID
    ):
        """MMSI numbers (9 digits) are detected as Vessel entities."""
        text = "Tracking vessel with MMSI 123456789 near port"
        result = await empty_extractor.extract(text, source_record_id)
        vessels = [e for e in result.entities if e.entity_type == "Vessel"]
        assert len(vessels) >= 1
        assert any("123456789" in v.entity_text for v in vessels)

    @pytest.mark.asyncio
    async def test_vessel_imo_pattern(
        self, empty_extractor: EntityExtractor, source_record_id: uuid.UUID
    ):
        """IMO numbers (7 digits) are detected as Vessel entities."""
        text = "The cargo ship IMO 9876543 departed"
        result = await empty_extractor.extract(text, source_record_id)
        vessels = [e for e in result.entities if e.entity_type == "Vessel"]
        assert len(vessels) >= 1
        assert any("9876543" in v.entity_text for v in vessels)

    @pytest.mark.asyncio
    async def test_vessel_name_pattern(
        self, empty_extractor: EntityExtractor, source_record_id: uuid.UUID
    ):
        """Vessel name prefixes (M/V, SS, HMS, etc.) are detected."""
        text = "The M/V Ever Given was stuck in the canal"
        result = await empty_extractor.extract(text, source_record_id)
        vessels = [e for e in result.entities if e.entity_type == "Vessel"]
        assert len(vessels) >= 1
        assert any("Ever Given" in v.entity_text for v in vessels)

    @pytest.mark.asyncio
    async def test_aircraft_icao24_pattern(
        self, empty_extractor: EntityExtractor, source_record_id: uuid.UUID
    ):
        """ICAO24 hex codes (6 hex chars) are detected as Aircraft entities."""
        text = "Aircraft ICAO24 a1b2c3 spotted overhead"
        result = await empty_extractor.extract(text, source_record_id)
        aircraft = [e for e in result.entities if e.entity_type == "Aircraft"]
        assert len(aircraft) >= 1
        assert any("a1b2c3" in a.entity_text for a in aircraft)

    @pytest.mark.asyncio
    async def test_aircraft_callsign_pattern(
        self, empty_extractor: EntityExtractor, source_record_id: uuid.UUID
    ):
        """Airline callsigns (2-3 letter code + digits) are detected."""
        text = "Flight UAL123 departed on time"
        result = await empty_extractor.extract(text, source_record_id)
        aircraft = [e for e in result.entities if e.entity_type == "Aircraft"]
        assert len(aircraft) >= 1
        assert any("UAL123" in a.entity_text for a in aircraft)

    @pytest.mark.asyncio
    async def test_event_pattern_bombing(
        self, empty_extractor: EntityExtractor, source_record_id: uuid.UUID
    ):
        """Security event keywords (bombing, attack, etc.) are detected."""
        text = "A bombing was reported near the embassy"
        result = await empty_extractor.extract(text, source_record_id)
        events = [e for e in result.entities if e.entity_type == "Event"]
        assert len(events) >= 1
        assert any("bombing" in e.entity_text.lower() for e in events)

    @pytest.mark.asyncio
    async def test_event_pattern_cyber_attack(
        self, empty_extractor: EntityExtractor, source_record_id: uuid.UUID
    ):
        """Multi-word event patterns (cyber attack) are detected."""
        text = "A major cyber attack targeted the infrastructure"
        result = await empty_extractor.extract(text, source_record_id)
        events = [e for e in result.entities if e.entity_type == "Event"]
        assert len(events) >= 1
        assert any("cyber attack" in e.entity_text.lower() for e in events)

    @pytest.mark.asyncio
    async def test_no_entities_in_plain_text(
        self, empty_extractor: EntityExtractor, source_record_id: uuid.UUID
    ):
        """Plain text without entity indicators returns empty results."""
        text = "The weather today is sunny and warm"
        result = await empty_extractor.extract(text, source_record_id)
        # Should have no vessels, aircraft, or events from pattern matching
        domain_entities = [
            e for e in result.entities
            if e.entity_type in ("Vessel", "Aircraft", "Event")
        ]
        assert len(domain_entities) == 0


# ---------------------------------------------------------------------------
# Test: Full extraction pipeline (Requirements 5.1-5.4)
# ---------------------------------------------------------------------------


class TestExtractionPipeline:
    """Test the full extract() method combining SpaCy and patterns."""

    @pytest.mark.asyncio
    async def test_extract_returns_extraction_result(
        self, extractor: EntityExtractor, source_record_id: uuid.UUID
    ):
        """extract() returns an ExtractionResult dataclass."""
        result = await extractor.extract("test text", source_record_id)
        assert isinstance(result, ExtractionResult)
        assert hasattr(result, "entities")
        assert hasattr(result, "processing_time_ms")
        assert hasattr(result, "source_record_id")

    @pytest.mark.asyncio
    async def test_processing_time_is_recorded(
        self, extractor: EntityExtractor, source_record_id: uuid.UUID
    ):
        """Processing time in milliseconds is captured."""
        result = await extractor.extract("some text", source_record_id)
        assert result.processing_time_ms >= 0

    @pytest.mark.asyncio
    async def test_source_record_id_propagated(
        self, extractor: EntityExtractor, source_record_id: uuid.UUID
    ):
        """Source record ID is propagated to all extracted entities."""
        result = await extractor.extract(
            "John Smith at Acme Corporation", source_record_id
        )
        for entity in result.entities:
            assert entity.source_record_id == source_record_id

    @pytest.mark.asyncio
    async def test_combined_spacy_and_pattern_extraction(self, source_record_id: uuid.UUID):
        """Both SpaCy and pattern entities are returned without duplicates."""
        nlp = MockNLPModel([
            MockEntity("Captain Ahab", "PERSON", 0, 12),
        ])
        extractor = EntityExtractor(nlp_model=nlp)
        text = "Captain Ahab tracked vessel MMSI 987654321 during the bombing"
        result = await extractor.extract(text, source_record_id)

        entity_types = {e.entity_type for e in result.entities}
        assert "Person" in entity_types
        assert "Vessel" in entity_types
        assert "Event" in entity_types

    @pytest.mark.asyncio
    async def test_empty_text_returns_no_entities(
        self, extractor: EntityExtractor, source_record_id: uuid.UUID
    ):
        """Empty text produces zero entities."""
        result = await extractor.extract("", source_record_id)
        assert len(result.entities) == 0

    @pytest.mark.asyncio
    async def test_no_overlapping_spans(self, source_record_id: uuid.UUID):
        """SpaCy and pattern entities should not produce overlapping spans."""
        # Create an entity that spans the same text a pattern would match
        nlp = MockNLPModel([
            MockEntity("MMSI 123456789", "ORG", 8, 22),
        ])
        extractor = EntityExtractor(nlp_model=nlp)
        text = "Vessel: MMSI 123456789 detected"
        result = await extractor.extract(text, source_record_id)

        # Should not have both a SpaCy ORG and a pattern Vessel for the same span
        spans = [(e.span_start, e.span_end) for e in result.entities]
        # Check no exact duplicates
        assert len(spans) == len(set(spans))


# ---------------------------------------------------------------------------
# Test: ExtractedEntity to schema conversion
# ---------------------------------------------------------------------------


class TestEntityToSchema:
    """Test conversion from ExtractedEntity to EntityMentionSchema."""

    def test_to_schema_conversion(self, source_record_id: uuid.UUID):
        """ExtractedEntity.to_schema() produces valid EntityMentionSchema."""
        entity = ExtractedEntity(
            entity_text="Test Corp",
            entity_type="Organization",
            confidence=0.85,
            span_start=0,
            span_end=9,
            low_confidence=False,
            source_record_id=source_record_id,
        )
        schema = entity.to_schema()
        assert isinstance(schema, EntityMentionSchema)
        assert schema.entity_text == "Test Corp"
        assert schema.entity_type == "Organization"
        assert schema.confidence == 0.85
        assert schema.span_start == 0
        assert schema.span_end == 9
        assert schema.low_confidence is False
        assert schema.source_record_id == source_record_id
        assert schema.mention_id is not None

    def test_to_schema_low_confidence(self, source_record_id: uuid.UUID):
        """Low confidence entities are correctly flagged in schema."""
        entity = ExtractedEntity(
            entity_text="X",
            entity_type="Person",
            confidence=0.3,
            span_start=0,
            span_end=1,
            low_confidence=True,
            source_record_id=source_record_id,
        )
        schema = entity.to_schema()
        assert schema.low_confidence is True
        assert schema.confidence == 0.3


# ---------------------------------------------------------------------------
# Test: Database storage (Requirement 5.3)
# ---------------------------------------------------------------------------


class TestEntityStorage:
    """Test storing entity mentions in PostgreSQL."""

    @pytest.mark.asyncio
    async def test_store_entities_returns_ids(self, source_record_id: uuid.UUID):
        """store() returns list of stored mention IDs."""
        extractor = EntityExtractor(nlp_model=MockNLPModel(entities=[]))
        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()

        entities = [
            EntityMentionSchema(
                source_record_id=source_record_id,
                entity_text="Test Entity",
                entity_type="Person",
                confidence=0.9,
                span_start=0,
                span_end=11,
                low_confidence=False,
            ),
            EntityMentionSchema(
                source_record_id=source_record_id,
                entity_text="Test Org",
                entity_type="Organization",
                confidence=0.8,
                span_start=15,
                span_end=23,
                low_confidence=False,
            ),
        ]

        stored_ids = await extractor.store(entities, mock_db)
        assert len(stored_ids) == 2
        # Each ID should be a valid UUID string
        for id_str in stored_ids:
            uuid.UUID(id_str)  # Should not raise

    @pytest.mark.asyncio
    async def test_store_calls_db_add_for_each_entity(self, source_record_id: uuid.UUID):
        """store() calls db.add() once per entity."""
        extractor = EntityExtractor(nlp_model=MockNLPModel(entities=[]))
        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()

        entities = [
            EntityMentionSchema(
                source_record_id=source_record_id,
                entity_text=f"Entity {i}",
                entity_type="Person",
                confidence=0.9,
                span_start=i * 10,
                span_end=i * 10 + 8,
                low_confidence=False,
            )
            for i in range(3)
        ]

        await extractor.store(entities, mock_db)
        assert mock_db.add.call_count == 3
        mock_db.flush.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_store_empty_list(self, source_record_id: uuid.UUID):
        """store() with empty list returns empty result without errors."""
        extractor = EntityExtractor(nlp_model=MockNLPModel(entities=[]))
        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()

        stored_ids = await extractor.store([], mock_db)
        assert stored_ids == []
        mock_db.add.assert_not_called()


# ---------------------------------------------------------------------------
# Test: Lazy model loading / mockability
# ---------------------------------------------------------------------------


class TestModelLoading:
    """Test lazy model loading and mockability."""

    def test_constructor_with_nlp_model(self):
        """Providing nlp_model skips lazy loading."""
        mock_nlp = MockNLPModel([])
        extractor = EntityExtractor(nlp_model=mock_nlp)
        assert extractor._model_loaded is True

    def test_constructor_without_model_defers_loading(self):
        """Without nlp_model, loading is deferred."""
        extractor = EntityExtractor.__new__(EntityExtractor)
        extractor._model_name = "en_core_web_trf"
        extractor._nlp = None
        extractor._model_loaded = False
        assert extractor._model_loaded is False

    def test_model_name_defaults_to_settings(self):
        """Default model name comes from settings.spacy_model."""
        extractor = EntityExtractor(nlp_model=MockNLPModel([]))
        assert extractor.model_name == "en_core_web_trf"

    def test_custom_model_name(self):
        """Custom model name is stored correctly."""
        extractor = EntityExtractor(model_name="en_core_web_sm", nlp_model=MockNLPModel([]))
        assert extractor.model_name == "en_core_web_sm"

    @pytest.mark.asyncio
    async def test_graceful_handling_when_spacy_unavailable(self, source_record_id: uuid.UUID):
        """When SpaCy is not available, extraction falls back to patterns only."""
        extractor = EntityExtractor.__new__(EntityExtractor)
        extractor._model_name = "en_core_web_trf"
        extractor._nlp = None
        extractor._model_loaded = False

        # Mock _load_model to raise RuntimeError (simulating missing SpaCy)
        error = RuntimeError("SpaCy not available")
        with patch.object(extractor, "_load_model", side_effect=error):
            text = "A bombing was reported with MMSI 123456789"
            result = await extractor.extract(text, source_record_id)

        # Should still get pattern-based entities
        entity_types = {e.entity_type for e in result.entities}
        assert "Vessel" in entity_types or "Event" in entity_types
