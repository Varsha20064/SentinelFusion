"""Unit tests for the co-occurrence detector module.

Tests co-occurrence detection within a 5-sentence context window,
duplicate pair elimination, proximity-based sorting, and edge cases.

Requirements traced: 5.5
"""

import uuid
from dataclasses import dataclass
from uuid import UUID

import pytest

from app.services.extraction.cooccurrence_detector import (
    CoOccurrence,
    CoOccurrenceDetector,
    _compute_sentence_boundaries,
    _get_sentence_index_for_position,
    _split_sentences,
)


# ---------------------------------------------------------------------------
# Mock entity for testing
# ---------------------------------------------------------------------------


@dataclass
class MockExtractedEntity:
    """Mock entity with the fields needed by CoOccurrenceDetector."""

    entity_text: str
    entity_type: str
    confidence: float
    span_start: int
    span_end: int
    source_record_id: UUID


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def source_record_id() -> UUID:
    """Provide a test source record ID."""
    return uuid.UUID("550e8400-e29b-41d4-a716-446655440000")


@pytest.fixture
def detector() -> CoOccurrenceDetector:
    """Provide a CoOccurrenceDetector instance."""
    return CoOccurrenceDetector()


# ---------------------------------------------------------------------------
# Test: Sentence splitting
# ---------------------------------------------------------------------------


class TestSentenceSplitting:
    """Test the sentence splitting utility function."""

    def test_split_on_period(self):
        """Splits on period followed by space."""
        text = "First sentence. Second sentence. Third sentence."
        sentences = _split_sentences(text)
        assert len(sentences) == 3
        assert sentences[0] == "First sentence."
        assert sentences[1] == "Second sentence."
        assert sentences[2] == "Third sentence."

    def test_split_on_exclamation(self):
        """Splits on exclamation mark followed by space."""
        text = "Alert! Something happened. Take action!"
        sentences = _split_sentences(text)
        assert len(sentences) == 3

    def test_split_on_question_mark(self):
        """Splits on question mark followed by space."""
        text = "Who did it? Where did it happen? Report pending."
        sentences = _split_sentences(text)
        assert len(sentences) == 3

    def test_empty_text(self):
        """Empty text returns empty list."""
        assert _split_sentences("") == []
        assert _split_sentences("   ") == []

    def test_single_sentence(self):
        """Single sentence without terminal punctuation."""
        text = "Just one sentence here"
        sentences = _split_sentences(text)
        assert len(sentences) == 1
        assert sentences[0] == "Just one sentence here"

    def test_single_sentence_with_period(self):
        """Single sentence ending with period."""
        text = "One sentence."
        sentences = _split_sentences(text)
        assert len(sentences) == 1
        assert sentences[0] == "One sentence."

    def test_multiple_spaces_after_punctuation(self):
        """Handles multiple spaces between sentences."""
        text = "First.  Second.   Third."
        sentences = _split_sentences(text)
        assert len(sentences) == 3


# ---------------------------------------------------------------------------
# Test: Sentence boundary computation
# ---------------------------------------------------------------------------


class TestSentenceBoundaries:
    """Test computing character boundaries for sentences."""

    def test_basic_boundaries(self):
        """Computes correct start/end offsets."""
        text = "Hello world. How are you?"
        sentences = ["Hello world.", "How are you?"]
        boundaries = _compute_sentence_boundaries(text, sentences)
        assert len(boundaries) == 2
        assert boundaries[0] == (0, 12)
        assert boundaries[1] == (13, 25)

    def test_position_lookup(self):
        """Position lookup finds correct sentence index."""
        boundaries = [(0, 12), (13, 25), (26, 40)]
        assert _get_sentence_index_for_position(boundaries, 5) == 0
        assert _get_sentence_index_for_position(boundaries, 15) == 1
        assert _get_sentence_index_for_position(boundaries, 30) == 2

    def test_position_at_boundary_start(self):
        """Position at exact sentence start is included."""
        boundaries = [(0, 12), (13, 25)]
        assert _get_sentence_index_for_position(boundaries, 0) == 0
        assert _get_sentence_index_for_position(boundaries, 13) == 1

    def test_position_outside_boundaries(self):
        """Position outside all sentences returns None."""
        boundaries = [(5, 12), (15, 25)]
        assert _get_sentence_index_for_position(boundaries, 50) is None


# ---------------------------------------------------------------------------
# Test: Co-occurrence detection (Requirement 5.5)
# ---------------------------------------------------------------------------


class TestCoOccurrenceDetection:
    """Test co-occurrence detection within context windows."""

    def test_entities_in_same_sentence(
        self, detector: CoOccurrenceDetector, source_record_id: UUID
    ):
        """Two entities in the same sentence are co-occurring."""
        text = "John Smith met with Jane Doe at the embassy."
        entities = [
            MockExtractedEntity(
                entity_text="John Smith",
                entity_type="Person",
                confidence=0.9,
                span_start=0,
                span_end=10,
                source_record_id=source_record_id,
            ),
            MockExtractedEntity(
                entity_text="Jane Doe",
                entity_type="Person",
                confidence=0.9,
                span_start=20,
                span_end=28,
                source_record_id=source_record_id,
            ),
        ]

        result = detector.detect_cooccurrences(text, entities)
        assert len(result) == 1
        assert isinstance(result[0], CoOccurrence)
        assert result[0].source_record_id == source_record_id

    def test_entities_within_5_sentence_window(
        self, detector: CoOccurrenceDetector, source_record_id: UUID
    ):
        """Entities within 5 sentences of each other are co-occurring."""
        text = (
            "First sentence about John Smith. "
            "Second sentence here. "
            "Third sentence here. "
            "Fourth sentence here. "
            "Fifth about Jane Doe."
        )
        # John Smith is in sentence 0, Jane Doe is in sentence 4
        # Distance = 4 which is < 5, so they co-occur
        john_start = text.index("John Smith")
        jane_start = text.index("Jane Doe")

        entities = [
            MockExtractedEntity(
                entity_text="John Smith",
                entity_type="Person",
                confidence=0.9,
                span_start=john_start,
                span_end=john_start + 10,
                source_record_id=source_record_id,
            ),
            MockExtractedEntity(
                entity_text="Jane Doe",
                entity_type="Person",
                confidence=0.9,
                span_start=jane_start,
                span_end=jane_start + 8,
                source_record_id=source_record_id,
            ),
        ]

        result = detector.detect_cooccurrences(text, entities)
        assert len(result) == 1

    def test_entities_outside_5_sentence_window(
        self, detector: CoOccurrenceDetector, source_record_id: UUID
    ):
        """Entities more than 5 sentences apart are NOT co-occurring."""
        text = (
            "John Smith was seen here. "
            "Second sentence. "
            "Third sentence. "
            "Fourth sentence. "
            "Fifth sentence. "
            "Jane Doe arrived later."
        )
        # John Smith in sentence 0, Jane Doe in sentence 5
        # Distance = 5 which is >= 5, so they do NOT co-occur
        john_start = text.index("John Smith")
        jane_start = text.index("Jane Doe")

        entities = [
            MockExtractedEntity(
                entity_text="John Smith",
                entity_type="Person",
                confidence=0.9,
                span_start=john_start,
                span_end=john_start + 10,
                source_record_id=source_record_id,
            ),
            MockExtractedEntity(
                entity_text="Jane Doe",
                entity_type="Person",
                confidence=0.9,
                span_start=jane_start,
                span_end=jane_start + 8,
                source_record_id=source_record_id,
            ),
        ]

        result = detector.detect_cooccurrences(text, entities)
        assert len(result) == 0

    def test_multiple_entities_produce_multiple_pairs(
        self, detector: CoOccurrenceDetector, source_record_id: UUID
    ):
        """Three entities in same sentence produce 3 co-occurrence pairs."""
        text = "John Smith, Jane Doe, and Acme Corp met today."
        entities = [
            MockExtractedEntity(
                entity_text="John Smith",
                entity_type="Person",
                confidence=0.9,
                span_start=0,
                span_end=10,
                source_record_id=source_record_id,
            ),
            MockExtractedEntity(
                entity_text="Jane Doe",
                entity_type="Person",
                confidence=0.9,
                span_start=12,
                span_end=20,
                source_record_id=source_record_id,
            ),
            MockExtractedEntity(
                entity_text="Acme Corp",
                entity_type="Organization",
                confidence=0.85,
                span_start=26,
                span_end=35,
                source_record_id=source_record_id,
            ),
        ]

        result = detector.detect_cooccurrences(text, entities)
        assert len(result) == 3

    def test_no_duplicate_pairs(
        self, detector: CoOccurrenceDetector, source_record_id: UUID
    ):
        """Duplicate pairs (A,B == B,A) are not generated."""
        text = "John Smith and Jane Doe met. Jane Doe knows John Smith."
        entities = [
            MockExtractedEntity(
                entity_text="John Smith",
                entity_type="Person",
                confidence=0.9,
                span_start=0,
                span_end=10,
                source_record_id=source_record_id,
            ),
            MockExtractedEntity(
                entity_text="Jane Doe",
                entity_type="Person",
                confidence=0.9,
                span_start=15,
                span_end=23,
                source_record_id=source_record_id,
            ),
            MockExtractedEntity(
                entity_text="Jane Doe",
                entity_type="Person",
                confidence=0.9,
                span_start=29,
                span_end=37,
                source_record_id=source_record_id,
            ),
            MockExtractedEntity(
                entity_text="John Smith",
                entity_type="Person",
                confidence=0.9,
                span_start=44,
                span_end=54,
                source_record_id=source_record_id,
            ),
        ]

        result = detector.detect_cooccurrences(text, entities)
        # Only one unique pair: (Jane Doe, John Smith)
        pair_keys = set()
        for cooc in result:
            key = tuple(sorted([cooc.entity_a_id, cooc.entity_b_id]))
            pair_keys.add(key)
        assert len(pair_keys) == 1

    def test_context_window_text_contains_relevant_sentences(
        self, detector: CoOccurrenceDetector, source_record_id: UUID
    ):
        """Context window text spans the sentences containing both entities."""
        text = "John Smith arrived. He met Jane Doe. They discussed plans."
        john_start = text.index("John Smith")
        jane_start = text.index("Jane Doe")

        entities = [
            MockExtractedEntity(
                entity_text="John Smith",
                entity_type="Person",
                confidence=0.9,
                span_start=john_start,
                span_end=john_start + 10,
                source_record_id=source_record_id,
            ),
            MockExtractedEntity(
                entity_text="Jane Doe",
                entity_type="Person",
                confidence=0.9,
                span_start=jane_start,
                span_end=jane_start + 8,
                source_record_id=source_record_id,
            ),
        ]

        result = detector.detect_cooccurrences(text, entities)
        assert len(result) == 1
        # Context should contain both entity names
        assert "John Smith" in result[0].context_window
        assert "Jane Doe" in result[0].context_window

    def test_sorted_by_proximity(
        self, detector: CoOccurrenceDetector, source_record_id: UUID
    ):
        """Results are sorted by closest proximity (shortest context window)."""
        text = (
            "John Smith was here. "
            "Second sentence. "
            "Third sentence about Jane Doe. "
            "Fourth with Acme Corp nearby."
        )
        john_start = text.index("John Smith")
        jane_start = text.index("Jane Doe")
        acme_start = text.index("Acme Corp")

        entities = [
            MockExtractedEntity(
                entity_text="John Smith",
                entity_type="Person",
                confidence=0.9,
                span_start=john_start,
                span_end=john_start + 10,
                source_record_id=source_record_id,
            ),
            MockExtractedEntity(
                entity_text="Jane Doe",
                entity_type="Person",
                confidence=0.9,
                span_start=jane_start,
                span_end=jane_start + 8,
                source_record_id=source_record_id,
            ),
            MockExtractedEntity(
                entity_text="Acme Corp",
                entity_type="Organization",
                confidence=0.85,
                span_start=acme_start,
                span_end=acme_start + 9,
                source_record_id=source_record_id,
            ),
        ]

        result = detector.detect_cooccurrences(text, entities)
        # Jane Doe and Acme Corp are closest (adjacent sentences)
        # Verify sorting: shorter context_window first
        for i in range(len(result) - 1):
            assert len(result[i].context_window) <= len(result[i + 1].context_window)

    def test_source_record_id_preserved(
        self, detector: CoOccurrenceDetector, source_record_id: UUID
    ):
        """Source record ID is correctly preserved in co-occurrence records."""
        text = "Entity A and Entity B are here."
        entities = [
            MockExtractedEntity(
                entity_text="Entity A",
                entity_type="Person",
                confidence=0.9,
                span_start=0,
                span_end=8,
                source_record_id=source_record_id,
            ),
            MockExtractedEntity(
                entity_text="Entity B",
                entity_type="Person",
                confidence=0.9,
                span_start=13,
                span_end=21,
                source_record_id=source_record_id,
            ),
        ]

        result = detector.detect_cooccurrences(text, entities)
        assert len(result) == 1
        assert result[0].source_record_id == source_record_id


# ---------------------------------------------------------------------------
# Test: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Test edge cases for co-occurrence detection."""

    def test_empty_text(self, detector: CoOccurrenceDetector, source_record_id: UUID):
        """Empty text returns no co-occurrences."""
        entities = [
            MockExtractedEntity(
                entity_text="John",
                entity_type="Person",
                confidence=0.9,
                span_start=0,
                span_end=4,
                source_record_id=source_record_id,
            ),
        ]
        result = detector.detect_cooccurrences("", entities)
        assert result == []

    def test_single_entity(self, detector: CoOccurrenceDetector, source_record_id: UUID):
        """Single entity cannot produce co-occurrences."""
        text = "John Smith was here."
        entities = [
            MockExtractedEntity(
                entity_text="John Smith",
                entity_type="Person",
                confidence=0.9,
                span_start=0,
                span_end=10,
                source_record_id=source_record_id,
            ),
        ]
        result = detector.detect_cooccurrences(text, entities)
        assert result == []

    def test_empty_entities_list(self, detector: CoOccurrenceDetector):
        """Empty entity list returns no co-occurrences."""
        result = detector.detect_cooccurrences("Some text here.", [])
        assert result == []

    def test_custom_context_window_size(
        self, detector: CoOccurrenceDetector, source_record_id: UUID
    ):
        """Custom context window size is respected."""
        text = "Sentence one about John. Sentence two. Sentence three about Jane."
        john_start = text.index("John")
        jane_start = text.index("Jane")

        entities = [
            MockExtractedEntity(
                entity_text="John",
                entity_type="Person",
                confidence=0.9,
                span_start=john_start,
                span_end=john_start + 4,
                source_record_id=source_record_id,
            ),
            MockExtractedEntity(
                entity_text="Jane",
                entity_type="Person",
                confidence=0.9,
                span_start=jane_start,
                span_end=jane_start + 4,
                source_record_id=source_record_id,
            ),
        ]

        # With window size 3 (distance 2 < 3), they co-occur
        result_wide = detector.detect_cooccurrences(text, entities, context_window_sentences=3)
        assert len(result_wide) == 1

        # With window size 2 (distance 2 >= 2), they do NOT co-occur
        result_narrow = detector.detect_cooccurrences(
            text, entities, context_window_sentences=2
        )
        assert len(result_narrow) == 0

    def test_text_without_sentence_boundaries(
        self, detector: CoOccurrenceDetector, source_record_id: UUID
    ):
        """Text without punctuation is treated as a single sentence."""
        text = "John Smith and Jane Doe in the same context"
        entities = [
            MockExtractedEntity(
                entity_text="John Smith",
                entity_type="Person",
                confidence=0.9,
                span_start=0,
                span_end=10,
                source_record_id=source_record_id,
            ),
            MockExtractedEntity(
                entity_text="Jane Doe",
                entity_type="Person",
                confidence=0.9,
                span_start=15,
                span_end=23,
                source_record_id=source_record_id,
            ),
        ]

        result = detector.detect_cooccurrences(text, entities)
        # Both in same sentence (distance 0 < 5), so co-occurring
        assert len(result) == 1
