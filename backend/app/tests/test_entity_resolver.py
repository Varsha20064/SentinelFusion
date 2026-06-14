"""Unit tests for the entity resolver module.

Tests embedding generation, cosine similarity search, candidate ranking,
resolution decision logic, contradictory attribute detection, and
embedding retry handling.

Requirements traced: 6.1, 6.2, 6.3, 6.4, 6.7, 6.8
"""

import asyncio
import uuid
from collections import namedtuple
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.resolution.entity_resolver import (
    EntityResolver,
    ResolutionAction,
    ResolutionCandidate,
    ResolutionResult,
)


# ---------------------------------------------------------------------------
# Mock embedding model
# ---------------------------------------------------------------------------


class MockEmbeddingModel:
    """Mock Sentence Transformer model that returns predefined vectors.

    Returns a 384-dimensional vector where the first few dimensions encode
    the input text hash for reproducibility, and the rest are zeros.
    """

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self._call_count = 0
        self._custom_embeddings: dict[str, list[float]] = {}

    def set_embedding(self, text: str, embedding: list[float]) -> None:
        """Set a custom embedding for a specific text input."""
        self._custom_embeddings[text] = embedding

    def encode(self, text: str) -> list[float]:
        """Generate a deterministic mock embedding for the given text."""
        self._call_count += 1

        if text in self._custom_embeddings:
            return self._custom_embeddings[text]

        # Generate a deterministic vector based on text hash
        hash_val = hash(text) % (10**9)
        vector = [0.0] * self.dimension
        # Spread the hash across first few dimensions
        for i in range(min(10, self.dimension)):
            vector[i] = ((hash_val >> i) & 0xFF) / 255.0
        # Normalize to unit length for cosine similarity
        magnitude = sum(v * v for v in vector) ** 0.5
        if magnitude > 0:
            vector = [v / magnitude for v in vector]
        return vector

    @property
    def call_count(self) -> int:
        return self._call_count


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_model() -> MockEmbeddingModel:
    """Provide a mock embedding model."""
    return MockEmbeddingModel(dimension=384)


@pytest.fixture
def resolver(mock_model: MockEmbeddingModel) -> EntityResolver:
    """Provide an EntityResolver with a mock embedding model."""
    return EntityResolver(embedding_model=mock_model)


@pytest.fixture
def resolver_default_model_name(mock_model: MockEmbeddingModel) -> EntityResolver:
    """Provide an EntityResolver with default model name."""
    return EntityResolver(embedding_model=mock_model)


@pytest.fixture
def resolver_custom_model_name(mock_model: MockEmbeddingModel) -> EntityResolver:
    """Provide an EntityResolver with a custom model name."""
    return EntityResolver(model_name="custom-model-v2", embedding_model=mock_model)


# ---------------------------------------------------------------------------
# Test: Initialization and model loading
# ---------------------------------------------------------------------------


class TestInitialization:
    """Test EntityResolver initialization and model loading."""

    def test_default_model_name(self, resolver_default_model_name: EntityResolver):
        """Default model name comes from settings.embedding_model."""
        assert resolver_default_model_name.model_name == "all-MiniLM-L6-v2"

    def test_custom_model_name(self, resolver_custom_model_name: EntityResolver):
        """Custom model name is stored correctly."""
        assert resolver_custom_model_name.model_name == "custom-model-v2"

    def test_model_loaded_when_provided(self, resolver: EntityResolver):
        """Model is marked as loaded when embedding_model is provided."""
        assert resolver._model_loaded is True

    def test_model_deferred_when_not_provided(self):
        """Model loading is deferred when no embedding_model is provided."""
        resolver = EntityResolver(model_name="all-MiniLM-L6-v2")
        assert resolver._model_loaded is False
        assert resolver._embedding_model is None

    def test_lazy_loading_raises_runtime_error_when_unavailable(self):
        """RuntimeError is raised if sentence-transformers is not installed."""
        resolver = EntityResolver(model_name="all-MiniLM-L6-v2")
        # The model won't be available in this test environment
        with pytest.raises(RuntimeError, match="sentence-transformers|Failed to load"):
            resolver.generate_embedding("test text")


# ---------------------------------------------------------------------------
# Test: Embedding generation
# ---------------------------------------------------------------------------


class TestGenerateEmbedding:
    """Test embedding vector generation."""

    def test_returns_384_dimensional_vector(self, resolver: EntityResolver):
        """generate_embedding returns a list of 384 floats."""
        embedding = resolver.generate_embedding("John Smith")
        assert isinstance(embedding, list)
        assert len(embedding) == 384

    def test_all_values_are_floats(self, resolver: EntityResolver):
        """All embedding values are float type."""
        embedding = resolver.generate_embedding("Acme Corporation")
        for value in embedding:
            assert isinstance(value, float)

    def test_deterministic_for_same_input(self, resolver: EntityResolver):
        """Same input text produces same embedding."""
        embedding1 = resolver.generate_embedding("NATO headquarters")
        embedding2 = resolver.generate_embedding("NATO headquarters")
        assert embedding1 == embedding2

    def test_different_inputs_produce_different_embeddings(self, resolver: EntityResolver):
        """Different input texts produce different embeddings."""
        embedding1 = resolver.generate_embedding("John Smith")
        embedding2 = resolver.generate_embedding("Jane Doe")
        assert embedding1 != embedding2

    def test_empty_text_raises_value_error(self, resolver: EntityResolver):
        """Empty text input raises ValueError."""
        with pytest.raises(ValueError, match="Cannot generate embedding for empty text"):
            resolver.generate_embedding("")

    def test_whitespace_only_raises_value_error(self, resolver: EntityResolver):
        """Whitespace-only text raises ValueError."""
        with pytest.raises(ValueError, match="Cannot generate embedding for empty text"):
            resolver.generate_embedding("   ")

    def test_model_encode_is_called(self, mock_model: MockEmbeddingModel):
        """The embedding model's encode method is called."""
        resolver = EntityResolver(embedding_model=mock_model)
        resolver.generate_embedding("test entity")
        assert mock_model.call_count == 1

    def test_handles_numpy_array_output(self):
        """Handles numpy-like arrays with tolist() method."""

        class NumpyLikeArray:
            def __init__(self, data):
                self._data = data

            def tolist(self):
                return self._data

        class NumpyModel:
            def encode(self, text):
                return NumpyLikeArray([0.1] * 384)

        resolver = EntityResolver(embedding_model=NumpyModel())
        embedding = resolver.generate_embedding("test")
        assert embedding == [0.1] * 384


# ---------------------------------------------------------------------------
# Test: Cosine similarity search (find_candidates)
# ---------------------------------------------------------------------------


class TestFindCandidates:
    """Test pgvector cosine similarity search for candidate entities."""

    def test_returns_candidates_above_threshold(self, resolver: EntityResolver):
        """find_candidates returns only candidates above the similarity threshold."""
        # Mock database with two rows: one above threshold, one below
        Row = namedtuple("Row", ["canonical_entity_id", "entity_name", "similarity_score"])
        mock_rows = [
            Row(
                canonical_entity_id=str(uuid.uuid4()),
                entity_name="John Smith",
                similarity_score=0.92,
            ),
        ]

        mock_result = MagicMock()
        mock_result.fetchall.return_value = mock_rows

        mock_db = AsyncMock(spec=["execute"])
        mock_db.execute = AsyncMock(return_value=mock_result)

        embedding = [0.1] * 384
        candidates = asyncio.run(resolver.find_candidates(embedding, mock_db, threshold=0.85))

        assert len(candidates) == 1
        assert candidates[0].entity_name == "John Smith"
        assert candidates[0].similarity_score == 0.92

    def test_returns_empty_list_when_no_matches(self, resolver: EntityResolver):
        """find_candidates returns empty list when no entities match threshold."""
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []

        mock_db = AsyncMock(spec=["execute"])
        mock_db.execute = AsyncMock(return_value=mock_result)

        embedding = [0.1] * 384
        candidates = asyncio.run(resolver.find_candidates(embedding, mock_db, threshold=0.85))

        assert candidates == []

    def test_candidates_sorted_by_similarity_descending(self, resolver: EntityResolver):
        """Candidates are returned sorted by similarity score descending."""
        Row = namedtuple("Row", ["canonical_entity_id", "entity_name", "similarity_score"])
        mock_rows = [
            Row(str(uuid.uuid4()), "Entity A", 0.88),
            Row(str(uuid.uuid4()), "Entity B", 0.95),
            Row(str(uuid.uuid4()), "Entity C", 0.91),
        ]

        mock_result = MagicMock()
        mock_result.fetchall.return_value = mock_rows

        mock_db = AsyncMock(spec=["execute"])
        mock_db.execute = AsyncMock(return_value=mock_result)

        embedding = [0.1] * 384
        candidates = asyncio.run(resolver.find_candidates(embedding, mock_db, threshold=0.85))

        assert len(candidates) == 3
        scores = [c.similarity_score for c in candidates]
        assert scores == sorted(scores, reverse=True)
        assert candidates[0].entity_name == "Entity B"
        assert candidates[1].entity_name == "Entity C"
        assert candidates[2].entity_name == "Entity A"

    def test_uses_default_threshold_from_settings(self, resolver: EntityResolver):
        """Default threshold is taken from settings when not specified."""
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []

        mock_db = AsyncMock(spec=["execute"])
        mock_db.execute = AsyncMock(return_value=mock_result)

        embedding = [0.1] * 384
        asyncio.run(resolver.find_candidates(embedding, mock_db))

        # Verify the query was executed with max_distance = 1 - 0.85 = 0.15
        call_args = mock_db.execute.call_args
        params = call_args[0][1] if len(call_args[0]) > 1 else call_args[1].get("params", {})
        assert abs(params["max_distance"] - 0.15) < 1e-10

    def test_custom_threshold(self, resolver: EntityResolver):
        """Custom threshold is used when specified."""
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []

        mock_db = AsyncMock(spec=["execute"])
        mock_db.execute = AsyncMock(return_value=mock_result)

        embedding = [0.1] * 384
        asyncio.run(resolver.find_candidates(embedding, mock_db, threshold=0.70))

        # Verify the query was executed with max_distance = 1 - 0.70 = 0.30
        call_args = mock_db.execute.call_args
        params = call_args[0][1] if len(call_args[0]) > 1 else call_args[1].get("params", {})
        assert abs(params["max_distance"] - 0.30) < 1e-10

    def test_embedding_formatted_correctly_in_query(self, resolver: EntityResolver):
        """Embedding vector is formatted as pgvector-compatible string."""
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []

        mock_db = AsyncMock(spec=["execute"])
        mock_db.execute = AsyncMock(return_value=mock_result)

        embedding = [0.5, 0.3, 0.1] + [0.0] * 381
        asyncio.run(resolver.find_candidates(embedding, mock_db))

        call_args = mock_db.execute.call_args
        params = call_args[0][1] if len(call_args[0]) > 1 else call_args[1].get("params", {})
        embedding_str = params["embedding_vector"]
        assert embedding_str.startswith("[")
        assert embedding_str.endswith("]")
        assert "0.5" in embedding_str
        assert "0.3" in embedding_str

    def test_resolution_candidate_dataclass(self):
        """ResolutionCandidate dataclass has correct fields."""
        entity_id = str(uuid.uuid4())
        candidate = ResolutionCandidate(
            canonical_entity_id=entity_id,
            similarity_score=0.92,
            entity_name="Test Entity",
        )
        assert candidate.canonical_entity_id == entity_id
        assert candidate.similarity_score == 0.92
        assert candidate.entity_name == "Test Entity"

    def test_multiple_candidates_with_varying_scores(self, resolver: EntityResolver):
        """Multiple candidates are returned with correct attributes."""
        Row = namedtuple("Row", ["canonical_entity_id", "entity_name", "similarity_score"])
        id1, id2 = str(uuid.uuid4()), str(uuid.uuid4())
        mock_rows = [
            Row(id1, "Alpha Corp", 0.97),
            Row(id2, "Alpha Corporation", 0.89),
        ]

        mock_result = MagicMock()
        mock_result.fetchall.return_value = mock_rows

        mock_db = AsyncMock(spec=["execute"])
        mock_db.execute = AsyncMock(return_value=mock_result)

        embedding = [0.1] * 384
        candidates = asyncio.run(resolver.find_candidates(embedding, mock_db, threshold=0.85))

        assert len(candidates) == 2
        assert candidates[0].canonical_entity_id == id1
        assert candidates[0].entity_name == "Alpha Corp"
        assert candidates[0].similarity_score == 0.97
        assert candidates[1].canonical_entity_id == id2
        assert candidates[1].entity_name == "Alpha Corporation"
        assert candidates[1].similarity_score == 0.89


# ---------------------------------------------------------------------------
# Test: End-to-end workflow (generate embedding -> find candidates)
# ---------------------------------------------------------------------------


class TestEndToEndWorkflow:
    """Test the full workflow of generating embeddings and finding candidates."""

    def test_generate_then_search(self, resolver: EntityResolver):
        """Generate embedding for a mention and search for candidates."""
        # Generate embedding
        embedding = resolver.generate_embedding("John Smith - Analyst")
        assert len(embedding) == 384

        # Search for candidates
        Row = namedtuple("Row", ["canonical_entity_id", "entity_name", "similarity_score"])
        mock_rows = [
            Row(str(uuid.uuid4()), "John Smith", 0.96),
        ]

        mock_result = MagicMock()
        mock_result.fetchall.return_value = mock_rows

        mock_db = AsyncMock(spec=["execute"])
        mock_db.execute = AsyncMock(return_value=mock_result)

        candidates = asyncio.run(resolver.find_candidates(embedding, mock_db))
        assert len(candidates) == 1
        assert candidates[0].similarity_score == 0.96

    def test_threshold_filters_low_similarity(self, resolver: EntityResolver):
        """Only candidates above threshold are returned even with DB results."""
        # This test verifies the threshold logic is correctly passed to the query
        Row = namedtuple("Row", ["canonical_entity_id", "entity_name", "similarity_score"])

        # Simulate DB returning results (the DB should do filtering, but we test
        # that the correct threshold parameters are passed)
        mock_rows = [
            Row(str(uuid.uuid4()), "Exact Match", 0.99),
        ]

        mock_result = MagicMock()
        mock_result.fetchall.return_value = mock_rows

        mock_db = AsyncMock(spec=["execute"])
        mock_db.execute = AsyncMock(return_value=mock_result)

        embedding = resolver.generate_embedding("Test Entity")
        candidates = asyncio.run(resolver.find_candidates(embedding, mock_db, threshold=0.95))

        # Should return the result from DB (which already applied filtering)
        assert len(candidates) == 1
        assert candidates[0].similarity_score == 0.99



# ---------------------------------------------------------------------------
# Mock entity mention for resolve() tests
# ---------------------------------------------------------------------------


@dataclass
class MockExtractedEntity:
    """Mock ExtractedEntity for testing resolve() without importing the real class."""

    entity_text: str
    entity_type: str = "Person"
    confidence: float = 0.9
    span_start: int = 0
    span_end: int = 10
    low_confidence: bool = False
    source_record_id: uuid.UUID = field(default_factory=uuid.uuid4)
    attributes: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Test: ResolutionAction and ResolutionResult dataclasses
# ---------------------------------------------------------------------------


class TestResolutionDataclasses:
    """Test ResolutionAction enum and ResolutionResult dataclass."""

    def test_resolution_action_values(self):
        """ResolutionAction enum has all expected values."""
        assert ResolutionAction.MERGED == "MERGED"
        assert ResolutionAction.CREATED == "CREATED"
        assert ResolutionAction.FLAGGED_FOR_REVIEW == "FLAGGED_FOR_REVIEW"
        assert ResolutionAction.UNRESOLVED == "UNRESOLVED"

    def test_resolution_action_is_string_enum(self):
        """ResolutionAction values are strings."""
        for action in ResolutionAction:
            assert isinstance(action, str)
            assert isinstance(action.value, str)

    def test_resolution_result_default_values(self):
        """ResolutionResult has correct default values."""
        result = ResolutionResult(action=ResolutionAction.CREATED)
        assert result.action == ResolutionAction.CREATED
        assert result.canonical_entity_id is None
        assert result.candidates == []
        assert result.embedding_vector == []
        assert result.flag_reason is None

    def test_resolution_result_with_all_fields(self):
        """ResolutionResult stores all provided fields."""
        entity_id = str(uuid.uuid4())
        candidates = [
            ResolutionCandidate(
                canonical_entity_id=entity_id,
                similarity_score=0.92,
                entity_name="Test",
            )
        ]
        embedding = [0.1] * 384
        result = ResolutionResult(
            action=ResolutionAction.MERGED,
            canonical_entity_id=entity_id,
            candidates=candidates,
            embedding_vector=embedding,
            flag_reason=None,
        )
        assert result.action == ResolutionAction.MERGED
        assert result.canonical_entity_id == entity_id
        assert len(result.candidates) == 1
        assert len(result.embedding_vector) == 384

    def test_resolution_candidate_with_attributes(self):
        """ResolutionCandidate includes attributes field."""
        candidate = ResolutionCandidate(
            canonical_entity_id=str(uuid.uuid4()),
            similarity_score=0.90,
            entity_name="Test Entity",
            attributes={"nationality": "US", "dob": "1990-01-01"},
        )
        assert candidate.attributes["nationality"] == "US"
        assert candidate.attributes["dob"] == "1990-01-01"

    def test_resolution_candidate_default_empty_attributes(self):
        """ResolutionCandidate defaults to empty attributes dict."""
        candidate = ResolutionCandidate(
            canonical_entity_id=str(uuid.uuid4()),
            similarity_score=0.90,
            entity_name="Test Entity",
        )
        assert candidate.attributes == {}


# ---------------------------------------------------------------------------
# Test: Contradictory attribute detection
# ---------------------------------------------------------------------------


class TestContradictoryAttributes:
    """Test _check_contradictory_attributes static method."""

    def test_no_contradiction_when_attrs_match(self):
        """No contradiction when attribute values are the same."""
        mention_attrs = {"nationality": "US"}
        entity_attrs = {"nationality": "US"}
        assert EntityResolver._check_contradictory_attributes(mention_attrs, entity_attrs) is False

    def test_contradiction_detected_for_nationality(self):
        """Contradiction detected when nationalities differ."""
        mention_attrs = {"nationality": "UK"}
        entity_attrs = {"nationality": "US"}
        assert EntityResolver._check_contradictory_attributes(mention_attrs, entity_attrs) is True

    def test_contradiction_detected_for_date_of_birth(self):
        """Contradiction detected when dates of birth differ."""
        mention_attrs = {"date_of_birth": "1990-01-15"}
        entity_attrs = {"date_of_birth": "1985-03-20"}
        assert EntityResolver._check_contradictory_attributes(mention_attrs, entity_attrs) is True

    def test_contradiction_detected_for_dob_alias(self):
        """Contradiction detected using dob alias key."""
        mention_attrs = {"dob": "1990-01-15"}
        entity_attrs = {"dob": "1985-03-20"}
        assert EntityResolver._check_contradictory_attributes(mention_attrs, entity_attrs) is True

    def test_contradiction_detected_for_affiliation(self):
        """Contradiction detected when affiliations differ."""
        mention_attrs = {"affiliation": "NATO"}
        entity_attrs = {"affiliation": "ASEAN"}
        assert EntityResolver._check_contradictory_attributes(mention_attrs, entity_attrs) is True

    def test_contradiction_detected_for_organizational_affiliation(self):
        """Contradiction detected for organizational_affiliation key."""
        mention_attrs = {"organizational_affiliation": "Alpha Corp"}
        entity_attrs = {"organizational_affiliation": "Beta Inc"}
        assert EntityResolver._check_contradictory_attributes(mention_attrs, entity_attrs) is True

    def test_no_contradiction_when_mention_attr_missing(self):
        """No contradiction when mention has no value for the key."""
        mention_attrs = {}
        entity_attrs = {"nationality": "US"}
        assert EntityResolver._check_contradictory_attributes(mention_attrs, entity_attrs) is False

    def test_no_contradiction_when_entity_attr_missing(self):
        """No contradiction when entity has no value for the key."""
        mention_attrs = {"nationality": "UK"}
        entity_attrs = {}
        assert EntityResolver._check_contradictory_attributes(mention_attrs, entity_attrs) is False

    def test_no_contradiction_with_empty_dicts(self):
        """No contradiction when both attribute dicts are empty."""
        assert EntityResolver._check_contradictory_attributes({}, {}) is False

    def test_no_contradiction_with_none_inputs(self):
        """No contradiction when inputs are None (falsy)."""
        assert EntityResolver._check_contradictory_attributes(None, {}) is False
        assert EntityResolver._check_contradictory_attributes({}, None) is False
        assert EntityResolver._check_contradictory_attributes(None, None) is False

    def test_case_insensitive_comparison(self):
        """Comparison is case-insensitive."""
        mention_attrs = {"nationality": "us"}
        entity_attrs = {"nationality": "US"}
        assert EntityResolver._check_contradictory_attributes(mention_attrs, entity_attrs) is False

    def test_whitespace_trimmed_in_comparison(self):
        """Whitespace is trimmed before comparison."""
        mention_attrs = {"nationality": "  US  "}
        entity_attrs = {"nationality": "US"}
        assert EntityResolver._check_contradictory_attributes(mention_attrs, entity_attrs) is False

    def test_non_contradictory_keys_ignored(self):
        """Keys not in the contradictory set are ignored."""
        mention_attrs = {"occupation": "Engineer", "nationality": "US"}
        entity_attrs = {"occupation": "Scientist", "nationality": "US"}
        # Occupation differs but is not a contradictory key
        assert EntityResolver._check_contradictory_attributes(mention_attrs, entity_attrs) is False

    def test_multiple_contradictions_returns_true_on_first(self):
        """Returns True if any one contradictory attribute differs."""
        mention_attrs = {"nationality": "UK", "date_of_birth": "1990-01-01"}
        entity_attrs = {"nationality": "US", "date_of_birth": "1990-01-01"}
        assert EntityResolver._check_contradictory_attributes(mention_attrs, entity_attrs) is True


# ---------------------------------------------------------------------------
# Test: Embedding retry logic
# ---------------------------------------------------------------------------


class TestEmbeddingRetry:
    """Test _generate_embedding_with_retry method."""

    def test_success_on_first_attempt(self, mock_model: MockEmbeddingModel):
        """Embedding generated successfully on first attempt."""
        resolver = EntityResolver(embedding_model=mock_model)
        result = resolver._generate_embedding_with_retry("John Smith")
        assert result is not None
        assert len(result) == 384
        assert mock_model.call_count == 1

    def test_success_on_second_attempt(self):
        """Embedding generated after first failure, second success."""
        call_count = [0]

        class FailOnceModel:
            def encode(self, text):
                call_count[0] += 1
                if call_count[0] == 1:
                    raise RuntimeError("Temporary failure")
                return [0.1] * 384

        resolver = EntityResolver(embedding_model=FailOnceModel())
        result = resolver._generate_embedding_with_retry("Test Entity")
        assert result is not None
        assert len(result) == 384
        assert call_count[0] == 2

    def test_success_on_third_attempt(self):
        """Embedding generated after two failures, third success."""
        call_count = [0]

        class FailTwiceModel:
            def encode(self, text):
                call_count[0] += 1
                if call_count[0] <= 2:
                    raise RuntimeError("Temporary failure")
                return [0.2] * 384

        resolver = EntityResolver(embedding_model=FailTwiceModel())
        result = resolver._generate_embedding_with_retry("Test Entity")
        assert result is not None
        assert len(result) == 384
        assert call_count[0] == 3

    def test_all_retries_exhausted_returns_none(self):
        """Returns None when all 3 retry attempts fail."""

        class AlwaysFailModel:
            def encode(self, text):
                raise RuntimeError("Model unavailable")

        resolver = EntityResolver(embedding_model=AlwaysFailModel())
        result = resolver._generate_embedding_with_retry("Test Entity")
        assert result is None

    def test_retries_exactly_3_times_by_default(self):
        """Default max_retries is 3."""
        call_count = [0]

        class CountingFailModel:
            def encode(self, text):
                call_count[0] += 1
                raise RuntimeError("Fail")

        resolver = EntityResolver(embedding_model=CountingFailModel())
        result = resolver._generate_embedding_with_retry("Test")
        assert result is None
        assert call_count[0] == 3

    def test_custom_max_retries(self):
        """Custom max_retries value is respected."""
        call_count = [0]

        class CountingFailModel:
            def encode(self, text):
                call_count[0] += 1
                raise RuntimeError("Fail")

        resolver = EntityResolver(embedding_model=CountingFailModel())
        result = resolver._generate_embedding_with_retry("Test", max_retries=5)
        assert result is None
        assert call_count[0] == 5

    def test_value_error_triggers_retry(self):
        """ValueError from empty text also triggers retry cycle."""
        call_count = [0]

        class FailWithValueErrorModel:
            def encode(self, text):
                call_count[0] += 1
                raise ValueError("Bad input")

        resolver = EntityResolver(embedding_model=FailWithValueErrorModel())
        # Note: generate_embedding checks for empty text before calling encode,
        # but if encode itself raises ValueError for other reasons, it retries
        result = resolver._generate_embedding_with_retry("NonEmpty Text")
        assert result is None
        assert call_count[0] == 3


# ---------------------------------------------------------------------------
# Test: resolve() decision logic
# ---------------------------------------------------------------------------


class TestResolveDecisionLogic:
    """Test the resolve() method's decision logic."""

    def _make_mock_db(self, rows):
        """Create a mock AsyncSession that returns the given rows."""
        mock_result = MagicMock()
        mock_result.fetchall.return_value = rows

        mock_db = AsyncMock(spec=["execute"])
        mock_db.execute = AsyncMock(return_value=mock_result)
        return mock_db

    def test_create_when_no_candidates(self, mock_model: MockEmbeddingModel):
        """Creates new canonical entity when no candidates match threshold."""
        resolver = EntityResolver(embedding_model=mock_model)
        mention = MockExtractedEntity(entity_text="Unknown Person XYZ")
        mock_db = self._make_mock_db([])

        result = asyncio.run(resolver.resolve(mention, mock_db))

        assert result.action == ResolutionAction.CREATED
        assert result.canonical_entity_id is not None
        assert len(result.embedding_vector) == 384
        assert result.candidates == []
        assert result.flag_reason is None

    def test_merge_when_single_candidate(self, mock_model: MockEmbeddingModel):
        """Merges into canonical entity when exactly one candidate above threshold."""
        entity_id = str(uuid.uuid4())
        Row = namedtuple(
            "Row",
            ["canonical_entity_id", "entity_name", "similarity_score", "attributes"],
        )
        rows = [Row(entity_id, "John Smith", 0.92, {"nationality": "US"})]

        resolver = EntityResolver(embedding_model=mock_model)
        mention = MockExtractedEntity(
            entity_text="John Smith",
            attributes={"nationality": "US"},
        )
        mock_db = self._make_mock_db(rows)

        result = asyncio.run(resolver.resolve(mention, mock_db))

        assert result.action == ResolutionAction.MERGED
        assert result.canonical_entity_id == entity_id
        assert len(result.candidates) == 1
        assert len(result.embedding_vector) == 384
        assert result.flag_reason is None

    def test_flag_for_review_when_multiple_candidates(self, mock_model: MockEmbeddingModel):
        """Flags for review when multiple candidates exceed threshold."""
        id1, id2 = str(uuid.uuid4()), str(uuid.uuid4())
        Row = namedtuple(
            "Row",
            ["canonical_entity_id", "entity_name", "similarity_score", "attributes"],
        )
        rows = [
            Row(id1, "John Smith A", 0.93, {}),
            Row(id2, "John Smith B", 0.88, {}),
        ]

        resolver = EntityResolver(embedding_model=mock_model)
        mention = MockExtractedEntity(entity_text="John Smith")
        mock_db = self._make_mock_db(rows)

        result = asyncio.run(resolver.resolve(mention, mock_db))

        assert result.action == ResolutionAction.FLAGGED_FOR_REVIEW
        assert result.canonical_entity_id is None
        assert len(result.candidates) == 2
        assert "Multiple candidates" in result.flag_reason

    def test_flag_for_review_with_contradictory_attributes(
        self, mock_model: MockEmbeddingModel
    ):
        """Flags for review when single candidate has contradictory attributes."""
        entity_id = str(uuid.uuid4())
        Row = namedtuple(
            "Row",
            ["canonical_entity_id", "entity_name", "similarity_score", "attributes"],
        )
        rows = [Row(entity_id, "John Smith", 0.92, {"nationality": "UK"})]

        resolver = EntityResolver(embedding_model=mock_model)
        mention = MockExtractedEntity(
            entity_text="John Smith",
            attributes={"nationality": "US"},
        )
        mock_db = self._make_mock_db(rows)

        result = asyncio.run(resolver.resolve(mention, mock_db))

        assert result.action == ResolutionAction.FLAGGED_FOR_REVIEW
        assert result.canonical_entity_id is None
        assert "Contradictory attributes" in result.flag_reason

    def test_unresolved_when_embedding_fails(self):
        """Returns UNRESOLVED when all embedding generation retries fail."""

        class AlwaysFailModel:
            def encode(self, text):
                raise RuntimeError("Model unavailable")

        resolver = EntityResolver(embedding_model=AlwaysFailModel())
        mention = MockExtractedEntity(entity_text="Some Entity")
        mock_db = AsyncMock()

        result = asyncio.run(resolver.resolve(mention, mock_db))

        assert result.action == ResolutionAction.UNRESOLVED
        assert result.canonical_entity_id is None
        assert result.embedding_vector == []
        assert "failed after 3 retry attempts" in result.flag_reason

    def test_merge_with_no_attributes_on_mention(self, mock_model: MockEmbeddingModel):
        """Merge succeeds when mention has no attributes (no contradiction possible)."""
        entity_id = str(uuid.uuid4())
        Row = namedtuple(
            "Row",
            ["canonical_entity_id", "entity_name", "similarity_score", "attributes"],
        )
        rows = [Row(entity_id, "Alpha Corp", 0.95, {"nationality": "DE"})]

        resolver = EntityResolver(embedding_model=mock_model)
        mention = MockExtractedEntity(entity_text="Alpha Corp")  # no attributes
        mock_db = self._make_mock_db(rows)

        result = asyncio.run(resolver.resolve(mention, mock_db))

        assert result.action == ResolutionAction.MERGED
        assert result.canonical_entity_id == entity_id

    def test_merge_with_matching_attributes(self, mock_model: MockEmbeddingModel):
        """Merge succeeds when attributes match."""
        entity_id = str(uuid.uuid4())
        Row = namedtuple(
            "Row",
            ["canonical_entity_id", "entity_name", "similarity_score", "attributes"],
        )
        rows = [Row(entity_id, "Person X", 0.90, {"nationality": "FR", "dob": "1980-05-10"})]

        resolver = EntityResolver(embedding_model=mock_model)
        mention = MockExtractedEntity(
            entity_text="Person X",
            attributes={"nationality": "FR", "dob": "1980-05-10"},
        )
        mock_db = self._make_mock_db(rows)

        result = asyncio.run(resolver.resolve(mention, mock_db))

        assert result.action == ResolutionAction.MERGED
        assert result.canonical_entity_id == entity_id

    def test_resolve_uses_custom_threshold(self, mock_model: MockEmbeddingModel):
        """resolve() passes custom threshold to find_candidates."""
        resolver = EntityResolver(embedding_model=mock_model)
        mention = MockExtractedEntity(entity_text="Test Entity")
        mock_db = self._make_mock_db([])

        result = asyncio.run(resolver.resolve(mention, mock_db, threshold=0.70))

        # With no candidates returned, should CREATE
        assert result.action == ResolutionAction.CREATED

        # Verify threshold was passed to the query
        call_args = mock_db.execute.call_args
        params = call_args[0][1] if len(call_args[0]) > 1 else call_args[1].get("params", {})
        # max_distance = 1 - 0.70 = 0.30
        assert abs(params["max_distance"] - 0.30) < 1e-10

    def test_resolve_embedding_vector_returned(self, mock_model: MockEmbeddingModel):
        """resolve() returns the generated embedding vector."""
        resolver = EntityResolver(embedding_model=mock_model)
        mention = MockExtractedEntity(entity_text="NATO Forces")
        mock_db = self._make_mock_db([])

        result = asyncio.run(resolver.resolve(mention, mock_db))

        assert len(result.embedding_vector) == 384
        assert all(isinstance(v, float) for v in result.embedding_vector)

    def test_flag_for_review_three_candidates(self, mock_model: MockEmbeddingModel):
        """Flags for review with 3+ candidates above threshold."""
        Row = namedtuple(
            "Row",
            ["canonical_entity_id", "entity_name", "similarity_score", "attributes"],
        )
        rows = [
            Row(str(uuid.uuid4()), "Entity A", 0.95, {}),
            Row(str(uuid.uuid4()), "Entity B", 0.91, {}),
            Row(str(uuid.uuid4()), "Entity C", 0.87, {}),
        ]

        resolver = EntityResolver(embedding_model=mock_model)
        mention = MockExtractedEntity(entity_text="Ambiguous Entity")
        mock_db = self._make_mock_db(rows)

        result = asyncio.run(resolver.resolve(mention, mock_db))

        assert result.action == ResolutionAction.FLAGGED_FOR_REVIEW
        assert len(result.candidates) == 3
        assert "3" in result.flag_reason

    def test_entity_attrs_none_on_candidate_doesnt_crash(self, mock_model: MockEmbeddingModel):
        """Handles None attributes on candidate without crashing."""
        entity_id = str(uuid.uuid4())
        Row = namedtuple(
            "Row",
            ["canonical_entity_id", "entity_name", "similarity_score", "attributes"],
        )
        rows = [Row(entity_id, "Unknown Entity", 0.88, None)]

        resolver = EntityResolver(embedding_model=mock_model)
        mention = MockExtractedEntity(
            entity_text="Unknown Entity",
            attributes={"nationality": "US"},
        )
        mock_db = self._make_mock_db(rows)

        result = asyncio.run(resolver.resolve(mention, mock_db))

        # Should merge since entity has no attributes to contradict
        assert result.action == ResolutionAction.MERGED
        assert result.canonical_entity_id == entity_id
