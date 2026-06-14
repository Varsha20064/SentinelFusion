"""Unit tests for the Knowledge Graph Builder service.

Tests entity node upsert operations, input validation, retry logic with
exponential backoff, durable queue persistence, Cypher query construction,
and relationship edge management (create, reinforce, mark stale).

Requirements traced: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8
"""

import asyncio
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Provide mock modules for dependencies not installed in this environment
if "pydantic_settings" not in sys.modules:
    mock_pydantic_settings = MagicMock()
    mock_pydantic_settings.BaseSettings = object
    mock_pydantic_settings.SettingsConfigDict = lambda **kwargs: {}
    sys.modules["pydantic_settings"] = mock_pydantic_settings

if "neo4j" not in sys.modules:
    mock_neo4j = MagicMock()

    class _MockNeo4jError(Exception):
        pass

    class _MockServiceUnavailable(Exception):
        pass

    mock_neo4j.exceptions = MagicMock()
    mock_neo4j.exceptions.Neo4jError = _MockNeo4jError
    mock_neo4j.exceptions.ServiceUnavailable = _MockServiceUnavailable
    mock_neo4j.exceptions.AuthError = type("AuthError", (Exception,), {})
    mock_neo4j.AsyncDriver = MagicMock
    mock_neo4j.AsyncGraphDatabase = MagicMock()
    mock_neo4j.AsyncSession = MagicMock
    sys.modules["neo4j"] = mock_neo4j
    sys.modules["neo4j.exceptions"] = mock_neo4j.exceptions

if "sqlalchemy" not in sys.modules:
    mock_sqlalchemy = MagicMock()
    mock_sqlalchemy.text = lambda x: x
    sys.modules["sqlalchemy"] = mock_sqlalchemy
    sys.modules["sqlalchemy.ext"] = MagicMock()
    sys.modules["sqlalchemy.ext.asyncio"] = MagicMock()
    sys.modules["sqlalchemy.orm"] = MagicMock()
    sys.modules["sqlalchemy.dialects"] = MagicMock()
    sys.modules["sqlalchemy.dialects.postgresql"] = MagicMock()

if "pgvector" not in sys.modules:
    sys.modules["pgvector"] = MagicMock()
    sys.modules["pgvector.sqlalchemy"] = MagicMock()

if "asyncpg" not in sys.modules:
    sys.modules["asyncpg"] = MagicMock()

# Mock app.core modules that the service imports
if "app" not in sys.modules:
    sys.modules["app"] = MagicMock()
if "app.core" not in sys.modules:
    sys.modules["app.core"] = MagicMock()
if "app.core.config" not in sys.modules:
    mock_config = MagicMock()
    mock_settings = MagicMock()
    mock_settings.neo4j_uri = "bolt://localhost:7687"
    mock_settings.neo4j_database = "neo4j"
    mock_settings.neo4j_username = "neo4j"
    mock_settings.neo4j_password = "neo4j"
    mock_settings.embedding_model = "all-MiniLM-L6-v2"
    mock_settings.entity_resolution_threshold = 0.85
    mock_config.settings = mock_settings
    sys.modules["app.core.config"] = mock_config
if "app.core.neo4j_client" not in sys.modules:
    mock_neo4j_client = MagicMock()
    mock_neo4j_client.execute_write_query = AsyncMock(return_value=[{"entity_id": "test"}])
    sys.modules["app.core.neo4j_client"] = mock_neo4j_client
if "app.core.neo4j_setup" not in sys.modules:
    sys.modules["app.core.neo4j_setup"] = MagicMock()

# Ensure the backend is on the path
sys.path.insert(0, "/projects/sandbox/new-project/backend")

# Now import the module under test
from app.services.graph.knowledge_graph_builder import (
    BASE_BACKOFF_SECONDS,
    DEFAULT_STALENESS_DAYS,
    MAX_RELATIONSHIP_WEIGHT,
    MAX_RETRIES,
    MAX_SOURCE_REFS,
    MAX_STALENESS_DAYS,
    MIN_STALENESS_DAYS,
    SUPPORTED_RELATIONSHIP_TYPES,
    UPSERT_TIMEOUT_SECONDS,
    KnowledgeGraphBuilder,
    Neo4jError,
    ServiceUnavailable,
    _RelationshipContext,
    _safe_entity_repr,
)


# ---------------------------------------------------------------------------
# Mock CanonicalEntity for testing
# ---------------------------------------------------------------------------


@dataclass
class MockCanonicalEntity:
    """Mock CanonicalEntity matching the real model's interface."""

    entity_id: uuid.UUID = field(default_factory=uuid.uuid4)
    entity_type: str = "Person"
    primary_name: str = "John Smith"
    aliases: Optional[list] = field(default_factory=list)
    source_count: int = 3
    scoring_status: str = "pending"
    created_at: datetime = field(
        default_factory=lambda: datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
    )
    updated_at: datetime = field(
        default_factory=lambda: datetime(2024, 6, 20, 14, 0, 0, tzinfo=timezone.utc)
    )
    threat_score: int = 0


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_neo4j_write():
    """Provide a mock Neo4j write function that returns success."""
    write_fn = AsyncMock(return_value=[{"entity_id": "test-id"}])
    return write_fn


@pytest.fixture
def mock_db_session_factory():
    """Provide a mock PostgreSQL session factory for durable queue."""
    mock_session = AsyncMock()
    mock_session.execute = AsyncMock()
    mock_session.commit = AsyncMock()

    # Create an async context manager
    mock_context = AsyncMock()
    mock_context.__aenter__ = AsyncMock(return_value=mock_session)
    mock_context.__aexit__ = AsyncMock(return_value=False)

    factory = MagicMock(return_value=mock_context)
    return factory


@pytest.fixture
def builder(mock_neo4j_write):
    """Provide a KnowledgeGraphBuilder with mocked Neo4j write."""
    return KnowledgeGraphBuilder(neo4j_write_fn=mock_neo4j_write)


@pytest.fixture
def builder_with_db(mock_neo4j_write, mock_db_session_factory):
    """Provide a KnowledgeGraphBuilder with both mocked Neo4j and DB."""
    return KnowledgeGraphBuilder(
        db_session_factory=mock_db_session_factory,
        neo4j_write_fn=mock_neo4j_write,
    )


@pytest.fixture
def sample_entity():
    """Provide a sample canonical entity."""
    return MockCanonicalEntity(
        entity_id=uuid.UUID("12345678-1234-5678-1234-567812345678"),
        entity_type="Person",
        primary_name="John Smith",
        aliases=["J. Smith", "Johnny"],
        source_count=5,
        created_at=datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
        updated_at=datetime(2024, 6, 20, 14, 0, 0, tzinfo=timezone.utc),
    )


# ---------------------------------------------------------------------------
# Test: Input Validation (Requirement 7.8)
# ---------------------------------------------------------------------------


class TestInputValidation:
    """Test entity_id validation logic."""

    def test_valid_uuid_object_passes(self, builder):
        """Valid UUID object passes validation."""
        entity = MockCanonicalEntity(entity_id=uuid.uuid4())
        assert builder._validate_entity_id(entity) is True

    def test_valid_uuid_string_passes(self, builder):
        """Valid UUID string passes validation."""

        class EntityWithStrId:
            entity_id = "12345678-1234-5678-1234-567812345678"

        assert builder._validate_entity_id(EntityWithStrId()) is True

    def test_missing_entity_id_rejected(self, builder):
        """Entity with no entity_id attribute is rejected."""

        class NoIdEntity:
            pass

        assert builder._validate_entity_id(NoIdEntity()) is False

    def test_none_entity_id_rejected(self, builder):
        """Entity with entity_id=None is rejected."""

        class NoneIdEntity:
            entity_id = None

        assert builder._validate_entity_id(NoneIdEntity()) is False

    def test_empty_string_entity_id_rejected(self, builder):
        """Entity with empty string entity_id is rejected."""

        class EmptyIdEntity:
            entity_id = ""

        assert builder._validate_entity_id(EmptyIdEntity()) is False

    def test_invalid_format_entity_id_rejected(self, builder):
        """Entity with non-UUID string entity_id is rejected."""

        class BadIdEntity:
            entity_id = "not-a-valid-uuid"

        assert builder._validate_entity_id(BadIdEntity()) is False

    def test_numeric_entity_id_rejected(self, builder):
        """Entity with numeric entity_id is rejected."""

        class NumericIdEntity:
            entity_id = 12345

        assert builder._validate_entity_id(NumericIdEntity()) is False

    def test_upsert_rejects_invalid_entity_id(self, builder, mock_neo4j_write):
        """upsert_entity_node does not call Neo4j for invalid entity_id."""

        class InvalidEntity:
            entity_id = "invalid"
            entity_type = "Person"
            primary_name = "Test"

        asyncio.run(builder.upsert_entity_node(InvalidEntity()))
        mock_neo4j_write.assert_not_called()

    def test_upsert_rejects_none_entity_id(self, builder, mock_neo4j_write):
        """upsert_entity_node does not call Neo4j when entity_id is None."""

        class NoneEntity:
            entity_id = None
            entity_type = "Person"
            primary_name = "Test"

        asyncio.run(builder.upsert_entity_node(NoneEntity()))
        mock_neo4j_write.assert_not_called()


# ---------------------------------------------------------------------------
# Test: Cypher Query Building
# ---------------------------------------------------------------------------


class TestBuildUpsertCypher:
    """Test _build_upsert_cypher static method."""

    def test_returns_tuple_of_query_and_params(self, sample_entity):
        """Returns a tuple with (query_string, params_dict)."""
        result = KnowledgeGraphBuilder._build_upsert_cypher(sample_entity)
        assert isinstance(result, tuple)
        assert len(result) == 2
        query, params = result
        assert isinstance(query, str)
        assert isinstance(params, dict)

    def test_query_contains_merge(self, sample_entity):
        """The Cypher query uses MERGE for idempotent upsert."""
        query, _ = KnowledgeGraphBuilder._build_upsert_cypher(sample_entity)
        assert "MERGE" in query

    def test_query_contains_on_create_set(self, sample_entity):
        """The Cypher query has ON CREATE SET for initial properties."""
        query, _ = KnowledgeGraphBuilder._build_upsert_cypher(sample_entity)
        assert "ON CREATE SET" in query

    def test_query_contains_on_match_set(self, sample_entity):
        """The Cypher query has ON MATCH SET for update properties."""
        query, _ = KnowledgeGraphBuilder._build_upsert_cypher(sample_entity)
        assert "ON MATCH SET" in query

    def test_query_sets_stale_to_false(self, sample_entity):
        """MERGE sets stale = false (node is fresh on create/update)."""
        query, _ = KnowledgeGraphBuilder._build_upsert_cypher(sample_entity)
        assert "stale = false" in query

    def test_params_contain_entity_id(self, sample_entity):
        """Parameters include the entity_id as a string."""
        _, params = KnowledgeGraphBuilder._build_upsert_cypher(sample_entity)
        assert params["entity_id"] == "12345678-1234-5678-1234-567812345678"

    def test_params_contain_entity_type(self, sample_entity):
        """Parameters include entity_type."""
        _, params = KnowledgeGraphBuilder._build_upsert_cypher(sample_entity)
        assert params["entity_type"] == "Person"

    def test_params_contain_primary_name(self, sample_entity):
        """Parameters include primary_name."""
        _, params = KnowledgeGraphBuilder._build_upsert_cypher(sample_entity)
        assert params["primary_name"] == "John Smith"

    def test_params_contain_aliases(self, sample_entity):
        """Parameters include aliases list."""
        _, params = KnowledgeGraphBuilder._build_upsert_cypher(sample_entity)
        assert params["aliases"] == ["J. Smith", "Johnny"]

    def test_params_contain_source_count(self, sample_entity):
        """Parameters include source_count."""
        _, params = KnowledgeGraphBuilder._build_upsert_cypher(sample_entity)
        assert params["source_count"] == 5

    def test_params_contain_threat_score_default_zero(self, sample_entity):
        """Parameters include threat_score defaulting to 0."""
        _, params = KnowledgeGraphBuilder._build_upsert_cypher(sample_entity)
        assert params["threat_score"] == 0

    def test_params_contain_timestamps(self, sample_entity):
        """Parameters include ISO-formatted timestamps."""
        _, params = KnowledgeGraphBuilder._build_upsert_cypher(sample_entity)
        assert "2024-01-15" in params["created_at"]
        assert "2024-06-20" in params["last_updated"]

    def test_empty_aliases_default(self):
        """Entity with no aliases uses empty list."""
        entity = MockCanonicalEntity(aliases=None)
        _, params = KnowledgeGraphBuilder._build_upsert_cypher(entity)
        assert params["aliases"] == []

    def test_none_source_count_defaults_to_one(self):
        """Entity with source_count=None defaults to 1."""
        entity = MockCanonicalEntity(source_count=None)
        _, params = KnowledgeGraphBuilder._build_upsert_cypher(entity)
        assert params["source_count"] == 1

    def test_entity_with_threat_score(self):
        """Entity with explicit threat_score uses that value."""
        entity = MockCanonicalEntity(threat_score=75)
        _, params = KnowledgeGraphBuilder._build_upsert_cypher(entity)
        assert params["threat_score"] == 75

    def test_entity_with_no_timestamps(self):
        """Entity with None timestamps gets current time defaults."""
        entity = MockCanonicalEntity()
        entity.created_at = None
        entity.updated_at = None
        _, params = KnowledgeGraphBuilder._build_upsert_cypher(entity)
        # Should be ISO format strings containing the current date
        assert "T" in params["created_at"]
        assert "T" in params["last_updated"]


# ---------------------------------------------------------------------------
# Test: Successful Upsert (Requirement 7.1, 7.6)
# ---------------------------------------------------------------------------


class TestSuccessfulUpsert:
    """Test successful entity node upsert operations."""

    def test_upsert_calls_neo4j_write(self, builder, mock_neo4j_write, sample_entity):
        """upsert_entity_node calls the Neo4j write function."""
        asyncio.run(builder.upsert_entity_node(sample_entity))
        mock_neo4j_write.assert_called_once()

    def test_upsert_passes_correct_query(self, builder, mock_neo4j_write, sample_entity):
        """upsert_entity_node passes a MERGE query to Neo4j."""
        asyncio.run(builder.upsert_entity_node(sample_entity))
        call_args = mock_neo4j_write.call_args
        query = call_args[0][0]
        assert "MERGE" in query

    def test_upsert_passes_correct_params(self, builder, mock_neo4j_write, sample_entity):
        """upsert_entity_node passes entity params to Neo4j."""
        asyncio.run(builder.upsert_entity_node(sample_entity))
        call_args = mock_neo4j_write.call_args
        params = call_args[0][1]
        assert params["entity_id"] == "12345678-1234-5678-1234-567812345678"
        assert params["entity_type"] == "Person"
        assert params["primary_name"] == "John Smith"

    def test_upsert_succeeds_on_first_attempt(self, builder, mock_neo4j_write, sample_entity):
        """upsert_entity_node succeeds without retrying on first success."""
        asyncio.run(builder.upsert_entity_node(sample_entity))
        assert mock_neo4j_write.call_count == 1

    def test_upsert_different_entity_types(self, builder, mock_neo4j_write):
        """upsert works for different entity types."""
        for entity_type in ["Person", "Organization", "Location", "Vessel", "Aircraft"]:
            mock_neo4j_write.reset_mock()
            entity = MockCanonicalEntity(entity_type=entity_type)
            asyncio.run(builder.upsert_entity_node(entity))
            call_args = mock_neo4j_write.call_args
            params = call_args[0][1]
            assert params["entity_type"] == entity_type


# ---------------------------------------------------------------------------
# Test: Retry Logic with Exponential Backoff (Requirement 7.7)
# ---------------------------------------------------------------------------


class TestRetryLogic:
    """Test retry logic with exponential backoff."""

    def test_retries_on_neo4j_error(self, sample_entity):
        """Retries on Neo4jError up to MAX_RETRIES times."""
        call_count = 0

        async def failing_write(query, params):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise Neo4jError("Connection failed")
            return [{"entity_id": "test"}]

        builder = KnowledgeGraphBuilder(neo4j_write_fn=failing_write)

        with patch("app.services.graph.knowledge_graph_builder.asyncio.sleep", new_callable=AsyncMock):
            asyncio.run(builder.upsert_entity_node(sample_entity))

        assert call_count == 3  # 2 failures + 1 success

    def test_retries_on_service_unavailable(self, sample_entity):
        """Retries on ServiceUnavailable error."""
        call_count = 0

        async def failing_write(query, params):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ServiceUnavailable("Neo4j down")
            return [{"entity_id": "test"}]

        builder = KnowledgeGraphBuilder(neo4j_write_fn=failing_write)

        with patch("app.services.graph.knowledge_graph_builder.asyncio.sleep", new_callable=AsyncMock):
            asyncio.run(builder.upsert_entity_node(sample_entity))

        assert call_count == 2  # 1 failure + 1 success

    def test_retries_on_os_error(self, sample_entity):
        """Retries on OSError (network issues)."""
        call_count = 0

        async def failing_write(query, params):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise OSError("Connection reset")
            return [{"entity_id": "test"}]

        builder = KnowledgeGraphBuilder(neo4j_write_fn=failing_write)

        with patch("app.services.graph.knowledge_graph_builder.asyncio.sleep", new_callable=AsyncMock):
            asyncio.run(builder.upsert_entity_node(sample_entity))

        assert call_count == 2

    def test_exponential_backoff_delays(self, sample_entity):
        """Backoff delays increase exponentially: 1s, 2s."""
        async def always_fail(query, params):
            raise Neo4jError("Always failing")

        builder = KnowledgeGraphBuilder(neo4j_write_fn=always_fail)
        sleep_calls = []

        async def mock_sleep(duration):
            sleep_calls.append(duration)

        with patch("app.services.graph.knowledge_graph_builder.asyncio.sleep", side_effect=mock_sleep):
            asyncio.run(builder.upsert_entity_node(sample_entity))

        # Should have MAX_RETRIES - 1 sleep calls (no sleep after last attempt)
        assert len(sleep_calls) == MAX_RETRIES - 1
        # Verify exponential backoff: BASE * 2^0, BASE * 2^1
        assert sleep_calls[0] == BASE_BACKOFF_SECONDS * 1  # 1s
        assert sleep_calls[1] == BASE_BACKOFF_SECONDS * 2  # 2s

    def test_max_retries_is_three(self):
        """Default MAX_RETRIES is 3."""
        assert MAX_RETRIES == 3

    def test_all_retries_exhausted_triggers_durable_queue(
        self, mock_db_session_factory, sample_entity
    ):
        """After MAX_RETRIES failures, persists to durable queue."""
        async def always_fail(query, params):
            raise Neo4jError("Permanent failure")

        builder = KnowledgeGraphBuilder(
            neo4j_write_fn=always_fail,
            db_session_factory=mock_db_session_factory,
        )

        with patch("app.services.graph.knowledge_graph_builder.asyncio.sleep", new_callable=AsyncMock):
            asyncio.run(builder.upsert_entity_node(sample_entity))

        # Verify the session factory was called for durable queue persistence
        mock_db_session_factory.assert_called_once()


# ---------------------------------------------------------------------------
# Test: Durable Queue Persistence (Requirement 7.7)
# ---------------------------------------------------------------------------


class TestDurableQueue:
    """Test durable queue persistence on failure."""

    def test_persist_to_durable_queue_called_on_exhaustion(
        self, builder_with_db, mock_neo4j_write, mock_db_session_factory, sample_entity
    ):
        """Durable queue is written to when all retries fail."""
        mock_neo4j_write.side_effect = Neo4jError("Permanent failure")

        with patch("app.services.graph.knowledge_graph_builder.asyncio.sleep", new_callable=AsyncMock):
            asyncio.run(builder_with_db.upsert_entity_node(sample_entity))

        mock_db_session_factory.assert_called_once()

    def test_persist_logs_when_no_db_session_factory(self, sample_entity):
        """When no db_session_factory, logs error but doesn't crash."""
        async def always_fail(query, params):
            raise Neo4jError("Permanent failure")

        builder = KnowledgeGraphBuilder(
            neo4j_write_fn=always_fail,
            db_session_factory=None,
        )

        with patch("app.services.graph.knowledge_graph_builder.asyncio.sleep", new_callable=AsyncMock):
            # Should not raise even without db_session_factory
            asyncio.run(builder.upsert_entity_node(sample_entity))

    def test_persist_handles_db_error_gracefully(self, sample_entity):
        """If durable queue persistence itself fails, logs error gracefully."""
        async def always_fail(query, params):
            raise Neo4jError("Permanent failure")

        # DB session factory that raises on use
        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(side_effect=Exception("DB down"))

        mock_context = AsyncMock()
        mock_context.__aenter__ = AsyncMock(return_value=mock_session)
        mock_context.__aexit__ = AsyncMock(return_value=False)

        failing_factory = MagicMock(return_value=mock_context)

        builder = KnowledgeGraphBuilder(
            neo4j_write_fn=always_fail,
            db_session_factory=failing_factory,
        )

        with patch("app.services.graph.knowledge_graph_builder.asyncio.sleep", new_callable=AsyncMock):
            # Should not raise even when durable queue write fails
            asyncio.run(builder.upsert_entity_node(sample_entity))


# ---------------------------------------------------------------------------
# Test: Timeout (Requirement 7.6)
# ---------------------------------------------------------------------------


class TestTimeout:
    """Test 60-second timeout enforcement."""

    def test_timeout_constant_is_60_seconds(self):
        """UPSERT_TIMEOUT_SECONDS is 60."""
        assert UPSERT_TIMEOUT_SECONDS == 60.0

    def test_timeout_triggers_durable_queue(self, mock_db_session_factory, sample_entity):
        """Timeout causes persistence to durable queue."""

        async def slow_write(query, params):
            await asyncio.sleep(100)  # Way longer than timeout
            return [{"entity_id": "test"}]

        builder = KnowledgeGraphBuilder(
            neo4j_write_fn=slow_write,
            db_session_factory=mock_db_session_factory,
        )

        # Patch the timeout constant to a very small value for testing
        with patch(
            "app.services.graph.knowledge_graph_builder.UPSERT_TIMEOUT_SECONDS", 0.05
        ):
            asyncio.run(builder.upsert_entity_node(sample_entity))

        mock_db_session_factory.assert_called_once()


# ---------------------------------------------------------------------------
# Test: _safe_entity_repr helper
# ---------------------------------------------------------------------------


class TestSafeEntityRepr:
    """Test the _safe_entity_repr helper function."""

    def test_formats_standard_entity(self, sample_entity):
        """Formats a normal entity with entity_id, type, name."""
        result = _safe_entity_repr(sample_entity)
        assert "12345678-1234-5678-1234-567812345678" in result
        assert "Person" in result
        assert "John Smith" in result

    def test_handles_entity_without_attributes(self):
        """Handles entity missing optional attributes gracefully."""

        class MinimalEntity:
            entity_id = None
            entity_type = None
            primary_name = None

        result = _safe_entity_repr(MinimalEntity())
        assert "None" in result

    def test_handles_exception_in_repr(self):
        """Falls back to repr on attribute access error."""

        class BadEntity:
            @property
            def entity_id(self):
                raise AttributeError("broken")

        result = _safe_entity_repr(BadEntity())
        assert isinstance(result, str)
        assert len(result) <= 200


# ---------------------------------------------------------------------------
# Test: Integration scenarios
# ---------------------------------------------------------------------------


class TestIntegrationScenarios:
    """Test complete workflows combining multiple components."""

    def test_upsert_full_entity(self, builder, mock_neo4j_write):
        """Full entity with all fields is upserted correctly."""
        entity = MockCanonicalEntity(
            entity_id=uuid.UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
            entity_type="Organization",
            primary_name="Acme Corporation",
            aliases=["Acme Corp", "ACME", "Acme Inc."],
            source_count=12,
            threat_score=45,
            created_at=datetime(2023, 3, 10, 8, 0, 0, tzinfo=timezone.utc),
            updated_at=datetime(2024, 7, 1, 16, 30, 0, tzinfo=timezone.utc),
        )

        asyncio.run(builder.upsert_entity_node(entity))

        mock_neo4j_write.assert_called_once()
        call_args = mock_neo4j_write.call_args
        params = call_args[0][1]

        assert params["entity_id"] == "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        assert params["entity_type"] == "Organization"
        assert params["primary_name"] == "Acme Corporation"
        assert params["aliases"] == ["Acme Corp", "ACME", "Acme Inc."]
        assert params["source_count"] == 12
        assert params["threat_score"] == 45

    def test_upsert_minimal_entity(self, builder, mock_neo4j_write):
        """Entity with minimal fields (only entity_id) is handled."""
        entity = MockCanonicalEntity(
            primary_name="",
            aliases=None,
            source_count=None,
        )

        asyncio.run(builder.upsert_entity_node(entity))
        mock_neo4j_write.assert_called_once()

    def test_retry_then_succeed(self, sample_entity):
        """Entity is successfully upserted after initial failures."""
        call_count = 0

        async def fail_then_succeed(query, params):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise ServiceUnavailable("Temporarily unavailable")
            return [{"entity_id": params["entity_id"]}]

        builder = KnowledgeGraphBuilder(neo4j_write_fn=fail_then_succeed)

        with patch("app.services.graph.knowledge_graph_builder.asyncio.sleep", new_callable=AsyncMock):
            asyncio.run(builder.upsert_entity_node(sample_entity))

        assert call_count == 3  # 2 failures + 1 success



# ---------------------------------------------------------------------------
# Test: Relationship Edge Management (Requirements 7.2, 7.3, 7.4, 7.5)
# ---------------------------------------------------------------------------

# Helper UUIDs for relationship tests
SOURCE_UUID = "11111111-1111-1111-1111-111111111111"
TARGET_UUID = "22222222-2222-2222-2222-222222222222"


class TestCreateRelationship:
    """Test create_relationship method (Requirements 7.2, 7.4)."""

    def test_creates_relationship_with_valid_inputs(self, builder, mock_neo4j_write):
        """Creates a relationship edge between two entities."""
        asyncio.run(
            builder.create_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="associated_with",
                confidence=0.85,
                source_reference="doc-001",
            )
        )
        mock_neo4j_write.assert_called_once()

    def test_cypher_contains_create(self, builder, mock_neo4j_write):
        """The Cypher query uses CREATE for the relationship."""
        asyncio.run(
            builder.create_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="travels_with",
                confidence=0.9,
                source_reference="doc-002",
            )
        )
        query = mock_neo4j_write.call_args[0][0]
        assert "CREATE" in query

    def test_cypher_uses_uppercase_relationship_type(self, builder, mock_neo4j_write):
        """Relationship type is uppercased in Cypher query."""
        asyncio.run(
            builder.create_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="located_at",
                confidence=0.7,
                source_reference="doc-003",
            )
        )
        query = mock_neo4j_write.call_args[0][0]
        assert "LOCATED_AT" in query

    def test_params_contain_weight_one(self, builder, mock_neo4j_write):
        """Initial weight is set to 1."""
        asyncio.run(
            builder.create_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="owned_by",
                confidence=0.6,
                source_reference="doc-004",
            )
        )
        query = mock_neo4j_write.call_args[0][0]
        assert "weight: 1" in query

    def test_params_contain_confidence(self, builder, mock_neo4j_write):
        """Confidence score is passed as parameter."""
        asyncio.run(
            builder.create_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="employed_by",
                confidence=0.92,
                source_reference="doc-005",
            )
        )
        params = mock_neo4j_write.call_args[0][1]
        assert params["confidence"] == 0.92

    def test_params_contain_source_reference(self, builder, mock_neo4j_write):
        """Source reference is passed as parameter."""
        asyncio.run(
            builder.create_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="communicates_with",
                confidence=0.8,
                source_reference="intel-report-99",
            )
        )
        params = mock_neo4j_write.call_args[0][1]
        assert params["source_reference"] == "intel-report-99"

    def test_params_contain_stale_false(self, builder, mock_neo4j_write):
        """Stale is set to false on new relationship."""
        asyncio.run(
            builder.create_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="related_to",
                confidence=0.5,
                source_reference="doc-006",
            )
        )
        query = mock_neo4j_write.call_args[0][0]
        assert "stale: false" in query

    def test_all_supported_relationship_types(self, builder, mock_neo4j_write):
        """All supported relationship types can be created."""
        for rel_type in SUPPORTED_RELATIONSHIP_TYPES:
            mock_neo4j_write.reset_mock()
            asyncio.run(
                builder.create_relationship(
                    source_entity_id=SOURCE_UUID,
                    target_entity_id=TARGET_UUID,
                    relationship_type=rel_type,
                    confidence=0.75,
                    source_reference=f"doc-{rel_type}",
                )
            )
            mock_neo4j_write.assert_called_once()

    def test_rejects_unsupported_relationship_type(self, builder, mock_neo4j_write):
        """ValueError raised for unsupported relationship types."""
        with pytest.raises(ValueError, match="Unsupported relationship_type"):
            asyncio.run(
                builder.create_relationship(
                    source_entity_id=SOURCE_UUID,
                    target_entity_id=TARGET_UUID,
                    relationship_type="invalid_type",
                    confidence=0.5,
                    source_reference="doc-007",
                )
            )
        mock_neo4j_write.assert_not_called()

    def test_rejects_confidence_below_zero(self, builder, mock_neo4j_write):
        """ValueError raised for confidence < 0."""
        with pytest.raises(ValueError, match="Confidence must be between"):
            asyncio.run(
                builder.create_relationship(
                    source_entity_id=SOURCE_UUID,
                    target_entity_id=TARGET_UUID,
                    relationship_type="associated_with",
                    confidence=-0.1,
                    source_reference="doc-008",
                )
            )
        mock_neo4j_write.assert_not_called()

    def test_rejects_confidence_above_one(self, builder, mock_neo4j_write):
        """ValueError raised for confidence > 1.0."""
        with pytest.raises(ValueError, match="Confidence must be between"):
            asyncio.run(
                builder.create_relationship(
                    source_entity_id=SOURCE_UUID,
                    target_entity_id=TARGET_UUID,
                    relationship_type="associated_with",
                    confidence=1.5,
                    source_reference="doc-009",
                )
            )
        mock_neo4j_write.assert_not_called()

    def test_accepts_confidence_zero(self, builder, mock_neo4j_write):
        """Confidence of exactly 0.0 is valid."""
        asyncio.run(
            builder.create_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="associated_with",
                confidence=0.0,
                source_reference="doc-010",
            )
        )
        mock_neo4j_write.assert_called_once()

    def test_accepts_confidence_one(self, builder, mock_neo4j_write):
        """Confidence of exactly 1.0 is valid."""
        asyncio.run(
            builder.create_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="associated_with",
                confidence=1.0,
                source_reference="doc-011",
            )
        )
        mock_neo4j_write.assert_called_once()

    def test_rejects_invalid_source_entity_id(self, builder, mock_neo4j_write):
        """ValueError raised for invalid source_entity_id."""
        with pytest.raises(ValueError, match="Invalid source_entity_id"):
            asyncio.run(
                builder.create_relationship(
                    source_entity_id="not-a-uuid",
                    target_entity_id=TARGET_UUID,
                    relationship_type="associated_with",
                    confidence=0.5,
                    source_reference="doc-012",
                )
            )
        mock_neo4j_write.assert_not_called()

    def test_rejects_invalid_target_entity_id(self, builder, mock_neo4j_write):
        """ValueError raised for invalid target_entity_id."""
        with pytest.raises(ValueError, match="Invalid target_entity_id"):
            asyncio.run(
                builder.create_relationship(
                    source_entity_id=SOURCE_UUID,
                    target_entity_id="invalid",
                    relationship_type="associated_with",
                    confidence=0.5,
                    source_reference="doc-013",
                )
            )
        mock_neo4j_write.assert_not_called()

    def test_rejects_empty_source_entity_id(self, builder, mock_neo4j_write):
        """ValueError raised for empty source_entity_id."""
        with pytest.raises(ValueError, match="Invalid source_entity_id"):
            asyncio.run(
                builder.create_relationship(
                    source_entity_id="",
                    target_entity_id=TARGET_UUID,
                    relationship_type="associated_with",
                    confidence=0.5,
                    source_reference="doc-014",
                )
            )
        mock_neo4j_write.assert_not_called()


class TestReinforceRelationship:
    """Test reinforce_relationship method (Requirement 7.3)."""

    def test_reinforces_existing_relationship(self, builder, mock_neo4j_write):
        """Successfully reinforces an existing relationship."""
        asyncio.run(
            builder.reinforce_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="associated_with",
                source_reference="new-doc-001",
            )
        )
        mock_neo4j_write.assert_called_once()

    def test_cypher_increments_weight(self, builder, mock_neo4j_write):
        """Cypher query increments weight by 1."""
        asyncio.run(
            builder.reinforce_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="travels_with",
                source_reference="new-doc-002",
            )
        )
        query = mock_neo4j_write.call_args[0][0]
        assert "r.weight + 1" in query

    def test_cypher_caps_weight_at_max(self, builder, mock_neo4j_write):
        """Cypher query caps weight at MAX_RELATIONSHIP_WEIGHT."""
        asyncio.run(
            builder.reinforce_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="located_at",
                source_reference="new-doc-003",
            )
        )
        params = mock_neo4j_write.call_args[0][1]
        assert params["max_weight"] == MAX_RELATIONSHIP_WEIGHT
        assert params["max_weight"] == 10_000

    def test_cypher_appends_source_reference(self, builder, mock_neo4j_write):
        """Cypher query appends source_reference to source_refs."""
        asyncio.run(
            builder.reinforce_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="owned_by",
                source_reference="evidence-abc",
            )
        )
        params = mock_neo4j_write.call_args[0][1]
        assert params["source_reference"] == "evidence-abc"
        query = mock_neo4j_write.call_args[0][0]
        assert "source_refs" in query

    def test_cypher_drops_oldest_when_max_refs_exceeded(self, builder, mock_neo4j_write):
        """Cypher uses tail() to drop oldest source ref when at max."""
        asyncio.run(
            builder.reinforce_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="employed_by",
                source_reference="new-doc-004",
            )
        )
        query = mock_neo4j_write.call_args[0][0]
        assert "tail(r.source_refs)" in query
        params = mock_neo4j_write.call_args[0][1]
        assert params["max_refs"] == MAX_SOURCE_REFS
        assert params["max_refs"] == 500

    def test_cypher_updates_last_updated(self, builder, mock_neo4j_write):
        """Cypher query updates last_updated timestamp."""
        asyncio.run(
            builder.reinforce_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="communicates_with",
                source_reference="new-doc-005",
            )
        )
        query = mock_neo4j_write.call_args[0][0]
        assert "r.last_updated" in query
        params = mock_neo4j_write.call_args[0][1]
        assert "last_updated" in params

    def test_rejects_unsupported_relationship_type(self, builder, mock_neo4j_write):
        """ValueError raised for unsupported types."""
        with pytest.raises(ValueError, match="Unsupported relationship_type"):
            asyncio.run(
                builder.reinforce_relationship(
                    source_entity_id=SOURCE_UUID,
                    target_entity_id=TARGET_UUID,
                    relationship_type="unknown_type",
                    source_reference="new-doc-006",
                )
            )
        mock_neo4j_write.assert_not_called()

    def test_rejects_invalid_source_entity_id(self, builder, mock_neo4j_write):
        """ValueError raised for invalid source_entity_id."""
        with pytest.raises(ValueError, match="Invalid source_entity_id"):
            asyncio.run(
                builder.reinforce_relationship(
                    source_entity_id="bad-id",
                    target_entity_id=TARGET_UUID,
                    relationship_type="associated_with",
                    source_reference="new-doc-007",
                )
            )
        mock_neo4j_write.assert_not_called()

    def test_rejects_invalid_target_entity_id(self, builder, mock_neo4j_write):
        """ValueError raised for invalid target_entity_id."""
        with pytest.raises(ValueError, match="Invalid target_entity_id"):
            asyncio.run(
                builder.reinforce_relationship(
                    source_entity_id=SOURCE_UUID,
                    target_entity_id="bad-id",
                    relationship_type="associated_with",
                    source_reference="new-doc-008",
                )
            )
        mock_neo4j_write.assert_not_called()

    def test_uses_correct_relationship_label(self, builder, mock_neo4j_write):
        """Relationship type is uppercased in Cypher MATCH."""
        asyncio.run(
            builder.reinforce_relationship(
                source_entity_id=SOURCE_UUID,
                target_entity_id=TARGET_UUID,
                relationship_type="related_to",
                source_reference="new-doc-009",
            )
        )
        query = mock_neo4j_write.call_args[0][0]
        assert "RELATED_TO" in query

    def test_retries_on_neo4j_error(self):
        """Reinforcement retries on Neo4j errors."""
        call_count = 0

        async def failing_then_succeed(query, params):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise Neo4jError("Connection lost")
            return [{"weight": 2}]

        builder = KnowledgeGraphBuilder(neo4j_write_fn=failing_then_succeed)

        with patch("app.services.graph.knowledge_graph_builder.asyncio.sleep", new_callable=AsyncMock):
            asyncio.run(
                builder.reinforce_relationship(
                    source_entity_id=SOURCE_UUID,
                    target_entity_id=TARGET_UUID,
                    relationship_type="associated_with",
                    source_reference="retry-doc",
                )
            )

        assert call_count == 2


class TestMarkStale:
    """Test mark_stale method (Requirement 7.5)."""

    def test_returns_total_stale_count(self, builder, mock_neo4j_write):
        """Returns the total count of stale items (nodes + edges)."""
        mock_neo4j_write.side_effect = [
            [{"stale_count": 5}],  # nodes
            [{"stale_count": 3}],  # edges
        ]
        result = asyncio.run(builder.mark_stale())
        assert result == 8

    def test_default_threshold_is_90_days(self, builder, mock_neo4j_write):
        """Default staleness threshold is 90 days."""
        mock_neo4j_write.return_value = [{"stale_count": 0}]
        asyncio.run(builder.mark_stale())
        # First call is for nodes
        params = mock_neo4j_write.call_args_list[0][0][1]
        assert params["threshold_days"] == 90

    def test_custom_threshold_used(self, builder, mock_neo4j_write):
        """Custom staleness threshold is correctly passed."""
        mock_neo4j_write.return_value = [{"stale_count": 0}]
        asyncio.run(builder.mark_stale(staleness_threshold_days=30))
        params = mock_neo4j_write.call_args_list[0][0][1]
        assert params["threshold_days"] == 30

    def test_rejects_threshold_below_minimum(self, builder, mock_neo4j_write):
        """ValueError raised for threshold < 1 day."""
        with pytest.raises(ValueError, match="staleness_threshold_days must be between"):
            asyncio.run(builder.mark_stale(staleness_threshold_days=0))
        mock_neo4j_write.assert_not_called()

    def test_rejects_threshold_above_maximum(self, builder, mock_neo4j_write):
        """ValueError raised for threshold > 365 days."""
        with pytest.raises(ValueError, match="staleness_threshold_days must be between"):
            asyncio.run(builder.mark_stale(staleness_threshold_days=366))
        mock_neo4j_write.assert_not_called()

    def test_accepts_minimum_threshold(self, builder, mock_neo4j_write):
        """Threshold of 1 day is valid."""
        mock_neo4j_write.return_value = [{"stale_count": 0}]
        result = asyncio.run(builder.mark_stale(staleness_threshold_days=1))
        assert result == 0

    def test_accepts_maximum_threshold(self, builder, mock_neo4j_write):
        """Threshold of 365 days is valid."""
        mock_neo4j_write.return_value = [{"stale_count": 0}]
        result = asyncio.run(builder.mark_stale(staleness_threshold_days=365))
        assert result == 0

    def test_marks_both_nodes_and_edges(self, builder, mock_neo4j_write):
        """Calls Neo4j twice: once for nodes, once for edges."""
        mock_neo4j_write.return_value = [{"stale_count": 2}]
        asyncio.run(builder.mark_stale())
        assert mock_neo4j_write.call_count == 2

    def test_node_query_sets_stale_true(self, builder, mock_neo4j_write):
        """Node query sets stale = true."""
        mock_neo4j_write.return_value = [{"stale_count": 0}]
        asyncio.run(builder.mark_stale())
        node_query = mock_neo4j_write.call_args_list[0][0][0]
        assert "e.stale = true" in node_query

    def test_edge_query_sets_stale_true(self, builder, mock_neo4j_write):
        """Edge query sets stale = true."""
        mock_neo4j_write.return_value = [{"stale_count": 0}]
        asyncio.run(builder.mark_stale())
        edge_query = mock_neo4j_write.call_args_list[1][0][0]
        assert "r.stale = true" in edge_query

    def test_records_staleness_timestamp(self, builder, mock_neo4j_write):
        """Both queries set a staleness_marked_at timestamp."""
        mock_neo4j_write.return_value = [{"stale_count": 0}]
        asyncio.run(builder.mark_stale())
        node_query = mock_neo4j_write.call_args_list[0][0][0]
        edge_query = mock_neo4j_write.call_args_list[1][0][0]
        assert "staleness_marked_at" in node_query
        assert "staleness_marked_at" in edge_query

    def test_handles_neo4j_error_gracefully(self, builder, mock_neo4j_write):
        """Returns partial count if Neo4j errors on one query."""
        mock_neo4j_write.side_effect = [
            [{"stale_count": 3}],  # nodes succeed
            Neo4jError("Edge query failed"),  # edges fail
        ]
        result = asyncio.run(builder.mark_stale())
        assert result == 3  # Only nodes counted

    def test_handles_empty_result(self, builder, mock_neo4j_write):
        """Returns 0 when no items are stale."""
        mock_neo4j_write.return_value = [{"stale_count": 0}]
        result = asyncio.run(builder.mark_stale())
        assert result == 0

    def test_handles_none_result(self, builder, mock_neo4j_write):
        """Returns 0 when Neo4j returns None/empty list."""
        mock_neo4j_write.return_value = []
        result = asyncio.run(builder.mark_stale())
        assert result == 0

    def test_only_marks_non_stale_items(self, builder, mock_neo4j_write):
        """Query only matches items where stale = false."""
        mock_neo4j_write.return_value = [{"stale_count": 0}]
        asyncio.run(builder.mark_stale())
        node_query = mock_neo4j_write.call_args_list[0][0][0]
        assert "e.stale = false" in node_query
        edge_query = mock_neo4j_write.call_args_list[1][0][0]
        assert "r.stale = false" in edge_query


class TestSupportedRelationshipTypes:
    """Test the SUPPORTED_RELATIONSHIP_TYPES constant (Requirement 7.4)."""

    def test_contains_all_required_types(self):
        """All seven required relationship types are present."""
        required = {
            "associated_with",
            "travels_with",
            "located_at",
            "owned_by",
            "employed_by",
            "communicates_with",
            "related_to",
        }
        assert required.issubset(SUPPORTED_RELATIONSHIP_TYPES)

    def test_exactly_seven_types(self):
        """Contains exactly 7 relationship types."""
        assert len(SUPPORTED_RELATIONSHIP_TYPES) == 7

    def test_is_frozenset(self):
        """SUPPORTED_RELATIONSHIP_TYPES is an immutable frozenset."""
        assert isinstance(SUPPORTED_RELATIONSHIP_TYPES, frozenset)


class TestRelationshipConstants:
    """Test relationship-related constants."""

    def test_max_weight_is_10000(self):
        """MAX_RELATIONSHIP_WEIGHT is 10,000."""
        assert MAX_RELATIONSHIP_WEIGHT == 10_000

    def test_max_source_refs_is_500(self):
        """MAX_SOURCE_REFS is 500."""
        assert MAX_SOURCE_REFS == 500

    def test_default_staleness_days_is_90(self):
        """DEFAULT_STALENESS_DAYS is 90."""
        assert DEFAULT_STALENESS_DAYS == 90

    def test_min_staleness_days_is_1(self):
        """MIN_STALENESS_DAYS is 1."""
        assert MIN_STALENESS_DAYS == 1

    def test_max_staleness_days_is_365(self):
        """MAX_STALENESS_DAYS is 365."""
        assert MAX_STALENESS_DAYS == 365


class TestRelationshipContext:
    """Test _RelationshipContext helper class."""

    def test_entity_id_is_source_entity_id(self):
        """entity_id property returns source_entity_id."""
        ctx = _RelationshipContext(
            source_entity_id=SOURCE_UUID,
            target_entity_id=TARGET_UUID,
            relationship_type="associated_with",
        )
        assert ctx.entity_id == SOURCE_UUID

    def test_has_entity_type_relationship(self):
        """entity_type is 'Relationship'."""
        ctx = _RelationshipContext(
            source_entity_id=SOURCE_UUID,
            target_entity_id=TARGET_UUID,
            relationship_type="travels_with",
        )
        assert ctx.entity_type == "Relationship"

    def test_primary_name_describes_relationship(self):
        """primary_name includes type and entity IDs."""
        ctx = _RelationshipContext(
            source_entity_id=SOURCE_UUID,
            target_entity_id=TARGET_UUID,
            relationship_type="owned_by",
        )
        assert "owned_by" in ctx.primary_name
        assert SOURCE_UUID in ctx.primary_name
        assert TARGET_UUID in ctx.primary_name
