"""Unit tests for the Knowledge Graph Celery worker.

Tests the graph worker tasks:
- update_knowledge_graph_task: Upserts entity nodes and processes relationships
- replay_pending_operations_task: Replays failed operations from durable queue
- mark_stale_task: Marks stale nodes and edges

Requirements traced: 7.6, 7.7
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timezone
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest


# ---------------------------------------------------------------------------
# Module-level mocking for unavailable dependencies
# ---------------------------------------------------------------------------


def _create_mock_module(name: str) -> ModuleType:
    """Create a mock module and register it in sys.modules."""
    mod = ModuleType(name)
    sys.modules[name] = mod
    return mod


# Mock celery and its submodules
if "celery" not in sys.modules:
    _celery_mod = _create_mock_module("celery")

    class _MockCeleryApp:
        def __init__(self, *args, **kwargs):
            self.main = args[0] if args else "test"
            self.conf = MagicMock()
            self.conf.update = MagicMock()
            self.conf.task_routes = {}

        def task(self, *args, **kwargs):
            def decorator(func):
                return func
            return decorator

    _celery_mod.Celery = _MockCeleryApp  # type: ignore[attr-defined]
    _celery_mod.Task = type("Task", (), {})  # type: ignore[attr-defined]
    _celery_exc = _create_mock_module("celery.exceptions")
    _celery_exc.SoftTimeLimitExceeded = type(  # type: ignore[attr-defined]
        "SoftTimeLimitExceeded", (Exception,), {}
    )

# Mock pydantic_settings
if "pydantic_settings" not in sys.modules:
    mock_pydantic_settings = MagicMock()
    mock_pydantic_settings.BaseSettings = object
    mock_pydantic_settings.SettingsConfigDict = lambda **kwargs: {}
    sys.modules["pydantic_settings"] = mock_pydantic_settings

# Mock neo4j
if "neo4j" not in sys.modules:
    mock_neo4j = MagicMock()

    class _MockNeo4jError(Exception):
        pass

    class _MockServiceUnavailable(Exception):
        pass

    mock_neo4j.exceptions = MagicMock()
    mock_neo4j.exceptions.Neo4jError = _MockNeo4jError
    mock_neo4j.exceptions.ServiceUnavailable = _MockServiceUnavailable
    mock_neo4j.AsyncDriver = MagicMock
    mock_neo4j.AsyncGraphDatabase = MagicMock()
    mock_neo4j.AsyncSession = MagicMock
    sys.modules["neo4j"] = mock_neo4j
    sys.modules["neo4j.exceptions"] = mock_neo4j.exceptions

# Mock sqlalchemy
if "sqlalchemy" not in sys.modules:
    mock_sqlalchemy = MagicMock()
    mock_sqlalchemy.text = lambda x: x
    mock_sqlalchemy.select = MagicMock(return_value=MagicMock())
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

# Mock app.core modules
if "app" not in sys.modules:
    sys.modules["app"] = MagicMock()
if "app.core" not in sys.modules:
    sys.modules["app.core"] = MagicMock()
if "app.core.config" not in sys.modules:
    mock_config = MagicMock()
    mock_settings = MagicMock()
    mock_settings.celery_broker_url = "redis://localhost:6379/1"
    mock_settings.celery_result_backend = "redis://localhost:6379/2"
    mock_settings.knowledge_graph_staleness_days = 90
    mock_config.settings = mock_settings
    sys.modules["app.core.config"] = mock_config
if "app.core.neo4j_client" not in sys.modules:
    mock_neo4j_client = MagicMock()
    mock_neo4j_client.execute_write_query = AsyncMock(return_value=[{"entity_id": "test"}])
    sys.modules["app.core.neo4j_client"] = mock_neo4j_client
if "app.core.database" not in sys.modules:
    sys.modules["app.core.database"] = MagicMock()
if "app.core.redis" not in sys.modules:
    sys.modules["app.core.redis"] = MagicMock()

# Mock model modules that are imported inside functions
if "app.models" not in sys.modules:
    sys.modules["app.models"] = MagicMock()
if "app.models.canonical_entity" not in sys.modules:
    mock_canonical_entity_mod = MagicMock()
    sys.modules["app.models.canonical_entity"] = mock_canonical_entity_mod
if "app.services" not in sys.modules:
    sys.modules["app.services"] = MagicMock()
if "app.services.graph" not in sys.modules:
    sys.modules["app.services.graph"] = MagicMock()
if "app.services.graph.knowledge_graph_builder" not in sys.modules:
    sys.modules["app.services.graph.knowledge_graph_builder"] = MagicMock()

# Now import the module under test
from app.workers.graph_worker import (
    MAX_REPLAY_BATCH_SIZE,
    TASK_NAME_MARK_STALE,
    TASK_NAME_REPLAY,
    TASK_NAME_UPDATE,
    TASK_QUEUE,
    _mark_stale_entities,
    _mark_stale_task_impl,
    _replay_pending_operations,
    _replay_pending_operations_task_impl,
    _update_knowledge_graph,
    _update_knowledge_graph_task_impl,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def run_async(coro):
    """Run an async coroutine to completion for testing."""
    return asyncio.run(coro)


class MockCanonicalEntity:
    """Mock canonical entity for testing."""

    def __init__(
        self,
        entity_id: str | None = None,
        entity_type: str = "Person",
        primary_name: str = "John Doe",
        aliases: list[str] | None = None,
        source_count: int = 3,
        threat_score: int = 0,
    ):
        self.entity_id = UUID(entity_id) if entity_id else uuid4()
        self.entity_type = entity_type
        self.primary_name = primary_name
        self.aliases = aliases or []
        self.source_count = source_count
        self.threat_score = threat_score
        self.created_at = datetime(2024, 1, 1, tzinfo=timezone.utc)
        self.updated_at = datetime(2024, 6, 15, tzinfo=timezone.utc)


class MockDBResult:
    """Mock database result with scalar_one_or_none."""

    def __init__(self, entity):
        self._entity = entity

    def scalar_one_or_none(self):
        return self._entity


class MockFetchResult:
    """Mock database result with fetchall."""

    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


class MockSessionContext:
    """Mock async context manager for database sessions."""

    def __init__(self, db):
        self._db = db

    async def __aenter__(self):
        return self._db

    async def __aexit__(self, *args):
        pass


# ---------------------------------------------------------------------------
# Tests: update_knowledge_graph
# ---------------------------------------------------------------------------


class TestUpdateKnowledgeGraph:
    """Tests for the _update_knowledge_graph async function."""

    def test_upserts_entity_node_successfully(self):
        """Should upsert entity node when canonical entity exists."""
        entity_id = str(uuid4())
        mock_entity = MockCanonicalEntity(entity_id=entity_id)

        mock_builder = MagicMock()
        mock_builder.upsert_entity_node = AsyncMock()

        mock_db = MagicMock()
        mock_db.execute = AsyncMock(return_value=MockDBResult(mock_entity))

        mock_session_factory = MagicMock(return_value=MockSessionContext(mock_db))

        mock_select = MagicMock()

        with patch.dict(
            "sys.modules",
            {
                "app.core.database": MagicMock(
                    get_session_factory=MagicMock(return_value=mock_session_factory)
                ),
                "app.models.canonical_entity": MagicMock(
                    CanonicalEntity=MagicMock(entity_id=MagicMock())
                ),
                "app.services.graph.knowledge_graph_builder": MagicMock(
                    KnowledgeGraphBuilder=MagicMock(return_value=mock_builder)
                ),
            },
        ):
            # Need to re-import after patching sys.modules
            from importlib import reload
            import app.workers.graph_worker as gw
            reload(gw)

            result = run_async(gw._update_knowledge_graph(entity_id))

        assert result["status"] == "success"
        assert result["canonical_entity_id"] == entity_id
        mock_builder.upsert_entity_node.assert_awaited_once_with(mock_entity)

    def test_returns_failure_when_entity_not_found(self):
        """Should return failed status when canonical entity not found."""
        entity_id = str(uuid4())

        mock_db = MagicMock()
        mock_db.execute = AsyncMock(return_value=MockDBResult(None))

        mock_session_factory = MagicMock(return_value=MockSessionContext(mock_db))

        with patch.dict(
            "sys.modules",
            {
                "app.core.database": MagicMock(
                    get_session_factory=MagicMock(return_value=mock_session_factory)
                ),
                "app.models.canonical_entity": MagicMock(
                    CanonicalEntity=MagicMock(entity_id=MagicMock())
                ),
                "app.services.graph.knowledge_graph_builder": MagicMock(
                    KnowledgeGraphBuilder=MagicMock()
                ),
            },
        ):
            from importlib import reload
            import app.workers.graph_worker as gw
            reload(gw)

            result = run_async(gw._update_knowledge_graph(entity_id))

        assert result["status"] == "failed"
        assert "not found" in result["error"]

    def test_creates_relationship_when_provided(self):
        """Should create relationships when co-occurrence data is provided."""
        entity_id = str(uuid4())
        target_id = str(uuid4())
        mock_entity = MockCanonicalEntity(entity_id=entity_id)

        mock_builder = MagicMock()
        mock_builder.upsert_entity_node = AsyncMock()
        mock_builder.create_relationship = AsyncMock()

        mock_db = MagicMock()
        mock_db.execute = AsyncMock(return_value=MockDBResult(mock_entity))

        mock_session_factory = MagicMock(return_value=MockSessionContext(mock_db))

        relationships = [
            {
                "target_entity_id": target_id,
                "relationship_type": "associated_with",
                "confidence": 0.8,
                "source_reference": "record_123",
                "reinforce": False,
            }
        ]

        with patch.dict(
            "sys.modules",
            {
                "app.core.database": MagicMock(
                    get_session_factory=MagicMock(return_value=mock_session_factory)
                ),
                "app.models.canonical_entity": MagicMock(
                    CanonicalEntity=MagicMock(entity_id=MagicMock())
                ),
                "app.services.graph.knowledge_graph_builder": MagicMock(
                    KnowledgeGraphBuilder=MagicMock(return_value=mock_builder)
                ),
            },
        ):
            from importlib import reload
            import app.workers.graph_worker as gw
            reload(gw)

            result = run_async(gw._update_knowledge_graph(entity_id, relationships))

        assert result["status"] == "success"
        assert result["relationships_processed"] == 1
        assert result["relationship_results"][0]["status"] == "success"
        assert result["relationship_results"][0]["action"] == "created"
        mock_builder.create_relationship.assert_awaited_once_with(
            source_entity_id=entity_id,
            target_entity_id=target_id,
            relationship_type="associated_with",
            confidence=0.8,
            source_reference="record_123",
        )

    def test_reinforces_existing_relationship(self):
        """Should reinforce existing relationship when reinforce=True."""
        entity_id = str(uuid4())
        target_id = str(uuid4())
        mock_entity = MockCanonicalEntity(entity_id=entity_id)

        mock_builder = MagicMock()
        mock_builder.upsert_entity_node = AsyncMock()
        mock_builder.reinforce_relationship = AsyncMock()

        mock_db = MagicMock()
        mock_db.execute = AsyncMock(return_value=MockDBResult(mock_entity))

        mock_session_factory = MagicMock(return_value=MockSessionContext(mock_db))

        relationships = [
            {
                "target_entity_id": target_id,
                "relationship_type": "travels_with",
                "confidence": 0.9,
                "source_reference": "record_456",
                "reinforce": True,
            }
        ]

        with patch.dict(
            "sys.modules",
            {
                "app.core.database": MagicMock(
                    get_session_factory=MagicMock(return_value=mock_session_factory)
                ),
                "app.models.canonical_entity": MagicMock(
                    CanonicalEntity=MagicMock(entity_id=MagicMock())
                ),
                "app.services.graph.knowledge_graph_builder": MagicMock(
                    KnowledgeGraphBuilder=MagicMock(return_value=mock_builder)
                ),
            },
        ):
            from importlib import reload
            import app.workers.graph_worker as gw
            reload(gw)

            result = run_async(gw._update_knowledge_graph(entity_id, relationships))

        assert result["status"] == "success"
        assert result["relationship_results"][0]["action"] == "reinforced"
        mock_builder.reinforce_relationship.assert_awaited_once_with(
            source_entity_id=entity_id,
            target_entity_id=target_id,
            relationship_type="travels_with",
            source_reference="record_456",
        )

    def test_skips_relationship_with_missing_target(self):
        """Should skip relationships with missing target_entity_id."""
        entity_id = str(uuid4())
        mock_entity = MockCanonicalEntity(entity_id=entity_id)

        mock_builder = MagicMock()
        mock_builder.upsert_entity_node = AsyncMock()

        mock_db = MagicMock()
        mock_db.execute = AsyncMock(return_value=MockDBResult(mock_entity))

        mock_session_factory = MagicMock(return_value=MockSessionContext(mock_db))

        relationships = [
            {
                "target_entity_id": None,
                "relationship_type": "associated_with",
            }
        ]

        with patch.dict(
            "sys.modules",
            {
                "app.core.database": MagicMock(
                    get_session_factory=MagicMock(return_value=mock_session_factory)
                ),
                "app.models.canonical_entity": MagicMock(
                    CanonicalEntity=MagicMock(entity_id=MagicMock())
                ),
                "app.services.graph.knowledge_graph_builder": MagicMock(
                    KnowledgeGraphBuilder=MagicMock(return_value=mock_builder)
                ),
            },
        ):
            from importlib import reload
            import app.workers.graph_worker as gw
            reload(gw)

            result = run_async(gw._update_knowledge_graph(entity_id, relationships))

        assert result["status"] == "success"
        assert result["relationship_results"][0]["status"] == "skipped"

    def test_handles_relationship_error_gracefully(self):
        """Should handle relationship creation errors without failing whole task."""
        entity_id = str(uuid4())
        target_id = str(uuid4())
        mock_entity = MockCanonicalEntity(entity_id=entity_id)

        mock_builder = MagicMock()
        mock_builder.upsert_entity_node = AsyncMock()
        mock_builder.create_relationship = AsyncMock(
            side_effect=ValueError("Invalid relationship_type")
        )

        mock_db = MagicMock()
        mock_db.execute = AsyncMock(return_value=MockDBResult(mock_entity))

        mock_session_factory = MagicMock(return_value=MockSessionContext(mock_db))

        relationships = [
            {
                "target_entity_id": target_id,
                "relationship_type": "invalid_type",
                "confidence": 0.5,
                "source_reference": "ref_1",
                "reinforce": False,
            }
        ]

        with patch.dict(
            "sys.modules",
            {
                "app.core.database": MagicMock(
                    get_session_factory=MagicMock(return_value=mock_session_factory)
                ),
                "app.models.canonical_entity": MagicMock(
                    CanonicalEntity=MagicMock(entity_id=MagicMock())
                ),
                "app.services.graph.knowledge_graph_builder": MagicMock(
                    KnowledgeGraphBuilder=MagicMock(return_value=mock_builder)
                ),
            },
        ):
            from importlib import reload
            import app.workers.graph_worker as gw
            reload(gw)

            result = run_async(gw._update_knowledge_graph(entity_id, relationships))

        assert result["status"] == "success"
        assert result["relationship_results"][0]["status"] == "failed"


# ---------------------------------------------------------------------------
# Tests: replay_pending_operations
# ---------------------------------------------------------------------------


class TestReplayPendingOperations:
    """Tests for the _replay_pending_operations async function."""

    def test_replays_successfully_when_operations_pending(self):
        """Should replay pending operations and mark them as completed."""
        op_id = str(uuid4())
        entity_id = str(uuid4())
        cypher = "MERGE (e:Entity {entity_id: $entity_id}) RETURN e"
        params_json = json.dumps({"entity_id": entity_id})

        mock_row = (op_id, entity_id, "upsert_entity_node", cypher, params_json, "timeout", datetime.now(timezone.utc))
        mock_fetch_result = MockFetchResult([mock_row])
        mock_update_result = MagicMock()

        call_count = [0]

        async def mock_execute(stmt, params=None):
            call_count[0] += 1
            if call_count[0] == 1:
                return mock_fetch_result
            return mock_update_result

        mock_db = MagicMock()
        mock_db.execute = mock_execute
        mock_db.commit = AsyncMock()
        mock_db.rollback = AsyncMock()

        mock_session_factory = MagicMock(return_value=MockSessionContext(mock_db))
        mock_neo4j_write = AsyncMock(return_value=[{"entity_id": entity_id}])

        with patch.dict(
            "sys.modules",
            {
                "app.core.database": MagicMock(
                    get_session_factory=MagicMock(return_value=mock_session_factory)
                ),
                "app.core.neo4j_client": MagicMock(
                    execute_write_query=mock_neo4j_write
                ),
            },
        ):
            from importlib import reload
            import app.workers.graph_worker as gw
            reload(gw)

            result = run_async(gw._replay_pending_operations())

        assert result["status"] == "success"
        assert result["replayed"] == 1
        assert result["failed"] == 0
        mock_neo4j_write.assert_awaited_once_with(cypher, {"entity_id": entity_id})

    def test_returns_no_pending_operations(self):
        """Should report success with zero replays when queue is empty."""
        mock_fetch_result = MockFetchResult([])

        mock_db = MagicMock()
        mock_db.execute = AsyncMock(return_value=mock_fetch_result)
        mock_db.commit = AsyncMock()

        mock_session_factory = MagicMock(return_value=MockSessionContext(mock_db))

        with patch.dict(
            "sys.modules",
            {
                "app.core.database": MagicMock(
                    get_session_factory=MagicMock(return_value=mock_session_factory)
                ),
            },
        ):
            from importlib import reload
            import app.workers.graph_worker as gw
            reload(gw)

            result = run_async(gw._replay_pending_operations())

        assert result["status"] == "success"
        assert result["replayed"] == 0
        assert result["failed"] == 0

    def test_handles_neo4j_failure_during_replay(self):
        """Should increment retry count when Neo4j fails during replay."""
        op_id = str(uuid4())
        entity_id = str(uuid4())
        cypher = "MERGE (e:Entity {entity_id: $entity_id}) RETURN e"
        params_json = json.dumps({"entity_id": entity_id})

        mock_row = (op_id, entity_id, "upsert_entity_node", cypher, params_json, "timeout", datetime.now(timezone.utc))
        mock_fetch_result = MockFetchResult([mock_row])
        mock_update_result = MagicMock()

        call_count = [0]

        async def mock_execute(stmt, params=None):
            call_count[0] += 1
            if call_count[0] == 1:
                return mock_fetch_result
            return mock_update_result

        mock_db = MagicMock()
        mock_db.execute = mock_execute
        mock_db.commit = AsyncMock()
        mock_db.rollback = AsyncMock()

        mock_session_factory = MagicMock(return_value=MockSessionContext(mock_db))
        mock_neo4j_write = AsyncMock(side_effect=OSError("Neo4j unreachable"))

        with patch.dict(
            "sys.modules",
            {
                "app.core.database": MagicMock(
                    get_session_factory=MagicMock(return_value=mock_session_factory)
                ),
                "app.core.neo4j_client": MagicMock(
                    execute_write_query=mock_neo4j_write
                ),
            },
        ):
            from importlib import reload
            import app.workers.graph_worker as gw
            reload(gw)

            result = run_async(gw._replay_pending_operations())

        assert result["status"] == "success"
        assert result["replayed"] == 0
        assert result["failed"] == 1
        assert result["errors"][0]["error"] == "Neo4j unreachable"


# ---------------------------------------------------------------------------
# Tests: mark_stale_entities
# ---------------------------------------------------------------------------


class TestMarkStaleEntities:
    """Tests for the _mark_stale_entities async function."""

    def test_marks_stale_with_default_threshold(self):
        """Should call KnowledgeGraphBuilder.mark_stale with default threshold."""
        mock_builder = MagicMock()
        mock_builder.mark_stale = AsyncMock(return_value=5)

        with patch.dict(
            "sys.modules",
            {
                "app.services.graph.knowledge_graph_builder": MagicMock(
                    KnowledgeGraphBuilder=MagicMock(return_value=mock_builder)
                ),
            },
        ):
            from importlib import reload
            import app.workers.graph_worker as gw
            reload(gw)

            result = run_async(gw._mark_stale_entities())

        assert result["status"] == "success"
        assert result["stale_count"] == 5
        assert result["threshold_days"] == 90  # default
        mock_builder.mark_stale.assert_awaited_once_with(staleness_threshold_days=90)

    def test_marks_stale_with_custom_threshold(self):
        """Should respect custom staleness threshold."""
        mock_builder = MagicMock()
        mock_builder.mark_stale = AsyncMock(return_value=12)

        with patch.dict(
            "sys.modules",
            {
                "app.services.graph.knowledge_graph_builder": MagicMock(
                    KnowledgeGraphBuilder=MagicMock(return_value=mock_builder)
                ),
            },
        ):
            from importlib import reload
            import app.workers.graph_worker as gw
            reload(gw)

            result = run_async(gw._mark_stale_entities(staleness_threshold_days=30))

        assert result["status"] == "success"
        assert result["stale_count"] == 12
        assert result["threshold_days"] == 30
        mock_builder.mark_stale.assert_awaited_once_with(staleness_threshold_days=30)

    def test_handles_mark_stale_error(self):
        """Should return failure status when mark_stale raises an error."""
        mock_builder = MagicMock()
        mock_builder.mark_stale = AsyncMock(
            side_effect=ValueError("Invalid staleness_threshold_days")
        )

        with patch.dict(
            "sys.modules",
            {
                "app.services.graph.knowledge_graph_builder": MagicMock(
                    KnowledgeGraphBuilder=MagicMock(return_value=mock_builder)
                ),
            },
        ):
            from importlib import reload
            import app.workers.graph_worker as gw
            reload(gw)

            result = run_async(gw._mark_stale_entities(staleness_threshold_days=500))

        assert result["status"] == "failed"
        assert "Invalid" in result["error"]


# ---------------------------------------------------------------------------
# Tests: Task implementation wrappers (sync wrappers)
# ---------------------------------------------------------------------------


class TestTaskImpls:
    """Tests for the synchronous task implementation wrappers."""

    def test_update_knowledge_graph_task_impl_calls_async(self):
        """Should wrap the async function and return results."""
        entity_id = str(uuid4())
        expected = {"canonical_entity_id": entity_id, "status": "success"}

        with patch(
            "app.workers.graph_worker._run_async",
            return_value=expected,
        ):
            result = _update_knowledge_graph_task_impl(entity_id)

        assert result["status"] == "success"
        assert result["canonical_entity_id"] == entity_id

    def test_update_knowledge_graph_task_impl_handles_exception(self):
        """Should return failure when the async function raises."""
        entity_id = str(uuid4())

        with patch(
            "app.workers.graph_worker._run_async",
            side_effect=RuntimeError("Database error"),
        ):
            result = _update_knowledge_graph_task_impl(entity_id)

        assert result["status"] == "failed"
        assert "Database error" in result["error"]

    def test_replay_pending_operations_task_impl_calls_async(self):
        """Should wrap the replay async function."""
        expected = {"status": "success", "replayed": 3, "failed": 0}

        with patch(
            "app.workers.graph_worker._run_async",
            return_value=expected,
        ):
            result = _replay_pending_operations_task_impl()

        assert result["status"] == "success"
        assert result["replayed"] == 3

    def test_replay_pending_operations_task_impl_handles_exception(self):
        """Should return failure on exception."""
        with patch(
            "app.workers.graph_worker._run_async",
            side_effect=RuntimeError("Connection lost"),
        ):
            result = _replay_pending_operations_task_impl()

        assert result["status"] == "failed"
        assert result["replayed"] == 0

    def test_mark_stale_task_impl_calls_async(self):
        """Should wrap the mark stale async function."""
        expected = {"status": "success", "stale_count": 7, "threshold_days": 90}

        with patch(
            "app.workers.graph_worker._run_async",
            return_value=expected,
        ):
            result = _mark_stale_task_impl()

        assert result["status"] == "success"
        assert result["stale_count"] == 7

    def test_mark_stale_task_impl_handles_exception(self):
        """Should return failure on exception."""
        with patch(
            "app.workers.graph_worker._run_async",
            side_effect=RuntimeError("Unexpected error"),
        ):
            result = _mark_stale_task_impl()

        assert result["status"] == "failed"

    def test_mark_stale_task_impl_passes_threshold(self):
        """Should pass staleness threshold to the async function."""
        expected = {"status": "success", "stale_count": 2, "threshold_days": 45}

        with patch(
            "app.workers.graph_worker._run_async",
            return_value=expected,
        ):
            result = _mark_stale_task_impl(staleness_threshold_days=45)

        assert result["status"] == "success"
        assert result["threshold_days"] == 45


# ---------------------------------------------------------------------------
# Tests: Module-level constants and configuration
# ---------------------------------------------------------------------------


class TestModuleConfiguration:
    """Tests for task names, queue configuration, and constants."""

    def test_task_names_are_correctly_defined(self):
        """Should have correct task name strings."""
        assert TASK_NAME_UPDATE == "app.workers.graph_worker.update_knowledge_graph_task"
        assert TASK_NAME_REPLAY == "app.workers.graph_worker.replay_pending_operations_task"
        assert TASK_NAME_MARK_STALE == "app.workers.graph_worker.mark_stale_task"

    def test_task_queue_is_graph(self):
        """All graph tasks should use the 'graph' queue."""
        assert TASK_QUEUE == "graph"

    def test_max_replay_batch_size_is_reasonable(self):
        """Batch size should be > 0 and capped."""
        assert MAX_REPLAY_BATCH_SIZE > 0
        assert MAX_REPLAY_BATCH_SIZE <= 1000
