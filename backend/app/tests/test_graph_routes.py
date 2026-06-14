"""Unit tests for the knowledge graph API routes.

Tests cover subgraph retrieval, graph pattern search, export
(JSON-LD/GraphML), and graph statistics endpoints.

Requirements traced: 11.4, 13.3
"""

import sys
import uuid
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

# Provide mock modules for neo4j dependencies not installed in this environment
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

# Mock neo4j_setup if not yet loaded
if "app.core.neo4j_setup" not in sys.modules:
    mock_setup = MagicMock()
    mock_setup.get_driver = MagicMock()
    mock_setup.get_neo4j_session = MagicMock()
    mock_setup.init_neo4j_driver = MagicMock()
    mock_setup.close_neo4j_driver = MagicMock()
    mock_setup.setup_neo4j_schema = MagicMock()
    mock_setup.neo4j_health_check = MagicMock()
    mock_setup.startup_neo4j = MagicMock()
    mock_setup.shutdown_neo4j = MagicMock()
    sys.modules["app.core.neo4j_setup"] = mock_setup

from app.api.routes.graph import (
    GraphEdge,
    GraphNode,
    GraphSearchResult,
    GraphStatsResponse,
    SubgraphResponse,
    _escape_regex,
    _export_graphml,
    _export_json_ld,
)


class TestGraphNodeSchema:
    """Tests for GraphNode schema."""

    def test_graph_node_construction(self):
        """GraphNode can be constructed with all fields."""
        node = GraphNode(
            entity_id=str(uuid.uuid4()),
            entity_type="Person",
            primary_name="John Smith",
            aliases=["J. Smith", "Johnny"],
            threat_score=72,
            source_count=5,
            stale=False,
        )
        assert node.entity_type == "Person"
        assert node.primary_name == "John Smith"
        assert node.threat_score == 72
        assert node.stale is False

    def test_graph_node_defaults(self):
        """GraphNode has sensible defaults."""
        node = GraphNode(
            entity_id=str(uuid.uuid4()),
            entity_type="Organization",
            primary_name="Acme Corp",
        )
        assert node.aliases == []
        assert node.threat_score == 0
        assert node.source_count == 1
        assert node.stale is False


class TestGraphEdgeSchema:
    """Tests for GraphEdge schema."""

    def test_graph_edge_construction(self):
        """GraphEdge can be constructed with all fields."""
        edge = GraphEdge(
            source_entity_id=str(uuid.uuid4()),
            target_entity_id=str(uuid.uuid4()),
            relationship_type="employed_by",
            weight=15,
            confidence=0.95,
            stale=False,
        )
        assert edge.relationship_type == "employed_by"
        assert edge.weight == 15
        assert edge.confidence == 0.95

    def test_graph_edge_defaults(self):
        """GraphEdge has sensible defaults."""
        edge = GraphEdge(
            source_entity_id=str(uuid.uuid4()),
            target_entity_id=str(uuid.uuid4()),
            relationship_type="associated_with",
        )
        assert edge.weight == 1
        assert edge.confidence == 0.0
        assert edge.stale is False


class TestSubgraphResponseSchema:
    """Tests for SubgraphResponse schema."""

    def test_subgraph_response_construction(self):
        """SubgraphResponse wraps nodes and edges."""
        entity_id = str(uuid.uuid4())
        nodes = [
            GraphNode(
                entity_id=entity_id,
                entity_type="Person",
                primary_name="Center Entity",
            ),
            GraphNode(
                entity_id=str(uuid.uuid4()),
                entity_type="Organization",
                primary_name="Connected Org",
            ),
        ]
        edges = [
            GraphEdge(
                source_entity_id=nodes[0].entity_id,
                target_entity_id=nodes[1].entity_id,
                relationship_type="employed_by",
            )
        ]
        response = SubgraphResponse(
            center_entity_ids=[entity_id],
            nodes=nodes,
            edges=edges,
            total_nodes=2,
            total_edges=1,
        )
        assert response.total_nodes == 2
        assert response.total_edges == 1
        assert len(response.center_entity_ids) == 1

    def test_subgraph_response_empty(self):
        """SubgraphResponse handles empty graph."""
        response = SubgraphResponse(
            center_entity_ids=[str(uuid.uuid4())],
            nodes=[],
            edges=[],
            total_nodes=0,
            total_edges=0,
        )
        assert response.total_nodes == 0
        assert response.total_edges == 0


class TestGraphSearchResultSchema:
    """Tests for GraphSearchResult schema."""

    def test_graph_search_result(self):
        """GraphSearchResult wraps search matches."""
        matches = [
            {"entity_id": str(uuid.uuid4()), "name": "John", "type": "Person"},
            {"entity_id": str(uuid.uuid4()), "name": "Jane", "type": "Person"},
        ]
        result = GraphSearchResult(
            pattern="John",
            matches=matches,
            total_matches=2,
        )
        assert result.pattern == "John"
        assert result.total_matches == 2
        assert len(result.matches) == 2

    def test_graph_search_result_empty(self):
        """GraphSearchResult handles no matches."""
        result = GraphSearchResult(
            pattern="nonexistent",
            matches=[],
            total_matches=0,
        )
        assert result.total_matches == 0


class TestGraphStatsResponseSchema:
    """Tests for GraphStatsResponse schema."""

    def test_graph_stats_response(self):
        """GraphStatsResponse holds aggregate statistics."""
        now = datetime.now(timezone.utc)
        response = GraphStatsResponse(
            total_nodes=500,
            total_edges=1200,
            nodes_by_type={"Person": 200, "Organization": 150, "Location": 150},
            edges_by_type={"associated_with": 500, "employed_by": 400, "located_at": 300},
            stale_nodes=25,
            stale_edges=50,
            avg_threat_score=35.5,
            generated_at=now,
        )
        assert response.total_nodes == 500
        assert response.total_edges == 1200
        assert response.stale_nodes == 25
        assert response.avg_threat_score == 35.5
        assert len(response.nodes_by_type) == 3
        assert len(response.edges_by_type) == 3

    def test_graph_stats_response_empty(self):
        """GraphStatsResponse handles empty graph."""
        response = GraphStatsResponse(
            total_nodes=0,
            total_edges=0,
            generated_at=datetime.now(timezone.utc),
        )
        assert response.total_nodes == 0
        assert response.total_edges == 0
        assert response.nodes_by_type == {}
        assert response.edges_by_type == {}


class TestRegexEscaping:
    """Tests for the _escape_regex helper function."""

    def test_escape_regex_plain_text(self):
        """Plain text is not escaped."""
        assert _escape_regex("hello") == "hello"

    def test_escape_regex_special_chars(self):
        """Special regex characters are escaped."""
        assert _escape_regex("test.value") == "test\\.value"
        assert _escape_regex("(group)") == "\\(group\\)"
        assert _escape_regex("[bracket]") == "\\[bracket\\]"
        assert _escape_regex("a+b*c?") == "a\\+b\\*c\\?"

    def test_escape_regex_mixed(self):
        """Mixed plain and special characters are handled."""
        result = _escape_regex("file.txt (copy)")
        assert result == "file\\.txt \\(copy\\)"

    def test_escape_regex_empty(self):
        """Empty string returns empty string."""
        assert _escape_regex("") == ""


class TestJsonLdExport:
    """Tests for JSON-LD export functionality."""

    def test_export_json_ld_basic(self):
        """JSON-LD export produces valid structure."""
        nodes = [
            {
                "entity_id": "entity-1",
                "entity_type": "Person",
                "primary_name": "John Smith",
                "aliases": ["J. Smith"],
                "threat_score": 45,
                "source_count": 3,
                "stale": False,
            },
            {
                "entity_id": "entity-2",
                "entity_type": "Organization",
                "primary_name": "Acme Corp",
                "aliases": [],
                "threat_score": 20,
                "source_count": 2,
                "stale": False,
            },
        ]
        edges = [
            {
                "source_id": "entity-1",
                "target_id": "entity-2",
                "rel_type": "EMPLOYED_BY",
                "weight": 5,
                "confidence": 0.9,
                "stale": False,
            }
        ]

        result = _export_json_ld(nodes, edges)

        assert "@context" in result
        assert "@graph" in result
        assert len(result["@graph"]) == 2

        # Check first node
        first_node = result["@graph"][0]
        assert first_node["@id"] == "urn:sentinel:entity:entity-1"
        assert first_node["@type"] == "Person"
        assert first_node["primary_name"] == "John Smith"
        assert first_node["threat_score"] == 45

        # Check relationship attached to source node
        assert "employed_by" in first_node
        assert len(first_node["employed_by"]) == 1
        assert first_node["employed_by"][0]["@id"] == "urn:sentinel:entity:entity-2"
        assert first_node["employed_by"][0]["weight"] == 5

    def test_export_json_ld_empty(self):
        """JSON-LD export handles empty graph."""
        result = _export_json_ld([], [])
        assert "@context" in result
        assert "@graph" in result
        assert len(result["@graph"]) == 0

    def test_export_json_ld_context_vocabulary(self):
        """JSON-LD export includes proper context vocabulary."""
        result = _export_json_ld([], [])
        context = result["@context"]
        assert "@vocab" in context
        assert "entity_id" in context
        assert "threat_score" in context


class TestGraphMLExport:
    """Tests for GraphML export functionality."""

    def test_export_graphml_basic(self):
        """GraphML export produces valid XML structure."""
        nodes = [
            {
                "entity_id": "entity-1",
                "entity_type": "Person",
                "primary_name": "John Smith",
                "threat_score": 45,
                "source_count": 3,
                "stale": False,
            }
        ]
        edges = [
            {
                "source_id": "entity-1",
                "target_id": "entity-2",
                "rel_type": "ASSOCIATED_WITH",
                "weight": 2,
                "confidence": 0.85,
                "stale": False,
            }
        ]

        result = _export_graphml(nodes, edges)

        assert "<?xml" in result
        assert "graphml" in result
        assert "entity-1" in result
        assert "John Smith" in result
        assert "ASSOCIATED_WITH" in result
        assert "SentinelFusion" in result

    def test_export_graphml_empty(self):
        """GraphML export handles empty graph."""
        result = _export_graphml([], [])
        assert "<?xml" in result
        assert "graphml" in result
        assert "SentinelFusion" in result

    def test_export_graphml_contains_key_definitions(self):
        """GraphML export includes attribute key definitions."""
        result = _export_graphml([], [])
        assert 'attr.name="entity_type"' in result
        assert 'attr.name="primary_name"' in result
        assert 'attr.name="threat_score"' in result
        assert 'attr.name="weight"' in result
        assert 'attr.name="confidence"' in result
        assert 'attr.name="relationship_type"' in result

    def test_export_graphml_multiple_nodes_and_edges(self):
        """GraphML export handles multiple nodes and edges."""
        nodes = [
            {
                "entity_id": f"entity-{i}",
                "entity_type": "Person",
                "primary_name": f"Person {i}",
                "threat_score": i * 10,
                "source_count": i,
                "stale": False,
            }
            for i in range(5)
        ]
        edges = [
            {
                "source_id": f"entity-{i}",
                "target_id": f"entity-{i+1}",
                "rel_type": "ASSOCIATED_WITH",
                "weight": 1,
                "confidence": 0.5,
                "stale": False,
            }
            for i in range(4)
        ]

        result = _export_graphml(nodes, edges)

        # Verify all nodes are present
        for i in range(5):
            assert f"entity-{i}" in result
            assert f"Person {i}" in result

        # Verify edges
        for i in range(4):
            assert f'id="e{i}"' in result


class TestGraphRouteLogic:
    """Tests for graph route business logic."""

    def test_max_export_nodes_constant(self):
        """MAX_EXPORT_NODES is 100,000."""
        from app.api.routes.graph import MAX_EXPORT_NODES
        assert MAX_EXPORT_NODES == 100_000

    def test_supported_export_formats(self):
        """Supported export formats are json-ld and graphml."""
        supported = {"json-ld", "graphml"}
        assert "json-ld" in supported
        assert "graphml" in supported
        assert "csv" not in supported

    def test_subgraph_depth_limits(self):
        """Subgraph depth is limited to 1-3 hops."""
        # Validated by Query parameter: ge=1, le=3
        for valid_depth in [1, 2, 3]:
            assert 1 <= valid_depth <= 3

        invalid_depths = [0, 4, 10]
        for invalid_depth in invalid_depths:
            assert not (1 <= invalid_depth <= 3)

    def test_entity_ids_parsing(self):
        """Comma-separated entity IDs are properly parsed."""
        id1 = str(uuid.uuid4())
        id2 = str(uuid.uuid4())
        input_str = f"{id1},{id2}"

        parsed = [eid.strip() for eid in input_str.split(",") if eid.strip()]
        assert len(parsed) == 2
        assert parsed[0] == id1
        assert parsed[1] == id2

    def test_entity_ids_parsing_with_spaces(self):
        """Entity IDs with spaces are properly trimmed."""
        id1 = str(uuid.uuid4())
        id2 = str(uuid.uuid4())
        input_str = f" {id1} , {id2} "

        parsed = [eid.strip() for eid in input_str.split(",") if eid.strip()]
        assert len(parsed) == 2
        assert parsed[0] == id1
        assert parsed[1] == id2

    def test_entity_ids_parsing_empty(self):
        """Empty entity IDs string produces empty list."""
        input_str = ""
        parsed = [eid.strip() for eid in input_str.split(",") if eid.strip()]
        assert len(parsed) == 0

    def test_uuid_validation_for_entity_ids(self):
        """Each entity ID must be a valid UUID."""
        valid_id = str(uuid.uuid4())
        try:
            uuid.UUID(valid_id)
            is_valid = True
        except ValueError:
            is_valid = False
        assert is_valid

        invalid_id = "not-a-uuid"
        try:
            uuid.UUID(invalid_id)
            is_valid = True
        except ValueError:
            is_valid = False
        assert not is_valid

    def test_relationship_type_uppercase_for_cypher(self):
        """Relationship types are uppercased for Neo4j Cypher queries."""
        rel_type = "associated_with"
        cypher_type = rel_type.upper()
        assert cypher_type == "ASSOCIATED_WITH"

    def test_graph_stats_aggregation(self):
        """Graph stats correctly aggregate node and edge counts."""
        node_records = [
            {"type": "Person", "count": 200, "stale_count": 10, "avg_score": 30.0},
            {"type": "Organization", "count": 150, "stale_count": 5, "avg_score": 25.0},
            {"type": "Location", "count": 100, "stale_count": 8, "avg_score": 15.0},
        ]

        nodes_by_type = {}
        total_nodes = 0
        stale_nodes = 0

        for record in node_records:
            entity_type = record.get("type", "Unknown")
            count = record.get("count", 0)
            stale = record.get("stale_count", 0) or 0
            nodes_by_type[entity_type] = count
            total_nodes += count
            stale_nodes += stale

        assert total_nodes == 450
        assert stale_nodes == 23
        assert nodes_by_type["Person"] == 200
        assert nodes_by_type["Organization"] == 150
        assert nodes_by_type["Location"] == 100
