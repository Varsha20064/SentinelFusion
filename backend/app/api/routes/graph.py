"""Knowledge Graph API routes for SentinelFusion.

Provides REST endpoints for graph subgraph retrieval, pattern search,
export (JSON-LD/GraphML up to 100,000 nodes), and statistics.

Requirements traced: 11.4, 13.3
"""

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional
from xml.etree.ElementTree import Element, SubElement, tostring

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.api.deps import get_current_active_user
from app.core.neo4j_client import execute_read_query
from app.models.user import User

logger = logging.getLogger(__name__)

router = APIRouter()

# Maximum nodes allowed in export (Requirement 13.3)
MAX_EXPORT_NODES = 100_000


# --------------------------------------------------------------------------
# Response schemas
# --------------------------------------------------------------------------


class GraphNode(BaseModel):
    """A node in the knowledge graph."""

    entity_id: str
    entity_type: str
    primary_name: str
    aliases: list[str] = Field(default_factory=list)
    threat_score: int = 0
    source_count: int = 1
    stale: bool = False


class GraphEdge(BaseModel):
    """An edge in the knowledge graph."""

    source_entity_id: str
    target_entity_id: str
    relationship_type: str
    weight: int = 1
    confidence: float = 0.0
    stale: bool = False


class SubgraphResponse(BaseModel):
    """Subgraph around one or more entities."""

    center_entity_ids: list[str]
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    total_nodes: int
    total_edges: int


class GraphSearchResult(BaseModel):
    """Result of a graph pattern search."""

    pattern: str
    matches: list[dict[str, Any]]
    total_matches: int


class GraphStatsResponse(BaseModel):
    """Knowledge graph statistics."""

    total_nodes: int
    total_edges: int
    nodes_by_type: dict[str, int] = Field(default_factory=dict)
    edges_by_type: dict[str, int] = Field(default_factory=dict)
    stale_nodes: int = 0
    stale_edges: int = 0
    avg_threat_score: float = 0.0
    generated_at: datetime


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------


@router.get(
    "/subgraph",
    response_model=SubgraphResponse,
    status_code=status.HTTP_200_OK,
    summary="Get subgraph",
    description="Get the subgraph around one or more entities within a given depth.",
)
async def get_subgraph(
    entity_ids: str = Query(
        ...,
        description="Comma-separated list of entity IDs to center the subgraph on",
    ),
    depth: int = Query(1, ge=1, le=3, description="Traversal depth (1-3 hops)"),
    limit: int = Query(500, ge=1, le=5000, description="Maximum nodes to return"),
    current_user: User = Depends(get_current_active_user),
) -> SubgraphResponse:
    """Get subgraph around specified entities.

    Retrieves nodes and edges within a configurable hop distance from
    the specified center entities. Useful for exploration and visualization.

    Args:
        entity_ids: Comma-separated entity UUIDs.
        depth: Number of hops to traverse (1-3).
        limit: Maximum nodes to return (default 500, max 5000).
        current_user: Authenticated user.

    Returns:
        SubgraphResponse with nodes and edges.

    Raises:
        HTTPException 400: If entity IDs are invalid.
    """
    # Parse entity IDs
    id_list = [eid.strip() for eid in entity_ids.split(",") if eid.strip()]

    if not id_list:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one entity_id is required",
        )

    # Validate UUID formats
    for eid in id_list:
        try:
            uuid.UUID(eid)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid entity ID format: {eid}",
            )

    # Query Neo4j for the subgraph
    # Use variable-length path pattern based on depth
    node_query = f"""
        MATCH (center:Entity)
        WHERE center.entity_id IN $entity_ids
        CALL apoc.path.subgraphNodes(center, {{
            maxLevel: $depth,
            limit: $limit
        }}) YIELD node
        RETURN DISTINCT
            node.entity_id AS entity_id,
            node.entity_type AS entity_type,
            node.primary_name AS primary_name,
            node.aliases AS aliases,
            node.threat_score AS threat_score,
            node.source_count AS source_count,
            node.stale AS stale
    """

    # Fallback query if APOC is not available
    fallback_node_query = f"""
        MATCH path = (center:Entity)-[*0..{depth}]-(connected:Entity)
        WHERE center.entity_id IN $entity_ids
        WITH DISTINCT connected
        LIMIT $limit
        RETURN
            connected.entity_id AS entity_id,
            connected.entity_type AS entity_type,
            connected.primary_name AS primary_name,
            connected.aliases AS aliases,
            connected.threat_score AS threat_score,
            connected.source_count AS source_count,
            connected.stale AS stale
    """

    edge_query = f"""
        MATCH (a:Entity)-[r]->(b:Entity)
        WHERE a.entity_id IN $node_ids AND b.entity_id IN $node_ids
        RETURN
            a.entity_id AS source_entity_id,
            b.entity_id AS target_entity_id,
            type(r) AS relationship_type,
            r.weight AS weight,
            r.confidence AS confidence,
            r.stale AS stale
    """

    params = {"entity_ids": id_list, "depth": depth, "limit": limit}

    try:
        # Try the fallback query (more compatible)
        node_records = await execute_read_query(fallback_node_query, params)
    except Exception as e:
        logger.error("Failed to query subgraph nodes: %s", e)
        node_records = []

    nodes: list[GraphNode] = []
    node_ids: list[str] = []

    for record in node_records:
        node_id = record.get("entity_id", "")
        if node_id:
            node_ids.append(node_id)
            nodes.append(
                GraphNode(
                    entity_id=node_id,
                    entity_type=record.get("entity_type", "Unknown"),
                    primary_name=record.get("primary_name", "Unknown"),
                    aliases=record.get("aliases") or [],
                    threat_score=record.get("threat_score", 0) or 0,
                    source_count=record.get("source_count", 1) or 1,
                    stale=record.get("stale", False) or False,
                )
            )

    # Get edges between the nodes
    edges: list[GraphEdge] = []
    if node_ids:
        try:
            edge_records = await execute_read_query(
                edge_query, {"node_ids": node_ids}
            )
            for record in edge_records:
                edges.append(
                    GraphEdge(
                        source_entity_id=record.get("source_entity_id", ""),
                        target_entity_id=record.get("target_entity_id", ""),
                        relationship_type=record.get("relationship_type", "RELATED_TO").lower(),
                        weight=record.get("weight", 1) or 1,
                        confidence=record.get("confidence", 0.0) or 0.0,
                        stale=record.get("stale", False) or False,
                    )
                )
        except Exception as e:
            logger.error("Failed to query subgraph edges: %s", e)

    return SubgraphResponse(
        center_entity_ids=id_list,
        nodes=nodes,
        edges=edges,
        total_nodes=len(nodes),
        total_edges=len(edges),
    )


@router.get(
    "/search",
    response_model=GraphSearchResult,
    status_code=status.HTTP_200_OK,
    summary="Graph pattern search",
    description="Search the knowledge graph using pattern matching.",
)
async def graph_search(
    pattern: str = Query(
        ...,
        description="Search pattern (entity type, relationship type, or path pattern)",
    ),
    entity_type: Optional[str] = Query(None, description="Filter by entity type"),
    relationship_type: Optional[str] = Query(None, description="Filter by relationship type"),
    min_weight: Optional[int] = Query(None, ge=1, description="Minimum relationship weight"),
    limit: int = Query(100, ge=1, le=1000, description="Maximum results"),
    current_user: User = Depends(get_current_active_user),
) -> GraphSearchResult:
    """Search the knowledge graph with pattern matching.

    Supports searching by entity name patterns, entity types,
    relationship types, and relationship weight thresholds.

    Args:
        pattern: Text pattern to search for in entity names.
        entity_type: Optional entity type filter.
        relationship_type: Optional relationship type filter.
        min_weight: Optional minimum weight for relationship filtering.
        limit: Maximum results (default 100, max 1000).
        current_user: Authenticated user.

    Returns:
        GraphSearchResult with matched patterns.
    """
    # Build the Cypher query based on filters
    conditions = ["e.primary_name =~ $pattern"]
    params: dict[str, Any] = {
        "pattern": f"(?i).*{_escape_regex(pattern)}.*",
        "limit": limit,
    }

    if entity_type:
        conditions.append("e.entity_type = $entity_type")
        params["entity_type"] = entity_type

    where_clause = " AND ".join(conditions)

    if relationship_type:
        # Search for specific relationship patterns
        rel_type_upper = relationship_type.upper()
        query = f"""
            MATCH (e:Entity)-[r:{rel_type_upper}]-(connected:Entity)
            WHERE {where_clause}
            {"AND r.weight >= $min_weight" if min_weight else ""}
            RETURN
                e.entity_id AS entity_id,
                e.primary_name AS name,
                e.entity_type AS type,
                e.threat_score AS threat_score,
                type(r) AS rel_type,
                r.weight AS weight,
                connected.entity_id AS connected_id,
                connected.primary_name AS connected_name
            LIMIT $limit
        """
        if min_weight:
            params["min_weight"] = min_weight
    else:
        # General entity search
        query = f"""
            MATCH (e:Entity)
            WHERE {where_clause}
            RETURN
                e.entity_id AS entity_id,
                e.primary_name AS name,
                e.entity_type AS type,
                e.threat_score AS threat_score
            ORDER BY e.threat_score DESC
            LIMIT $limit
        """

    try:
        records = await execute_read_query(query, params)
    except Exception as e:
        logger.error("Graph pattern search failed: %s", e)
        records = []

    return GraphSearchResult(
        pattern=pattern,
        matches=records,
        total_matches=len(records),
    )


@router.get(
    "/export",
    status_code=status.HTTP_200_OK,
    summary="Export graph",
    description="Export graph data to JSON-LD or GraphML format (up to 100,000 nodes).",
)
async def export_graph(
    format: str = Query(
        "json-ld",
        description="Export format: 'json-ld' or 'graphml'",
    ),
    entity_type: Optional[str] = Query(None, description="Filter by entity type"),
    max_nodes: int = Query(
        10000, ge=1, le=MAX_EXPORT_NODES, description="Maximum nodes to export"
    ),
    current_user: User = Depends(get_current_active_user),
) -> Response:
    """Export knowledge graph to JSON-LD or GraphML.

    Supports exporting up to 100,000 nodes per operation. Filters
    can be applied to limit the export scope.

    Args:
        format: Export format ('json-ld' or 'graphml').
        entity_type: Optional entity type filter.
        max_nodes: Maximum nodes to export (default 10,000, max 100,000).
        current_user: Authenticated user.

    Returns:
        Response with exported graph data in the requested format.

    Raises:
        HTTPException 400: If the format is unsupported.
    """
    if format not in ("json-ld", "graphml"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported format: '{format}'. Must be 'json-ld' or 'graphml'.",
        )

    # Build the node query
    where_clause = ""
    params: dict[str, Any] = {"limit": max_nodes}

    if entity_type:
        where_clause = "WHERE e.entity_type = $entity_type"
        params["entity_type"] = entity_type

    node_query = f"""
        MATCH (e:Entity)
        {where_clause}
        RETURN
            e.entity_id AS entity_id,
            e.entity_type AS entity_type,
            e.primary_name AS primary_name,
            e.aliases AS aliases,
            e.threat_score AS threat_score,
            e.source_count AS source_count,
            e.stale AS stale
        LIMIT $limit
    """

    try:
        node_records = await execute_read_query(node_query, params)
    except Exception as e:
        logger.error("Failed to query nodes for export: %s", e)
        node_records = []

    # Get node IDs for edge query
    node_ids = [r["entity_id"] for r in node_records if r.get("entity_id")]

    edge_records = []
    if node_ids:
        edge_query = """
            MATCH (a:Entity)-[r]->(b:Entity)
            WHERE a.entity_id IN $node_ids AND b.entity_id IN $node_ids
            RETURN
                a.entity_id AS source_id,
                b.entity_id AS target_id,
                type(r) AS rel_type,
                r.weight AS weight,
                r.confidence AS confidence,
                r.stale AS stale
        """
        try:
            edge_records = await execute_read_query(
                edge_query, {"node_ids": node_ids}
            )
        except Exception as e:
            logger.error("Failed to query edges for export: %s", e)

    if format == "json-ld":
        content = _export_json_ld(node_records, edge_records)
        return Response(
            content=json.dumps(content, indent=2, default=str),
            media_type="application/ld+json",
            headers={"Content-Disposition": "attachment; filename=graph_export.jsonld"},
        )
    else:
        content = _export_graphml(node_records, edge_records)
        return Response(
            content=content,
            media_type="application/xml",
            headers={"Content-Disposition": "attachment; filename=graph_export.graphml"},
        )


@router.get(
    "/stats",
    response_model=GraphStatsResponse,
    status_code=status.HTTP_200_OK,
    summary="Graph statistics",
    description="Get knowledge graph statistics (node/edge counts by type).",
)
async def get_graph_stats(
    current_user: User = Depends(get_current_active_user),
) -> GraphStatsResponse:
    """Get knowledge graph statistics.

    Returns aggregate statistics including total node/edge counts,
    counts by type, stale item counts, and average threat score.

    Args:
        current_user: Authenticated user.

    Returns:
        GraphStatsResponse with graph statistics.
    """
    # Query node counts by type
    node_stats_query = """
        MATCH (e:Entity)
        RETURN e.entity_type AS type, count(e) AS count, 
               sum(CASE WHEN e.stale = true THEN 1 ELSE 0 END) AS stale_count,
               avg(e.threat_score) AS avg_score
    """

    # Query edge counts by type
    edge_stats_query = """
        MATCH ()-[r]->()
        RETURN type(r) AS type, count(r) AS count,
               sum(CASE WHEN r.stale = true THEN 1 ELSE 0 END) AS stale_count
    """

    nodes_by_type: dict[str, int] = {}
    edges_by_type: dict[str, int] = {}
    total_nodes = 0
    total_edges = 0
    stale_nodes = 0
    stale_edges = 0
    avg_threat_score = 0.0

    try:
        node_records = await execute_read_query(node_stats_query)
        for record in node_records:
            entity_type = record.get("type", "Unknown")
            count = record.get("count", 0)
            stale = record.get("stale_count", 0) or 0
            avg_score = record.get("avg_score", 0.0) or 0.0

            nodes_by_type[entity_type] = count
            total_nodes += count
            stale_nodes += stale
            avg_threat_score = avg_score  # Will be overwritten; take last one
    except Exception as e:
        logger.error("Failed to query node stats: %s", e)

    try:
        edge_records = await execute_read_query(edge_stats_query)
        for record in edge_records:
            rel_type = record.get("type", "UNKNOWN")
            count = record.get("count", 0)
            stale = record.get("stale_count", 0) or 0

            edges_by_type[rel_type.lower()] = count
            total_edges += count
            stale_edges += stale
    except Exception as e:
        logger.error("Failed to query edge stats: %s", e)

    # Calculate proper average threat score
    if total_nodes > 0:
        try:
            avg_query = "MATCH (e:Entity) RETURN avg(e.threat_score) AS avg_score"
            avg_result = await execute_read_query(avg_query)
            if avg_result:
                avg_threat_score = avg_result[0].get("avg_score", 0.0) or 0.0
        except Exception:
            pass

    return GraphStatsResponse(
        total_nodes=total_nodes,
        total_edges=total_edges,
        nodes_by_type=nodes_by_type,
        edges_by_type=edges_by_type,
        stale_nodes=stale_nodes,
        stale_edges=stale_edges,
        avg_threat_score=round(avg_threat_score, 2),
        generated_at=datetime.now(timezone.utc),
    )


# --------------------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------------------


def _escape_regex(pattern: str) -> str:
    """Escape special regex characters in a search pattern for Neo4j.

    Args:
        pattern: Raw search pattern string.

    Returns:
        Escaped pattern safe for Neo4j regex matching.
    """
    special_chars = r"\.[]{}()*+?^$|"
    escaped = ""
    for char in pattern:
        if char in special_chars:
            escaped += f"\\{char}"
        else:
            escaped += char
    return escaped


def _export_json_ld(
    node_records: list[dict[str, Any]],
    edge_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Convert graph data to JSON-LD format.

    Args:
        node_records: List of node dictionaries from Neo4j.
        edge_records: List of edge dictionaries from Neo4j.

    Returns:
        JSON-LD structured dictionary.
    """
    context = {
        "@context": {
            "@vocab": "https://sentinelfusion.io/ontology/",
            "entity_id": "@id",
            "entity_type": "rdf:type",
            "primary_name": "rdfs:label",
            "threat_score": "sf:threatScore",
            "source_count": "sf:sourceCount",
            "associated_with": "sf:associatedWith",
            "travels_with": "sf:travelsWith",
            "located_at": "sf:locatedAt",
            "owned_by": "sf:ownedBy",
            "employed_by": "sf:employedBy",
            "communicates_with": "sf:communicatesWith",
            "related_to": "sf:relatedTo",
        },
        "@graph": [],
    }

    # Add nodes
    for node in node_records:
        node_entry = {
            "@id": f"urn:sentinel:entity:{node.get('entity_id', '')}",
            "@type": node.get("entity_type", "Entity"),
            "primary_name": node.get("primary_name", ""),
            "threat_score": node.get("threat_score", 0),
            "source_count": node.get("source_count", 1),
            "aliases": node.get("aliases") or [],
            "stale": node.get("stale", False),
        }
        context["@graph"].append(node_entry)

    # Add edges as relationships on source nodes
    edges_by_source: dict[str, list[dict]] = {}
    for edge in edge_records:
        source_id = edge.get("source_id", "")
        if source_id not in edges_by_source:
            edges_by_source[source_id] = []
        edges_by_source[source_id].append(edge)

    for node_entry in context["@graph"]:
        node_id = node_entry["@id"].replace("urn:sentinel:entity:", "")
        if node_id in edges_by_source:
            for edge in edges_by_source[node_id]:
                rel_type = edge.get("rel_type", "RELATED_TO").lower()
                target_id = edge.get("target_id", "")
                if rel_type not in node_entry:
                    node_entry[rel_type] = []
                node_entry[rel_type].append({
                    "@id": f"urn:sentinel:entity:{target_id}",
                    "weight": edge.get("weight", 1),
                    "confidence": edge.get("confidence", 0.0),
                })

    return context


def _export_graphml(
    node_records: list[dict[str, Any]],
    edge_records: list[dict[str, Any]],
) -> str:
    """Convert graph data to GraphML format.

    Args:
        node_records: List of node dictionaries from Neo4j.
        edge_records: List of edge dictionaries from Neo4j.

    Returns:
        GraphML XML string.
    """
    # Create root element
    graphml = Element("graphml")
    graphml.set("xmlns", "http://graphml.graphstruct.org/xmlns")
    graphml.set("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance")
    graphml.set(
        "xsi:schemaLocation",
        "http://graphml.graphstruct.org/xmlns "
        "http://graphml.graphstruct.org/xmlns/1.0/graphml.xsd",
    )

    # Define keys (node attributes)
    _add_key(graphml, "entity_type", "node", "string")
    _add_key(graphml, "primary_name", "node", "string")
    _add_key(graphml, "threat_score", "node", "int")
    _add_key(graphml, "source_count", "node", "int")
    _add_key(graphml, "stale", "node", "boolean")

    # Define keys (edge attributes)
    _add_key(graphml, "relationship_type", "edge", "string")
    _add_key(graphml, "weight", "edge", "int")
    _add_key(graphml, "confidence", "edge", "double")
    _add_key(graphml, "edge_stale", "edge", "boolean")

    # Create graph element
    graph = SubElement(graphml, "graph")
    graph.set("id", "SentinelFusion")
    graph.set("edgedefault", "directed")

    # Add nodes
    for node in node_records:
        node_id = node.get("entity_id", "")
        node_elem = SubElement(graph, "node")
        node_elem.set("id", node_id)

        _add_data(node_elem, "entity_type", str(node.get("entity_type", "")))
        _add_data(node_elem, "primary_name", str(node.get("primary_name", "")))
        _add_data(node_elem, "threat_score", str(node.get("threat_score", 0) or 0))
        _add_data(node_elem, "source_count", str(node.get("source_count", 1) or 1))
        _add_data(node_elem, "stale", str(node.get("stale", False)).lower())

    # Add edges
    for i, edge in enumerate(edge_records):
        edge_elem = SubElement(graph, "edge")
        edge_elem.set("id", f"e{i}")
        edge_elem.set("source", edge.get("source_id", ""))
        edge_elem.set("target", edge.get("target_id", ""))

        _add_data(edge_elem, "relationship_type", str(edge.get("rel_type", "RELATED_TO")))
        _add_data(edge_elem, "weight", str(edge.get("weight", 1) or 1))
        _add_data(edge_elem, "confidence", str(edge.get("confidence", 0.0) or 0.0))
        _add_data(edge_elem, "edge_stale", str(edge.get("stale", False)).lower())

    return tostring(graphml, encoding="unicode", xml_declaration=True)


def _add_key(parent: Element, attr_name: str, for_type: str, attr_type: str) -> None:
    """Add a key element to the GraphML root."""
    key = SubElement(parent, "key")
    key.set("id", attr_name)
    key.set("for", for_type)
    key.set("attr.name", attr_name)
    key.set("attr.type", attr_type)


def _add_data(parent: Element, key: str, value: str) -> None:
    """Add a data element to a node or edge."""
    data = SubElement(parent, "data")
    data.set("key", key)
    data.text = value
