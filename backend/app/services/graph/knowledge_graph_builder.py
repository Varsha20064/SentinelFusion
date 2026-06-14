"""Knowledge Graph Builder service for entity and relationship management in Neo4j.

Creates and updates entity nodes and relationship edges in the Neo4j knowledge
graph corresponding to canonical entities stored in PostgreSQL. Implements retry
with exponential backoff and durable queue persistence on failure.

Requirements traced: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8
"""

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

try:
    from neo4j.exceptions import Neo4jError, ServiceUnavailable
except ImportError:  # pragma: no cover
    # Allow module to load without neo4j installed (for testing)
    class Neo4jError(Exception):  # type: ignore[no-redef]
        pass

    class ServiceUnavailable(Exception):  # type: ignore[no-redef]
        pass

try:
    from app.core.neo4j_client import execute_write_query
except ImportError:  # pragma: no cover
    execute_write_query = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Maximum retry attempts with exponential backoff
MAX_RETRIES = 3

# Base delay for exponential backoff in seconds
BASE_BACKOFF_SECONDS = 1.0

# Timeout for upsert operations (60 seconds as per requirement 7.6)
UPSERT_TIMEOUT_SECONDS = 60.0

# Supported relationship types (Requirement 7.4)
SUPPORTED_RELATIONSHIP_TYPES = frozenset([
    "associated_with",
    "travels_with",
    "located_at",
    "owned_by",
    "employed_by",
    "communicates_with",
    "related_to",
])

# Maximum weight for relationship edges (Requirement 7.3)
MAX_RELATIONSHIP_WEIGHT = 10_000

# Maximum source references per relationship edge (Requirement 7.3)
MAX_SOURCE_REFS = 500

# Default staleness threshold in days (Requirement 7.5)
DEFAULT_STALENESS_DAYS = 90

# Minimum/maximum staleness threshold in days (Requirement 7.5)
MIN_STALENESS_DAYS = 1
MAX_STALENESS_DAYS = 365


class KnowledgeGraphBuilder:
    """Manages entity nodes in the Neo4j knowledge graph.

    Responsible for creating and updating Entity nodes based on
    CanonicalEntity records. Implements:
    - MERGE-based upsert for idempotent node creation/updates
    - Input validation rejecting missing/invalid entity_id
    - Retry with exponential backoff (3 attempts) on Neo4j errors
    - Durable queue persistence to PostgreSQL on exhausted retries

    Requirements traced: 7.1, 7.6, 7.7, 7.8
    """

    def __init__(
        self,
        db_session_factory=None,
        neo4j_write_fn=None,
    ):
        """Initialize KnowledgeGraphBuilder.

        Args:
            db_session_factory: Optional async session factory for PostgreSQL
                persistence of failed operations. If None, durable queue
                writes are logged but not persisted.
            neo4j_write_fn: Optional callable for Neo4j write operations.
                Defaults to execute_write_query from neo4j_client.
        """
        self._db_session_factory = db_session_factory
        self._neo4j_write_fn = neo4j_write_fn or execute_write_query

    async def upsert_entity_node(self, entity: Any) -> None:
        """Create or update an entity node in the Neo4j knowledge graph.

        Uses a MERGE Cypher query to create the entity node if it doesn't
        exist or update it if it already exists. The operation must complete
        within 60 seconds of receiving the canonical entity event.

        Args:
            entity: A CanonicalEntity instance (or any object with entity_id,
                entity_type, primary_name, aliases, source_count, created_at,
                updated_at attributes).

        Raises:
            ValueError: If entity_id is missing or invalid.

        Requirements traced: 7.1, 7.6, 7.7, 7.8
        """
        # Validate entity_id (Requirement 7.8)
        if not self._validate_entity_id(entity):
            return

        # Build the Cypher query and parameters
        query, params = self._build_upsert_cypher(entity)

        # Execute with retry logic and timeout (Requirement 7.6, 7.7)
        try:
            await asyncio.wait_for(
                self._execute_with_retry(query, params, entity),
                timeout=UPSERT_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            logger.error(
                "Upsert entity node timed out after %.0f seconds for entity_id=%s",
                UPSERT_TIMEOUT_SECONDS,
                getattr(entity, "entity_id", "unknown"),
            )
            await self._persist_to_durable_queue(query, params, entity, "timeout")

    async def create_relationship(
        self,
        source_entity_id: str,
        target_entity_id: str,
        relationship_type: str,
        confidence: float,
        source_reference: str,
    ) -> None:
        """Create a typed relationship edge between two Entity nodes in Neo4j.

        Creates a new relationship edge with initial weight=1, the specified
        confidence score, a single source reference, and timestamps.

        Args:
            source_entity_id: UUID string of the source entity node.
            target_entity_id: UUID string of the target entity node.
            relationship_type: One of SUPPORTED_RELATIONSHIP_TYPES.
            confidence: Confidence score between 0.0 and 1.0 inclusive.
            source_reference: Identifier of the originating document/record.

        Raises:
            ValueError: If relationship_type is not supported, confidence is
                out of range, or entity IDs are invalid.

        Requirements traced: 7.2, 7.4
        """
        # Validate relationship_type
        if relationship_type not in SUPPORTED_RELATIONSHIP_TYPES:
            logger.error(
                "Rejected relationship creation: unsupported relationship_type=%r. "
                "Supported types: %s",
                relationship_type,
                sorted(SUPPORTED_RELATIONSHIP_TYPES),
            )
            raise ValueError(
                f"Unsupported relationship_type: {relationship_type}. "
                f"Must be one of: {sorted(SUPPORTED_RELATIONSHIP_TYPES)}"
            )

        # Validate confidence
        if not (0.0 <= confidence <= 1.0):
            logger.error(
                "Rejected relationship creation: confidence=%r out of range [0.0, 1.0]",
                confidence,
            )
            raise ValueError(
                f"Confidence must be between 0.0 and 1.0, got: {confidence}"
            )

        # Validate entity IDs
        if not source_entity_id or not self._is_valid_uuid_string(source_entity_id):
            logger.error(
                "Rejected relationship creation: invalid source_entity_id=%r",
                source_entity_id,
            )
            raise ValueError(f"Invalid source_entity_id: {source_entity_id}")

        if not target_entity_id or not self._is_valid_uuid_string(target_entity_id):
            logger.error(
                "Rejected relationship creation: invalid target_entity_id=%r",
                target_entity_id,
            )
            raise ValueError(f"Invalid target_entity_id: {target_entity_id}")

        # Build the relationship type label for Neo4j (uppercase)
        rel_label = relationship_type.upper()
        now_iso = datetime.now(timezone.utc).isoformat()

        query = f"""
            MATCH (source:Entity {{entity_id: $source_entity_id}})
            MATCH (target:Entity {{entity_id: $target_entity_id}})
            CREATE (source)-[r:{rel_label} {{
                weight: 1,
                confidence: $confidence,
                source_refs: [$source_reference],
                created_at: datetime($created_at),
                last_updated: datetime($last_updated),
                stale: false
            }}]->(target)
            RETURN type(r) AS rel_type
        """

        params = {
            "source_entity_id": source_entity_id,
            "target_entity_id": target_entity_id,
            "confidence": confidence,
            "source_reference": source_reference,
            "created_at": now_iso,
            "last_updated": now_iso,
        }

        # Use a dummy entity-like object for error context in retry/durable queue
        context_obj = _RelationshipContext(
            source_entity_id=source_entity_id,
            target_entity_id=target_entity_id,
            relationship_type=relationship_type,
        )

        try:
            await asyncio.wait_for(
                self._execute_with_retry(query, params, context_obj),
                timeout=UPSERT_TIMEOUT_SECONDS,
            )
            logger.info(
                "Created relationship %s from %s to %s",
                relationship_type,
                source_entity_id,
                target_entity_id,
            )
        except asyncio.TimeoutError:
            logger.error(
                "Create relationship timed out: %s -> %s [%s]",
                source_entity_id,
                target_entity_id,
                relationship_type,
            )
            await self._persist_to_durable_queue(query, params, context_obj, "timeout")

    async def reinforce_relationship(
        self,
        source_entity_id: str,
        target_entity_id: str,
        relationship_type: str,
        source_reference: str,
    ) -> None:
        """Reinforce an existing relationship edge with new evidence.

        Increments the weight by 1 (capped at MAX_RELATIONSHIP_WEIGHT=10,000),
        appends the source_reference to source_refs (max MAX_SOURCE_REFS=500
        entries, drops oldest when exceeded), and updates last_updated.

        Args:
            source_entity_id: UUID string of the source entity node.
            target_entity_id: UUID string of the target entity node.
            relationship_type: One of SUPPORTED_RELATIONSHIP_TYPES.
            source_reference: Identifier of the new evidence document/record.

        Raises:
            ValueError: If relationship_type is not supported or entity IDs invalid.

        Requirements traced: 7.3
        """
        # Validate relationship_type
        if relationship_type not in SUPPORTED_RELATIONSHIP_TYPES:
            logger.error(
                "Rejected relationship reinforcement: unsupported relationship_type=%r",
                relationship_type,
            )
            raise ValueError(
                f"Unsupported relationship_type: {relationship_type}. "
                f"Must be one of: {sorted(SUPPORTED_RELATIONSHIP_TYPES)}"
            )

        # Validate entity IDs
        if not source_entity_id or not self._is_valid_uuid_string(source_entity_id):
            raise ValueError(f"Invalid source_entity_id: {source_entity_id}")

        if not target_entity_id or not self._is_valid_uuid_string(target_entity_id):
            raise ValueError(f"Invalid target_entity_id: {target_entity_id}")

        rel_label = relationship_type.upper()
        now_iso = datetime.now(timezone.utc).isoformat()

        # Cypher query to reinforce: increment weight (capped), append source ref
        # (capped, drop oldest), and update last_updated
        query = f"""
            MATCH (source:Entity {{entity_id: $source_entity_id}})
                  -[r:{rel_label}]->
                  (target:Entity {{entity_id: $target_entity_id}})
            SET r.weight = CASE
                WHEN r.weight < $max_weight THEN r.weight + 1
                ELSE $max_weight
            END,
            r.source_refs = CASE
                WHEN size(r.source_refs) < $max_refs
                    THEN r.source_refs + $source_reference
                ELSE tail(r.source_refs) + $source_reference
            END,
            r.last_updated = datetime($last_updated)
            RETURN r.weight AS weight
        """

        params = {
            "source_entity_id": source_entity_id,
            "target_entity_id": target_entity_id,
            "source_reference": source_reference,
            "max_weight": MAX_RELATIONSHIP_WEIGHT,
            "max_refs": MAX_SOURCE_REFS,
            "last_updated": now_iso,
        }

        context_obj = _RelationshipContext(
            source_entity_id=source_entity_id,
            target_entity_id=target_entity_id,
            relationship_type=relationship_type,
        )

        try:
            await asyncio.wait_for(
                self._execute_with_retry(query, params, context_obj),
                timeout=UPSERT_TIMEOUT_SECONDS,
            )
            logger.info(
                "Reinforced relationship %s from %s to %s",
                relationship_type,
                source_entity_id,
                target_entity_id,
            )
        except asyncio.TimeoutError:
            logger.error(
                "Reinforce relationship timed out: %s -> %s [%s]",
                source_entity_id,
                target_entity_id,
                relationship_type,
            )
            await self._persist_to_durable_queue(query, params, context_obj, "timeout")

    async def mark_stale(self, staleness_threshold_days: int = DEFAULT_STALENESS_DAYS) -> int:
        """Mark nodes and edges as stale if not updated within the threshold.

        Finds all entity nodes and relationship edges where last_updated is
        older than the configured staleness threshold and sets stale=true.

        Args:
            staleness_threshold_days: Number of days after which items are
                considered stale. Must be between MIN_STALENESS_DAYS (1) and
                MAX_STALENESS_DAYS (365). Defaults to DEFAULT_STALENESS_DAYS (90).

        Returns:
            Total count of items (nodes + edges) marked as stale.

        Raises:
            ValueError: If staleness_threshold_days is outside valid range.

        Requirements traced: 7.5
        """
        # Validate threshold
        if not (MIN_STALENESS_DAYS <= staleness_threshold_days <= MAX_STALENESS_DAYS):
            raise ValueError(
                f"staleness_threshold_days must be between {MIN_STALENESS_DAYS} and "
                f"{MAX_STALENESS_DAYS}, got: {staleness_threshold_days}"
            )

        now_iso = datetime.now(timezone.utc).isoformat()

        # Mark stale entity nodes
        node_query = """
            MATCH (e:Entity)
            WHERE e.stale = false
              AND e.last_updated < datetime() - duration({days: $threshold_days})
            SET e.stale = true, e.staleness_marked_at = datetime($now)
            RETURN count(e) AS stale_count
        """

        # Mark stale relationship edges (all supported types)
        edge_query = """
            MATCH ()-[r]->()
            WHERE r.stale = false
              AND r.last_updated < datetime() - duration({days: $threshold_days})
            SET r.stale = true, r.staleness_marked_at = datetime($now)
            RETURN count(r) AS stale_count
        """

        node_params = {
            "threshold_days": staleness_threshold_days,
            "now": now_iso,
        }

        edge_params = {
            "threshold_days": staleness_threshold_days,
            "now": now_iso,
        }

        total_stale = 0

        # Execute node staleness marking
        try:
            node_result = await self._neo4j_write_fn(node_query, node_params)
            if node_result and len(node_result) > 0:
                stale_nodes = node_result[0].get("stale_count", 0)
                total_stale += stale_nodes
                logger.info("Marked %d entity nodes as stale", stale_nodes)
        except (Neo4jError, ServiceUnavailable, OSError) as e:
            logger.error("Failed to mark stale nodes: %s", e)

        # Execute edge staleness marking
        try:
            edge_result = await self._neo4j_write_fn(edge_query, edge_params)
            if edge_result and len(edge_result) > 0:
                stale_edges = edge_result[0].get("stale_count", 0)
                total_stale += stale_edges
                logger.info("Marked %d relationship edges as stale", stale_edges)
        except (Neo4jError, ServiceUnavailable, OSError) as e:
            logger.error("Failed to mark stale edges: %s", e)

        logger.info(
            "Staleness marking complete: %d total items marked stale "
            "(threshold: %d days)",
            total_stale,
            staleness_threshold_days,
        )
        return total_stale

    @staticmethod
    def _is_valid_uuid_string(value: str) -> bool:
        """Check if a string is a valid UUID format.

        Args:
            value: The string to validate.

        Returns:
            True if valid UUID, False otherwise.
        """
        try:
            uuid.UUID(value)
            return True
        except (ValueError, AttributeError):
            return False

    def _validate_entity_id(self, entity: Any) -> bool:
        """Validate that the entity has a non-empty, valid entity_id.

        Args:
            entity: The entity object to validate.

        Returns:
            True if valid, False if invalid (logs error and rejects).

        Requirements traced: 7.8
        """
        entity_id = getattr(entity, "entity_id", None)

        if entity_id is None:
            logger.error(
                "Rejected entity event: missing entity_id. Payload: %s",
                _safe_entity_repr(entity),
            )
            return False

        # Validate UUID format
        try:
            if isinstance(entity_id, uuid.UUID):
                # Already a UUID object, valid
                pass
            elif isinstance(entity_id, str):
                uuid.UUID(entity_id)
            else:
                raise ValueError(f"Invalid entity_id type: {type(entity_id)}")
        except (ValueError, AttributeError) as e:
            logger.error(
                "Rejected entity event: invalid entity_id=%r. Error: %s. Payload: %s",
                entity_id,
                e,
                _safe_entity_repr(entity),
            )
            return False

        return True

    @staticmethod
    def _build_upsert_cypher(entity: Any) -> tuple[str, dict]:
        """Build the MERGE Cypher query and parameters for upserting an entity node.

        The MERGE pattern matches on entity_id (which has a uniqueness constraint).
        ON CREATE sets initial properties; ON MATCH updates mutable properties.

        Args:
            entity: A CanonicalEntity instance with standard attributes.

        Returns:
            A tuple of (cypher_query_string, parameters_dict).
        """
        entity_id = str(entity.entity_id)
        entity_type = getattr(entity, "entity_type", "Unknown")
        primary_name = getattr(entity, "primary_name", "")
        aliases = getattr(entity, "aliases", None) or []
        source_count = getattr(entity, "source_count", 1) or 1

        # Get threat_score from entity if available, default to 0
        threat_score = getattr(entity, "threat_score", 0) or 0

        # Timestamps
        created_at = getattr(entity, "created_at", None)
        if created_at is None:
            created_at = datetime.now(timezone.utc)
        if isinstance(created_at, datetime):
            created_at_iso = created_at.isoformat()
        else:
            created_at_iso = str(created_at)

        updated_at = getattr(entity, "updated_at", None)
        if updated_at is None:
            updated_at = datetime.now(timezone.utc)
        if isinstance(updated_at, datetime):
            updated_at_iso = updated_at.isoformat()
        else:
            updated_at_iso = str(updated_at)

        query = """
            MERGE (e:Entity {entity_id: $entity_id})
            ON CREATE SET
                e.entity_type = $entity_type,
                e.primary_name = $primary_name,
                e.aliases = $aliases,
                e.threat_score = $threat_score,
                e.source_count = $source_count,
                e.created_at = datetime($created_at),
                e.last_updated = datetime($last_updated),
                e.stale = false
            ON MATCH SET
                e.entity_type = $entity_type,
                e.primary_name = $primary_name,
                e.aliases = $aliases,
                e.threat_score = $threat_score,
                e.source_count = $source_count,
                e.last_updated = datetime($last_updated),
                e.stale = false
            RETURN e.entity_id AS entity_id
        """

        params = {
            "entity_id": entity_id,
            "entity_type": entity_type,
            "primary_name": primary_name,
            "aliases": aliases,
            "threat_score": threat_score,
            "source_count": source_count,
            "created_at": created_at_iso,
            "last_updated": updated_at_iso,
        }

        return query, params

    async def _execute_with_retry(
        self,
        query: str,
        params: dict,
        entity: Any,
    ) -> list[dict]:
        """Execute a Neo4j write query with exponential backoff retry.

        Retries up to MAX_RETRIES times on Neo4j errors with exponential
        backoff. On exhaustion, persists the operation to the durable queue.

        Args:
            query: The Cypher query string.
            params: Query parameters dict.
            entity: The original entity (for error context/durable queue).

        Returns:
            The query result records.

        Requirements traced: 7.7
        """
        last_error: Exception | None = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                result = await self._neo4j_write_fn(query, params)
                logger.info(
                    "Successfully upserted entity node entity_id=%s (attempt %d/%d)",
                    params.get("entity_id"),
                    attempt,
                    MAX_RETRIES,
                )
                return result
            except (Neo4jError, ServiceUnavailable, OSError) as e:
                last_error = e
                if attempt < MAX_RETRIES:
                    backoff = BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
                    logger.warning(
                        "Neo4j write failed for entity_id=%s (attempt %d/%d). "
                        "Retrying in %.1fs. Error: %s",
                        params.get("entity_id"),
                        attempt,
                        MAX_RETRIES,
                        backoff,
                        e,
                    )
                    await asyncio.sleep(backoff)
                else:
                    logger.error(
                        "Neo4j write failed for entity_id=%s after %d attempts. "
                        "Persisting to durable queue. Error: %s",
                        params.get("entity_id"),
                        MAX_RETRIES,
                        e,
                    )

        # All retries exhausted — persist to durable queue
        await self._persist_to_durable_queue(
            query, params, entity, str(last_error)
        )
        return []

    async def _persist_to_durable_queue(
        self,
        query: str,
        params: dict,
        entity: Any,
        error_reason: str,
    ) -> None:
        """Persist a failed operation to the durable queue for later replay.

        Writes the failed operation to a PostgreSQL table (pending_graph_operations)
        so it can be replayed when Neo4j becomes available.

        Args:
            query: The Cypher query that failed.
            params: The query parameters.
            entity: The original entity for context.
            error_reason: Description of why the operation failed.

        Requirements traced: 7.7
        """
        entity_id = str(getattr(entity, "entity_id", "unknown"))

        if self._db_session_factory is None:
            logger.error(
                "Cannot persist to durable queue (no db_session_factory configured). "
                "Failed operation for entity_id=%s lost. Reason: %s",
                entity_id,
                error_reason,
            )
            return

        try:
            from sqlalchemy import text as sa_text

            async with self._db_session_factory() as session:
                insert_query = sa_text("""
                    INSERT INTO pending_graph_operations
                        (operation_id, entity_id, operation_type, cypher_query,
                         parameters, error_reason, created_at)
                    VALUES
                        (:operation_id, :entity_id, :operation_type, :cypher_query,
                         :parameters, :error_reason, :created_at)
                """)
                import json

                await session.execute(
                    insert_query,
                    {
                        "operation_id": str(uuid.uuid4()),
                        "entity_id": entity_id,
                        "operation_type": "upsert_entity_node",
                        "cypher_query": query,
                        "parameters": json.dumps(params, default=str),
                        "error_reason": error_reason,
                        "created_at": datetime.now(timezone.utc),
                    },
                )
                await session.commit()

            logger.info(
                "Persisted failed operation to durable queue for entity_id=%s",
                entity_id,
            )
        except Exception as e:
            logger.error(
                "Failed to persist to durable queue for entity_id=%s. "
                "Operation data may be lost. Error: %s",
                entity_id,
                e,
            )


def _safe_entity_repr(entity: Any) -> str:
    """Create a safe string representation of an entity for logging.

    Avoids logging sensitive or overly verbose data.
    """
    try:
        entity_id = getattr(entity, "entity_id", None)
        entity_type = getattr(entity, "entity_type", None)
        primary_name = getattr(entity, "primary_name", None)
        return (
            f"entity_id={entity_id}, "
            f"entity_type={entity_type}, "
            f"primary_name={primary_name}"
        )
    except Exception:
        return repr(entity)[:200]


class _RelationshipContext:
    """Context object for relationship operations used in error reporting.

    Provides entity_id and other attributes needed by the retry/durable queue
    logic when processing relationship operations.
    """

    def __init__(
        self,
        source_entity_id: str,
        target_entity_id: str,
        relationship_type: str,
    ):
        # Use source_entity_id as the primary entity_id for durable queue
        self.entity_id = source_entity_id
        self.source_entity_id = source_entity_id
        self.target_entity_id = target_entity_id
        self.relationship_type = relationship_type
        self.entity_type = "Relationship"
        self.primary_name = f"{relationship_type}: {source_entity_id} -> {target_entity_id}"
