"""Neo4j async client utilities and FastAPI dependency injection.

Provides a thin wrapper around neo4j_setup.py for convenient imports and
a FastAPI dependency that yields Neo4j sessions. This module serves as the
primary import point for application code that needs Neo4j access.
"""

import logging
from collections.abc import AsyncGenerator

from neo4j import AsyncSession

from app.core.neo4j_setup import (
    close_neo4j_driver,
    get_driver,
    get_neo4j_session,
    init_neo4j_driver,
    neo4j_health_check,
    setup_neo4j_schema,
    shutdown_neo4j,
    startup_neo4j,
)

logger = logging.getLogger(__name__)

# Re-export lifecycle and utility functions for convenient single-module imports
__all__ = [
    "get_driver",
    "get_neo4j",
    "get_neo4j_session",
    "init_neo4j_driver",
    "close_neo4j_driver",
    "setup_neo4j_schema",
    "neo4j_health_check",
    "startup_neo4j",
    "shutdown_neo4j",
    "execute_read_query",
    "execute_write_query",
]


async def get_neo4j() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that provides an async Neo4j session.

    Yields an AsyncSession scoped to a single request. The session is
    automatically closed after the request completes.

    Yields:
        AsyncSession: A Neo4j session for the current request.

    Example:
        @app.get("/graph/nodes")
        async def list_nodes(neo4j: AsyncSession = Depends(get_neo4j)):
            result = await neo4j.run("MATCH (n:Entity) RETURN n LIMIT 10")
            records = await result.data()
            return records
    """
    async with get_neo4j_session() as session:
        yield session


async def execute_read_query(
    query: str,
    parameters: dict | None = None,
) -> list[dict]:
    """Execute a read-only Cypher query and return all results as dictionaries.

    A convenience helper for common read operations that don't need
    full session management control.

    Args:
        query: The Cypher query string to execute.
        parameters: Optional dictionary of query parameters.

    Returns:
        list[dict]: List of result records as dictionaries.

    Raises:
        RuntimeError: If the Neo4j driver is not initialized.
    """
    async with get_neo4j_session() as session:
        result = await session.run(query, parameters or {})
        records = await result.data()
        return records


async def execute_write_query(
    query: str,
    parameters: dict | None = None,
) -> list[dict]:
    """Execute a write Cypher query and return all results as dictionaries.

    A convenience helper for common write operations. Uses an explicit
    write transaction for proper routing in Neo4j cluster deployments.

    Args:
        query: The Cypher query string to execute.
        parameters: Optional dictionary of query parameters.

    Returns:
        list[dict]: List of result records as dictionaries.

    Raises:
        RuntimeError: If the Neo4j driver is not initialized.
    """

    async def _write_tx(tx, q, params):
        result = await tx.run(q, params)
        return await result.data()

    async with get_neo4j_session() as session:
        records = await session.execute_write(
            lambda tx: _write_tx(tx, query, parameters or {})
        )
        return records
