"""Neo4j database setup and lifecycle management.

Provides async Neo4j driver initialization, connection pool configuration,
schema setup (constraints and indexes), and health check utilities for
use with FastAPI's lifespan.
"""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from neo4j import AsyncDriver, AsyncGraphDatabase, AsyncSession
from neo4j.exceptions import (
    AuthError,
    Neo4jError,
    ServiceUnavailable,
)

from app.core.config import settings

logger = logging.getLogger(__name__)

# Module-level driver instance managed by startup/shutdown lifecycle
_driver: AsyncDriver | None = None


async def init_neo4j_driver() -> AsyncDriver:
    """Initialize the Neo4j async driver with connection pool configuration.

    Creates an async driver instance configured with connection pool settings
    appropriate for a production workload. The driver manages a pool of
    connections to Neo4j and handles reconnection automatically.

    Returns:
        AsyncDriver: The initialized Neo4j async driver.

    Raises:
        ServiceUnavailable: If Neo4j is unreachable during initialization.
        AuthError: If authentication credentials are invalid.
    """
    global _driver

    if _driver is not None:
        return _driver

    logger.info("Initializing Neo4j driver: %s", settings.neo4j_uri)

    try:
        driver = AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_username, settings.neo4j_password),
            max_connection_pool_size=50,
            connection_acquisition_timeout=30.0,
            connection_timeout=10.0,
            max_transaction_retry_time=30.0,
        )

        # Verify connectivity on startup
        await driver.verify_connectivity()
        logger.info("Neo4j driver initialized successfully")

        _driver = driver
        return driver

    except ServiceUnavailable as e:
        logger.error("Neo4j is unreachable at %s: %s", settings.neo4j_uri, e)
        raise
    except AuthError as e:
        logger.error("Neo4j authentication failed: %s", e)
        raise
    except Neo4jError as e:
        logger.error("Neo4j initialization error: %s", e)
        raise


async def close_neo4j_driver() -> None:
    """Close the Neo4j driver and release all pooled connections.

    Should be called during application shutdown to cleanly release resources.
    """
    global _driver

    if _driver is not None:
        logger.info("Closing Neo4j driver")
        await _driver.close()
        _driver = None
        logger.info("Neo4j driver closed successfully")


def get_driver() -> AsyncDriver:
    """Get the current Neo4j driver instance.

    Returns:
        AsyncDriver: The active Neo4j driver.

    Raises:
        RuntimeError: If the driver has not been initialized.
    """
    if _driver is None:
        raise RuntimeError(
            "Neo4j driver is not initialized. "
            "Call init_neo4j_driver() during application startup."
        )
    return _driver


@asynccontextmanager
async def get_neo4j_session() -> AsyncGenerator[AsyncSession, None]:
    """Provide an async Neo4j session as a context manager.

    Yields:
        AsyncSession: An active Neo4j session scoped to the configured database.

    Raises:
        RuntimeError: If the driver has not been initialized.
    """
    driver = get_driver()
    session = driver.session(database=settings.neo4j_database)
    try:
        yield session
    finally:
        await session.close()


async def setup_neo4j_schema() -> None:
    """Create uniqueness constraints and indexes on the Neo4j Entity nodes.

    This function is idempotent — running it multiple times will not cause errors
    because it uses IF NOT EXISTS clauses. It creates:
      - A uniqueness constraint on Entity.entity_id
      - An index on Entity.entity_type
      - An index on Entity.threat_score

    Should be called during application startup after the driver is initialized.
    """
    driver = get_driver()

    constraints_and_indexes = [
        # Uniqueness constraint on entity_id (also implicitly creates an index)
        (
            "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE"
        ),
        # Index on entity_type for type-based lookups
        (
            "CREATE INDEX entity_type_idx IF NOT EXISTS "
            "FOR (e:Entity) ON (e.entity_type)"
        ),
        # Index on threat_score for threshold queries and sorting
        (
            "CREATE INDEX entity_threat_idx IF NOT EXISTS "
            "FOR (e:Entity) ON (e.threat_score)"
        ),
    ]

    async with driver.session(database=settings.neo4j_database) as session:
        for statement in constraints_and_indexes:
            try:
                await session.run(statement)
                logger.info("Neo4j schema statement executed: %s", statement)
            except Neo4jError as e:
                logger.error(
                    "Failed to execute Neo4j schema statement: %s — %s",
                    statement,
                    e,
                )
                raise

    logger.info("Neo4j schema setup completed successfully")


async def neo4j_health_check() -> dict:
    """Check Neo4j connectivity and return health status.

    Executes a lightweight query to verify the database is responsive.

    Returns:
        dict: Health status with keys:
            - status: "healthy" or "unhealthy"
            - message: Human-readable description
            - details: Additional info (server address, database name)
    """
    if _driver is None:
        return {
            "status": "unhealthy",
            "message": "Neo4j driver is not initialized",
            "details": {"uri": settings.neo4j_uri, "database": settings.neo4j_database},
        }

    try:
        async with _driver.session(database=settings.neo4j_database) as session:
            result = await session.run("RETURN 1 AS ping")
            record = await result.single()
            if record and record["ping"] == 1:
                return {
                    "status": "healthy",
                    "message": "Neo4j is reachable and responsive",
                    "details": {
                        "uri": settings.neo4j_uri,
                        "database": settings.neo4j_database,
                    },
                }
            else:
                return {
                    "status": "unhealthy",
                    "message": "Neo4j returned unexpected result",
                    "details": {"uri": settings.neo4j_uri, "database": settings.neo4j_database},
                }
    except ServiceUnavailable as e:
        return {
            "status": "unhealthy",
            "message": f"Neo4j is unreachable: {e}",
            "details": {"uri": settings.neo4j_uri, "database": settings.neo4j_database},
        }
    except Neo4jError as e:
        return {
            "status": "unhealthy",
            "message": f"Neo4j error: {e}",
            "details": {"uri": settings.neo4j_uri, "database": settings.neo4j_database},
        }


async def startup_neo4j() -> None:
    """Initialize Neo4j driver and set up schema during application startup.

    This is the main entry point for FastAPI lifespan startup.
    It initializes the driver and ensures the schema (constraints/indexes) exists.
    If Neo4j is unavailable, it logs the error but does not prevent
    the application from starting (degraded mode).
    """
    try:
        await init_neo4j_driver()
        await setup_neo4j_schema()
        logger.info("Neo4j startup complete — driver and schema ready")
    except (ServiceUnavailable, AuthError, Neo4jError) as e:
        logger.warning(
            "Neo4j is unavailable during startup — "
            "application will start in degraded mode. Error: %s",
            e,
        )


async def shutdown_neo4j() -> None:
    """Shut down Neo4j driver during application shutdown.

    This is the main entry point for FastAPI lifespan shutdown.
    """
    await close_neo4j_driver()
