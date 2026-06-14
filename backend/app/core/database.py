"""PostgreSQL async database connection utilities.

Provides async SQLAlchemy engine creation, session factory, and FastAPI
dependency injection for database sessions. Uses asyncpg as the underlying
PostgreSQL driver with connection pool configuration tuned for production workloads.
"""

import logging
from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import settings

logger = logging.getLogger(__name__)

# Module-level engine and session factory managed by startup/shutdown lifecycle
_engine: AsyncEngine | None = None
_async_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    """Get the current async SQLAlchemy engine instance.

    Returns:
        AsyncEngine: The active database engine.

    Raises:
        RuntimeError: If the engine has not been initialized via startup_db().
    """
    if _engine is None:
        raise RuntimeError(
            "Database engine is not initialized. "
            "Call startup_db() during application startup."
        )
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Get the async session factory.

    Returns:
        async_sessionmaker[AsyncSession]: The configured session factory.

    Raises:
        RuntimeError: If the session factory has not been initialized.
    """
    if _async_session_factory is None:
        raise RuntimeError(
            "Database session factory is not initialized. "
            "Call startup_db() during application startup."
        )
    return _async_session_factory


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that provides an async database session.

    Yields an AsyncSession scoped to a single request. The session is
    automatically closed after the request completes, regardless of
    whether the request succeeded or raised an exception.

    Yields:
        AsyncSession: A database session for the current request.

    Example:
        @app.get("/items")
        async def list_items(db: AsyncSession = Depends(get_db)):
            result = await db.execute(select(Item))
            return result.scalars().all()
    """
    session_factory = get_session_factory()
    async with session_factory() as session:
        try:
            yield session
        finally:
            await session.close()


async def startup_db() -> None:
    """Initialize the async SQLAlchemy engine and session factory.

    Creates the engine with connection pool settings optimized for a
    production workload:
      - pool_size=20: Maintain 20 persistent connections in the pool
      - max_overflow=10: Allow up to 10 additional connections under peak load
      - pool_pre_ping=True: Verify connections are alive before use

    This is the main entry point for FastAPI lifespan startup.
    """
    global _engine, _async_session_factory

    logger.info("Initializing PostgreSQL async engine: %s", settings.database_url)

    _engine = create_async_engine(
        settings.database_url,
        pool_size=20,
        max_overflow=10,
        pool_pre_ping=True,
        echo=settings.debug,
    )

    _async_session_factory = async_sessionmaker(
        bind=_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    logger.info("PostgreSQL async engine and session factory initialized")


async def shutdown_db() -> None:
    """Dispose of the async SQLAlchemy engine and release all pooled connections.

    Should be called during application shutdown to cleanly release resources.
    """
    global _engine, _async_session_factory

    if _engine is not None:
        logger.info("Disposing PostgreSQL async engine")
        await _engine.dispose()
        _engine = None
        _async_session_factory = None
        logger.info("PostgreSQL async engine disposed")
