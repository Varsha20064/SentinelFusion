"""Redis async connection utilities.

Provides Redis connection pool initialization, FastAPI dependency injection,
and health check utilities. Used for both Celery task broker communication
and application-level caching.
"""

import logging
from collections.abc import AsyncGenerator

import redis.asyncio as aioredis

from app.core.config import settings

logger = logging.getLogger(__name__)

# Module-level Redis client managed by startup/shutdown lifecycle
_redis_client: aioredis.Redis | None = None


def get_redis_client() -> aioredis.Redis:
    """Get the current Redis client instance.

    Returns:
        aioredis.Redis: The active Redis client.

    Raises:
        RuntimeError: If the Redis client has not been initialized via startup_redis().
    """
    if _redis_client is None:
        raise RuntimeError(
            "Redis client is not initialized. "
            "Call startup_redis() during application startup."
        )
    return _redis_client


async def get_redis() -> AsyncGenerator[aioredis.Redis, None]:
    """FastAPI dependency that provides the async Redis client.

    Yields the shared Redis client instance. The client uses a connection
    pool internally, so it is safe to share across requests.

    Yields:
        aioredis.Redis: The shared Redis client.

    Example:
        @app.get("/cache/{key}")
        async def get_cached(key: str, redis: aioredis.Redis = Depends(get_redis)):
            value = await redis.get(key)
            return {"key": key, "value": value}
    """
    client = get_redis_client()
    yield client


async def redis_health_check() -> dict:
    """Check Redis connectivity and return health status.

    Executes a PING command to verify the Redis server is responsive.

    Returns:
        dict: Health status with keys:
            - status: "healthy" or "unhealthy"
            - message: Human-readable description
            - details: Additional info (Redis URL)
    """
    if _redis_client is None:
        return {
            "status": "unhealthy",
            "message": "Redis client is not initialized",
            "details": {"url": settings.redis_url},
        }

    try:
        pong = await _redis_client.ping()
        if pong:
            return {
                "status": "healthy",
                "message": "Redis is reachable and responsive",
                "details": {"url": settings.redis_url},
            }
        else:
            return {
                "status": "unhealthy",
                "message": "Redis PING returned unexpected result",
                "details": {"url": settings.redis_url},
            }
    except (aioredis.ConnectionError, aioredis.TimeoutError) as e:
        return {
            "status": "unhealthy",
            "message": f"Redis is unreachable: {e}",
            "details": {"url": settings.redis_url},
        }
    except aioredis.RedisError as e:
        return {
            "status": "unhealthy",
            "message": f"Redis error: {e}",
            "details": {"url": settings.redis_url},
        }


async def startup_redis() -> None:
    """Initialize the async Redis client with connection pool.

    Creates a Redis client with a connection pool configured for production:
      - max_connections=50: Maximum connections in the pool
      - decode_responses=True: Automatically decode bytes to strings

    This is the main entry point for FastAPI lifespan startup.
    If Redis is unavailable, it logs a warning but does not prevent
    the application from starting (degraded mode).
    """
    global _redis_client

    logger.info("Initializing Redis client: %s", settings.redis_url)

    try:
        _redis_client = aioredis.from_url(
            settings.redis_url,
            max_connections=50,
            decode_responses=True,
            socket_connect_timeout=5.0,
            socket_timeout=5.0,
            retry_on_timeout=True,
        )

        # Verify connectivity on startup
        await _redis_client.ping()
        logger.info("Redis client initialized and connected successfully")

    except (aioredis.ConnectionError, aioredis.TimeoutError) as e:
        logger.warning(
            "Redis is unavailable during startup — "
            "application will start in degraded mode. Error: %s",
            e,
        )
        _redis_client = None
    except aioredis.RedisError as e:
        logger.warning(
            "Redis initialization error — "
            "application will start in degraded mode. Error: %s",
            e,
        )
        _redis_client = None


async def shutdown_redis() -> None:
    """Close the Redis client and release all pooled connections.

    Should be called during application shutdown to cleanly release resources.
    """
    global _redis_client

    if _redis_client is not None:
        logger.info("Closing Redis client")
        await _redis_client.aclose()
        _redis_client = None
        logger.info("Redis client closed successfully")
