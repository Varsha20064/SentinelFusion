"""Unit tests for Neo4j setup module.

Tests cover driver initialization logic, schema setup, health check,
and lifecycle management without requiring a live Neo4j instance.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core import neo4j_setup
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


@pytest.fixture(autouse=True)
def reset_driver():
    """Reset the module-level driver before and after each test."""
    neo4j_setup._driver = None
    yield
    neo4j_setup._driver = None


class TestInitNeo4jDriver:
    """Tests for init_neo4j_driver function."""

    @pytest.mark.asyncio
    async def test_initializes_driver_successfully(self):
        """Test that the driver is created and connectivity verified."""
        mock_driver = AsyncMock()
        mock_driver.verify_connectivity = AsyncMock()

        with patch(
            "app.core.neo4j_setup.AsyncGraphDatabase.driver",
            return_value=mock_driver,
        ) as mock_factory:
            driver = await init_neo4j_driver()

            mock_factory.assert_called_once()
            mock_driver.verify_connectivity.assert_awaited_once()
            assert driver is mock_driver
            assert neo4j_setup._driver is mock_driver

    @pytest.mark.asyncio
    async def test_returns_existing_driver_if_already_initialized(self):
        """Test that calling init twice returns the same driver."""
        mock_driver = AsyncMock()
        neo4j_setup._driver = mock_driver

        result = await init_neo4j_driver()
        assert result is mock_driver

    @pytest.mark.asyncio
    async def test_raises_on_service_unavailable(self):
        """Test that ServiceUnavailable is raised when Neo4j is unreachable."""
        from neo4j.exceptions import ServiceUnavailable

        mock_driver = AsyncMock()
        mock_driver.verify_connectivity = AsyncMock(
            side_effect=ServiceUnavailable("Connection refused")
        )

        with patch(
            "app.core.neo4j_setup.AsyncGraphDatabase.driver",
            return_value=mock_driver,
        ):
            with pytest.raises(ServiceUnavailable):
                await init_neo4j_driver()

    @pytest.mark.asyncio
    async def test_raises_on_auth_error(self):
        """Test that AuthError is raised when credentials are wrong."""
        from neo4j.exceptions import AuthError

        mock_driver = AsyncMock()
        mock_driver.verify_connectivity = AsyncMock(
            side_effect=AuthError("Invalid credentials")
        )

        with patch(
            "app.core.neo4j_setup.AsyncGraphDatabase.driver",
            return_value=mock_driver,
        ):
            with pytest.raises(AuthError):
                await init_neo4j_driver()

    @pytest.mark.asyncio
    async def test_pool_configuration_is_set(self):
        """Test that connection pool params are passed to driver factory."""
        mock_driver = AsyncMock()
        mock_driver.verify_connectivity = AsyncMock()

        with patch(
            "app.core.neo4j_setup.AsyncGraphDatabase.driver",
            return_value=mock_driver,
        ) as mock_factory:
            await init_neo4j_driver()

            call_kwargs = mock_factory.call_args[1]
            assert call_kwargs["max_connection_pool_size"] == 50
            assert call_kwargs["connection_acquisition_timeout"] == 30.0
            assert call_kwargs["connection_timeout"] == 10.0
            assert call_kwargs["max_transaction_retry_time"] == 30.0


class TestCloseNeo4jDriver:
    """Tests for close_neo4j_driver function."""

    @pytest.mark.asyncio
    async def test_closes_driver_and_resets_to_none(self):
        """Test that the driver is closed and module state is reset."""
        mock_driver = AsyncMock()
        neo4j_setup._driver = mock_driver

        await close_neo4j_driver()

        mock_driver.close.assert_awaited_once()
        assert neo4j_setup._driver is None

    @pytest.mark.asyncio
    async def test_no_op_when_driver_is_none(self):
        """Test that closing when no driver is a no-op."""
        await close_neo4j_driver()
        assert neo4j_setup._driver is None


class TestGetDriver:
    """Tests for get_driver function."""

    def test_returns_driver_when_initialized(self):
        """Test that get_driver returns the driver when set."""
        mock_driver = MagicMock()
        neo4j_setup._driver = mock_driver

        result = get_driver()
        assert result is mock_driver

    def test_raises_runtime_error_when_not_initialized(self):
        """Test that get_driver raises RuntimeError when driver is None."""
        with pytest.raises(RuntimeError, match="Neo4j driver is not initialized"):
            get_driver()


class TestGetNeo4jSession:
    """Tests for get_neo4j_session context manager."""

    @pytest.mark.asyncio
    async def test_yields_session_and_closes_it(self):
        """Test that a session is yielded and closed after use."""
        mock_session = AsyncMock()
        mock_driver = MagicMock()
        mock_driver.session.return_value = mock_session
        neo4j_setup._driver = mock_driver

        async with get_neo4j_session() as session:
            assert session is mock_session

        mock_session.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_raises_when_driver_not_initialized(self):
        """Test that RuntimeError is raised if driver is None."""
        with pytest.raises(RuntimeError):
            async with get_neo4j_session():
                pass


class TestSetupNeo4jSchema:
    """Tests for setup_neo4j_schema function."""

    @pytest.mark.asyncio
    async def test_executes_all_schema_statements(self):
        """Test that all constraints and indexes are created."""
        mock_session = AsyncMock()
        mock_session.run = AsyncMock()

        mock_driver = MagicMock()
        mock_driver.session.return_value.__aenter__ = AsyncMock(return_value=mock_session)
        mock_driver.session.return_value.__aexit__ = AsyncMock(return_value=False)
        neo4j_setup._driver = mock_driver

        await setup_neo4j_schema()

        # Should execute exactly 3 statements: 1 constraint + 2 indexes
        assert mock_session.run.await_count == 3

        # Verify the actual Cypher statements
        calls = [call.args[0] for call in mock_session.run.await_args_list]
        assert any("entity_id_unique" in c and "IS UNIQUE" in c for c in calls)
        assert any("entity_type_idx" in c for c in calls)
        assert any("entity_threat_idx" in c for c in calls)

    @pytest.mark.asyncio
    async def test_raises_on_neo4j_error(self):
        """Test that Neo4jError propagates from schema setup."""
        from neo4j.exceptions import Neo4jError

        mock_session = AsyncMock()
        mock_session.run = AsyncMock(side_effect=Neo4jError("Schema error"))

        mock_driver = MagicMock()
        mock_driver.session.return_value.__aenter__ = AsyncMock(return_value=mock_session)
        mock_driver.session.return_value.__aexit__ = AsyncMock(return_value=False)
        neo4j_setup._driver = mock_driver

        with pytest.raises(Neo4jError):
            await setup_neo4j_schema()


class TestNeo4jHealthCheck:
    """Tests for neo4j_health_check function."""

    @pytest.mark.asyncio
    async def test_returns_unhealthy_when_driver_not_initialized(self):
        """Test health check when driver is None."""
        result = await neo4j_health_check()

        assert result["status"] == "unhealthy"
        assert "not initialized" in result["message"]

    @pytest.mark.asyncio
    async def test_returns_healthy_on_success(self):
        """Test health check returns healthy when ping succeeds."""
        mock_record = {"ping": 1}
        mock_result = AsyncMock()
        mock_result.single = AsyncMock(return_value=mock_record)

        mock_session = AsyncMock()
        mock_session.run = AsyncMock(return_value=mock_result)

        mock_driver = MagicMock()
        mock_driver.session.return_value.__aenter__ = AsyncMock(return_value=mock_session)
        mock_driver.session.return_value.__aexit__ = AsyncMock(return_value=False)
        neo4j_setup._driver = mock_driver

        result = await neo4j_health_check()

        assert result["status"] == "healthy"
        assert "reachable" in result["message"]

    @pytest.mark.asyncio
    async def test_returns_unhealthy_on_service_unavailable(self):
        """Test health check returns unhealthy when Neo4j is unreachable."""
        from neo4j.exceptions import ServiceUnavailable

        mock_session = AsyncMock()
        mock_session.run = AsyncMock(side_effect=ServiceUnavailable("timeout"))

        mock_driver = MagicMock()
        mock_driver.session.return_value.__aenter__ = AsyncMock(return_value=mock_session)
        mock_driver.session.return_value.__aexit__ = AsyncMock(return_value=False)
        neo4j_setup._driver = mock_driver

        result = await neo4j_health_check()

        assert result["status"] == "unhealthy"
        assert "unreachable" in result["message"]


class TestStartupShutdown:
    """Tests for startup_neo4j and shutdown_neo4j lifecycle functions."""

    @pytest.mark.asyncio
    async def test_startup_initializes_driver_and_schema(self):
        """Test that startup calls init and schema setup."""
        with patch(
            "app.core.neo4j_setup.init_neo4j_driver", new_callable=AsyncMock
        ) as mock_init, patch(
            "app.core.neo4j_setup.setup_neo4j_schema", new_callable=AsyncMock
        ) as mock_schema:
            await startup_neo4j()

            mock_init.assert_awaited_once()
            mock_schema.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_startup_handles_unavailable_gracefully(self):
        """Test that startup does not raise when Neo4j is unavailable."""
        from neo4j.exceptions import ServiceUnavailable

        with patch(
            "app.core.neo4j_setup.init_neo4j_driver",
            new_callable=AsyncMock,
            side_effect=ServiceUnavailable("Connection refused"),
        ):
            # Should not raise — logs warning and continues in degraded mode
            await startup_neo4j()

    @pytest.mark.asyncio
    async def test_shutdown_closes_driver(self):
        """Test that shutdown calls close_neo4j_driver."""
        with patch(
            "app.core.neo4j_setup.close_neo4j_driver", new_callable=AsyncMock
        ) as mock_close:
            await shutdown_neo4j()
            mock_close.assert_awaited_once()
