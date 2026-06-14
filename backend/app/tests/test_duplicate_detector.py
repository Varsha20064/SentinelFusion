"""Unit tests for the duplicate detector module.

Tests the is_duplicate function for URL-based and content hash deduplication.
"""

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.services.ingestion.duplicate_detector import is_duplicate


class TestIsDuplicate:
    """Tests for the is_duplicate function."""

    @pytest.mark.asyncio
    async def test_duplicate_by_content_hash(self):
        """Test detecting a duplicate by content hash."""
        mock_db = AsyncMock(spec=AsyncSession)
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = uuid.uuid4()
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = await is_duplicate(
            db=mock_db,
            content_hash="abc123def456" * 5 + "abcd",
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_duplicate_by_source_url(self):
        """Test detecting a duplicate by source URL."""
        mock_db = AsyncMock(spec=AsyncSession)
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = uuid.uuid4()
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = await is_duplicate(
            db=mock_db,
            source_url="https://example.com/article/1",
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_no_duplicate_found(self):
        """Test that non-duplicate returns False."""
        mock_db = AsyncMock(spec=AsyncSession)
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = await is_duplicate(
            db=mock_db,
            content_hash="deadbeef" * 8,
            source_url="https://example.com/new-article",
        )
        assert result is False

    @pytest.mark.asyncio
    async def test_both_none_raises_value_error(self):
        """Test that passing both None raises ValueError."""
        mock_db = AsyncMock(spec=AsyncSession)

        with pytest.raises(ValueError, match="At least one of"):
            await is_duplicate(db=mock_db, content_hash=None, source_url=None)

    @pytest.mark.asyncio
    async def test_duplicate_by_either_hash_or_url(self):
        """Test that duplicate is detected when either hash or URL matches."""
        mock_db = AsyncMock(spec=AsyncSession)
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = uuid.uuid4()
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = await is_duplicate(
            db=mock_db,
            content_hash="a" * 64,
            source_url="https://example.com/article/existing",
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_content_hash_only(self):
        """Test with only content_hash provided (source_url=None)."""
        mock_db = AsyncMock(spec=AsyncSession)
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = await is_duplicate(
            db=mock_db,
            content_hash="b" * 64,
            source_url=None,
        )
        assert result is False

    @pytest.mark.asyncio
    async def test_source_url_only(self):
        """Test with only source_url provided (content_hash=None)."""
        mock_db = AsyncMock(spec=AsyncSession)
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = await is_duplicate(
            db=mock_db,
            content_hash=None,
            source_url="https://example.com/unique",
        )
        assert result is False
