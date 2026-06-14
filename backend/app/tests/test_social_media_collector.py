"""Tests for the social media collector.

Tests the SocialMediaCollector class including initialization validation,
post normalization, platform adapter registry, and deduplication logic.
"""

from datetime import datetime, timezone
from typing import Any

import pytest

from app.services.ingestion.social_media_collector import (
    MAX_ACCOUNTS,
    MAX_KEYWORDS,
    MAX_MEDIA_URLS,
    MAX_POST_TEXT_LENGTH,
    PlatformAdapter,
    SocialMediaCollector,
    clear_adapter_registry,
    get_registered_adapters,
    register_platform_adapter,
)

# --- Fixtures and helpers ---


class MockTwitterAdapter(PlatformAdapter):
    """Mock Twitter/X platform adapter for testing."""

    @property
    def platform_name(self) -> str:
        return "twitter"

    async def fetch_posts(
        self,
        keywords: list[str],
        accounts: list[str],
    ) -> list[dict[str, Any]]:
        return [
            {
                "platform_post_id": "tweet_001",
                "text": "Test tweet about #osint",
                "author_handle": "@analyst1",
                "timestamp": "2024-06-15T10:30:00Z",
                "likes": 42,
                "shares": 10,
                "replies": 5,
                "views": 1000,
                "media_urls": ["https://pbs.twimg.com/media/image1.jpg"],
            },
            {
                "platform_post_id": "tweet_002",
                "text": "Another post mentioning threat intelligence",
                "author_handle": "@newsbot",
                "timestamp": "2024-06-15T11:00:00Z",
                "likes": 100,
                "shares": 25,
                "replies": 8,
                "views": 5000,
                "media_urls": [],
            },
        ]


class MockRedditAdapter(PlatformAdapter):
    """Mock Reddit platform adapter for testing."""

    @property
    def platform_name(self) -> str:
        return "reddit"

    async def fetch_posts(
        self,
        keywords: list[str],
        accounts: list[str],
    ) -> list[dict[str, Any]]:
        return [
            {
                "platform_post_id": "abc123",
                "text": "Reddit post about cybersecurity",
                "author_handle": "u/security_researcher",
                "timestamp": datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc),
                "likes": 200,
                "shares": 0,
                "replies": 15,
                "views": 3000,
                "media_urls": [],
            },
        ]


@pytest.fixture(autouse=True)
def clean_registry():
    """Clear the adapter registry before and after each test."""
    clear_adapter_registry()
    yield
    clear_adapter_registry()


# --- Initialization Tests ---


class TestSocialMediaCollectorInit:
    """Test SocialMediaCollector initialization and validation."""

    def test_valid_initialization(self):
        """Test normal initialization with valid parameters."""
        collector = SocialMediaCollector(
            platform="twitter",
            keywords=["osint", "threat"],
            accounts=["@analyst1"],
            poll_interval_seconds=300,
        )
        assert collector.platform == "twitter"
        assert collector.keywords == ["osint", "threat"]
        assert collector.accounts == ["@analyst1"]
        assert collector.poll_interval_seconds == 300

    def test_platform_normalization(self):
        """Test that platform name is lowercased and stripped."""
        collector = SocialMediaCollector(platform="  Twitter  ")
        assert collector.platform == "twitter"

    def test_default_keywords_and_accounts(self):
        """Test defaults when keywords and accounts are not provided."""
        collector = SocialMediaCollector(platform="twitter")
        assert collector.keywords == []
        assert collector.accounts == []
        assert collector.poll_interval_seconds == 300

    def test_max_keywords_allowed(self):
        """Test that exactly 500 keywords is accepted."""
        keywords = [f"keyword_{i}" for i in range(MAX_KEYWORDS)]
        collector = SocialMediaCollector(platform="twitter", keywords=keywords)
        assert len(collector.keywords) == MAX_KEYWORDS

    def test_exceeds_max_keywords(self):
        """Test that more than 500 keywords raises ValueError."""
        keywords = [f"keyword_{i}" for i in range(MAX_KEYWORDS + 1)]
        with pytest.raises(ValueError, match="keywords list exceeds maximum"):
            SocialMediaCollector(platform="twitter", keywords=keywords)

    def test_max_accounts_allowed(self):
        """Test that exactly 1000 accounts is accepted."""
        accounts = [f"@account_{i}" for i in range(MAX_ACCOUNTS)]
        collector = SocialMediaCollector(platform="twitter", accounts=accounts)
        assert len(collector.accounts) == MAX_ACCOUNTS

    def test_exceeds_max_accounts(self):
        """Test that more than 1000 accounts raises ValueError."""
        accounts = [f"@account_{i}" for i in range(MAX_ACCOUNTS + 1)]
        with pytest.raises(ValueError, match="accounts list exceeds maximum"):
            SocialMediaCollector(platform="twitter", accounts=accounts)

    def test_empty_platform_raises(self):
        """Test that empty platform raises ValueError."""
        with pytest.raises(ValueError, match="platform must be a non-empty string"):
            SocialMediaCollector(platform="")

    def test_invalid_poll_interval(self):
        """Test that non-positive poll interval raises ValueError."""
        with pytest.raises(ValueError, match="poll_interval_seconds must be a positive integer"):
            SocialMediaCollector(platform="twitter", poll_interval_seconds=0)

    def test_invalid_poll_interval_type(self):
        """Test that non-integer poll interval raises ValueError."""
        with pytest.raises(ValueError):
            SocialMediaCollector(platform="twitter", poll_interval_seconds="fast")  # type: ignore


# --- Platform Adapter Registry Tests ---


class TestPlatformAdapterRegistry:
    """Test platform adapter registration."""

    def test_register_adapter(self):
        """Test registering a valid platform adapter."""
        register_platform_adapter(MockTwitterAdapter)
        adapters = get_registered_adapters()
        assert "twitter" in adapters
        assert adapters["twitter"] is MockTwitterAdapter

    def test_register_multiple_adapters(self):
        """Test registering multiple platform adapters."""
        register_platform_adapter(MockTwitterAdapter)
        register_platform_adapter(MockRedditAdapter)
        adapters = get_registered_adapters()
        assert len(adapters) == 2
        assert "twitter" in adapters
        assert "reddit" in adapters

    def test_register_non_subclass_raises(self):
        """Test that registering a non-PlatformAdapter raises TypeError."""
        with pytest.raises(TypeError, match="Expected a subclass of PlatformAdapter"):
            register_platform_adapter(dict)  # type: ignore

    def test_clear_registry(self):
        """Test clearing the adapter registry."""
        register_platform_adapter(MockTwitterAdapter)
        clear_adapter_registry()
        adapters = get_registered_adapters()
        assert len(adapters) == 0


# --- Collection Tests ---


class TestSocialMediaCollectorCollect:
    """Test the collect() method."""

    @pytest.mark.asyncio
    async def test_collect_with_registered_adapter(self):
        """Test successful collection via registered adapter."""
        register_platform_adapter(MockTwitterAdapter)
        collector = SocialMediaCollector(
            platform="twitter",
            keywords=["osint"],
            accounts=["@analyst1"],
        )
        posts = await collector.collect()
        assert len(posts) == 2
        assert posts[0]["platform_post_id"] == "tweet_001"
        assert posts[0]["text"] == "Test tweet about #osint"
        assert posts[0]["author_handle"] == "@analyst1"
        assert posts[0]["likes"] == 42

    @pytest.mark.asyncio
    async def test_collect_without_adapter_returns_empty(self):
        """Test that collect() returns empty list if no adapter is registered."""
        collector = SocialMediaCollector(
            platform="unknown_platform",
            keywords=["test"],
        )
        posts = await collector.collect()
        assert posts == []

    @pytest.mark.asyncio
    async def test_collect_normalizes_text_length(self):
        """Test that post text is truncated to MAX_POST_TEXT_LENGTH."""
        long_text = "x" * (MAX_POST_TEXT_LENGTH + 1000)

        class LongTextAdapter(PlatformAdapter):
            @property
            def platform_name(self) -> str:
                return "longtext"

            async def fetch_posts(self, keywords, accounts):
                return [
                    {
                        "platform_post_id": "post_1",
                        "text": long_text,
                        "author_handle": "@user",
                        "timestamp": "2024-01-01T00:00:00Z",
                        "likes": 0,
                        "shares": 0,
                        "replies": 0,
                        "views": 0,
                        "media_urls": [],
                    }
                ]

        register_platform_adapter(LongTextAdapter)
        collector = SocialMediaCollector(platform="longtext")
        posts = await collector.collect()
        assert len(posts) == 1
        assert len(posts[0]["text"]) == MAX_POST_TEXT_LENGTH

    @pytest.mark.asyncio
    async def test_collect_limits_media_urls(self):
        """Test that media URLs are limited to MAX_MEDIA_URLS (20)."""
        many_urls = [f"https://example.com/img{i}.jpg" for i in range(30)]

        class ManyMediaAdapter(PlatformAdapter):
            @property
            def platform_name(self) -> str:
                return "manymedia"

            async def fetch_posts(self, keywords, accounts):
                return [
                    {
                        "platform_post_id": "post_1",
                        "text": "Post with many media",
                        "author_handle": "@user",
                        "timestamp": "2024-01-01T00:00:00Z",
                        "likes": 0,
                        "shares": 0,
                        "replies": 0,
                        "views": 0,
                        "media_urls": many_urls,
                    }
                ]

        register_platform_adapter(ManyMediaAdapter)
        collector = SocialMediaCollector(platform="manymedia")
        posts = await collector.collect()
        assert len(posts) == 1
        assert len(posts[0]["media_urls"]) == MAX_MEDIA_URLS

    @pytest.mark.asyncio
    async def test_collect_handles_missing_engagement_metrics(self):
        """Test that missing engagement metrics default to 0."""

        class SparseAdapter(PlatformAdapter):
            @property
            def platform_name(self) -> str:
                return "sparse"

            async def fetch_posts(self, keywords, accounts):
                return [
                    {
                        "platform_post_id": "post_1",
                        "text": "Minimal post",
                        "author_handle": "@user",
                        "timestamp": "2024-01-01T00:00:00Z",
                        # No engagement metrics provided
                        "media_urls": [],
                    }
                ]

        register_platform_adapter(SparseAdapter)
        collector = SocialMediaCollector(platform="sparse")
        posts = await collector.collect()
        assert len(posts) == 1
        assert posts[0]["likes"] == 0
        assert posts[0]["shares"] == 0
        assert posts[0]["replies"] == 0
        assert posts[0]["views"] == 0

    @pytest.mark.asyncio
    async def test_collect_skips_posts_without_platform_post_id(self):
        """Test that posts missing platform_post_id are skipped."""

        class BadAdapter(PlatformAdapter):
            @property
            def platform_name(self) -> str:
                return "bad"

            async def fetch_posts(self, keywords, accounts):
                return [
                    {
                        "text": "Post without ID",
                        "author_handle": "@user",
                        "timestamp": "2024-01-01T00:00:00Z",
                    },
                    {
                        "platform_post_id": "valid_id",
                        "text": "Valid post",
                        "author_handle": "@user",
                        "timestamp": "2024-01-01T00:00:00Z",
                    },
                ]

        register_platform_adapter(BadAdapter)
        collector = SocialMediaCollector(platform="bad")
        posts = await collector.collect()
        assert len(posts) == 1
        assert posts[0]["platform_post_id"] == "valid_id"

    @pytest.mark.asyncio
    async def test_collect_handles_datetime_timestamp(self):
        """Test that datetime objects as timestamps are handled."""
        register_platform_adapter(MockRedditAdapter)
        collector = SocialMediaCollector(platform="reddit")
        posts = await collector.collect()
        assert len(posts) == 1
        assert isinstance(posts[0]["timestamp"], datetime)
        assert posts[0]["timestamp"].tzinfo is not None


# --- fetch_posts Tests ---


class TestFetchPosts:
    """Test the fetch_posts() method directly."""

    @pytest.mark.asyncio
    async def test_fetch_posts_with_registered_adapter(self):
        """Test that fetch_posts delegates to the registered adapter."""
        register_platform_adapter(MockTwitterAdapter)
        collector = SocialMediaCollector(
            platform="twitter",
            keywords=["test"],
        )
        posts = await collector.fetch_posts()
        assert len(posts) == 2

    @pytest.mark.asyncio
    async def test_fetch_posts_raises_without_adapter(self):
        """Test that fetch_posts raises RuntimeError if no adapter registered."""
        collector = SocialMediaCollector(platform="nonexistent")
        with pytest.raises(RuntimeError, match="No platform adapter registered"):
            await collector.fetch_posts()
