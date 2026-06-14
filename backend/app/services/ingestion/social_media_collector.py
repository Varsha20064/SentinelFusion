"""Social media collector for multi-platform post monitoring and ingestion.

Implements keyword and account-based monitoring across multiple social media
platforms with configurable polling, engagement metric extraction, deduplication
on (platform, platform_post_id), and PostgreSQL storage.

Requirements traced: 2.1, 2.2, 2.3
"""

import logging
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.ingested_record import IngestedRecord
from app.models.social_media_post import SocialMediaPost

logger = logging.getLogger(__name__)

# Constants
MAX_KEYWORDS = 500
MAX_ACCOUNTS = 1000
MAX_POST_TEXT_LENGTH = 50_000
MAX_MEDIA_URLS = 20
MAX_AUTHOR_HANDLE_LENGTH = 200
DEFAULT_POLL_INTERVAL_SECONDS = 300  # 5 minutes


class PlatformAdapter(ABC):
    """Abstract base class for platform-specific social media adapters.

    Each supported platform (e.g., Twitter/X, Reddit, Mastodon) must implement
    this interface to provide platform-specific API interactions.

    Subclasses must implement:
        - platform_name: property returning the platform identifier string
        - fetch_posts: method that fetches posts matching keywords/accounts
    """

    @property
    @abstractmethod
    def platform_name(self) -> str:
        """Return the platform identifier (e.g., 'twitter', 'reddit')."""
        ...

    @abstractmethod
    async def fetch_posts(
        self,
        keywords: list[str],
        accounts: list[str],
    ) -> list[dict[str, Any]]:
        """Fetch posts matching the given keywords and/or accounts.

        Each returned post dict must contain at minimum:
            - platform_post_id (str): Unique post ID on the platform
            - text (str): Post text content
            - author_handle (str): Author username/handle
            - timestamp (datetime | str): Post creation time
            - likes (int): Like/favorite count
            - shares (int): Share/repost count
            - replies (int): Reply/comment count
            - views (int): View count (0 if unavailable)
            - media_urls (list[str]): URLs of embedded media

        Args:
            keywords: List of keywords to monitor.
            accounts: List of account handles to monitor.

        Returns:
            List of post dictionaries with the fields above.
        """
        ...


# Global adapter registry
_platform_adapters: dict[str, type[PlatformAdapter]] = {}


def register_platform_adapter(adapter_class: type[PlatformAdapter]) -> type[PlatformAdapter]:
    """Register a platform-specific adapter class in the global registry.

    This can be used as a decorator or called directly to register adapters.

    Args:
        adapter_class: A subclass of PlatformAdapter to register.

    Returns:
        The adapter class (unchanged), allowing use as a decorator.

    Raises:
        TypeError: If adapter_class is not a subclass of PlatformAdapter.
    """
    if not (isinstance(adapter_class, type) and issubclass(adapter_class, PlatformAdapter)):
        raise TypeError(
            f"Expected a subclass of PlatformAdapter, got {adapter_class!r}"
        )
    # Instantiate temporarily to get platform_name
    # Use __abstractmethods__ check to verify it's concrete
    if adapter_class.__abstractmethods__:
        raise TypeError(
            f"Cannot register abstract adapter class {adapter_class.__name__!r}. "
            "All abstract methods must be implemented."
        )
    # Get the platform name from an instance
    instance = adapter_class.__new__(adapter_class)
    name = instance.platform_name
    _platform_adapters[name] = adapter_class
    logger.info("Registered platform adapter: %s", name)
    return adapter_class


def get_registered_adapters() -> dict[str, type[PlatformAdapter]]:
    """Return a copy of the registered platform adapter registry.

    Returns:
        Dictionary mapping platform names to adapter classes.
    """
    return dict(_platform_adapters)


def clear_adapter_registry() -> None:
    """Clear all registered platform adapters. Useful for testing."""
    _platform_adapters.clear()


class SocialMediaCollector:
    """Collects social media posts from configured platforms.

    Monitors keywords and accounts across supported social media platforms,
    extracts post data (text, engagement metrics, media URLs), and stores
    results in PostgreSQL with deduplication on (platform, platform_post_id).

    Attributes:
        platform: The target platform identifier string.
        keywords: List of keywords to monitor (max 500).
        accounts: List of account handles to monitor (max 1,000).
        poll_interval_seconds: Interval between collection cycles in seconds.

    Example:
        collector = SocialMediaCollector(
            platform="twitter",
            keywords=["osint", "threat intelligence"],
            accounts=["@analyst1", "@newsbot"],
            poll_interval_seconds=300,
        )
        posts = await collector.collect()
        async with get_db() as db:
            record_ids = await collector.store(posts, db)
    """

    def __init__(
        self,
        platform: str,
        keywords: list[str] | None = None,
        accounts: list[str] | None = None,
        poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
    ):
        """Initialize the SocialMediaCollector.

        Args:
            platform: Platform identifier (e.g., 'twitter', 'reddit').
            keywords: List of keywords to monitor. Max 500. Defaults to empty.
            accounts: List of account handles to monitor. Max 1,000. Defaults to empty.
            poll_interval_seconds: Polling interval in seconds. Defaults to 300 (5 min).

        Raises:
            ValueError: If keywords exceeds 500, accounts exceeds 1,000,
                or platform is empty/invalid.
        """
        # Validate platform
        if not platform or not isinstance(platform, str):
            raise ValueError("platform must be a non-empty string")
        self.platform = platform.strip().lower()

        # Validate and set keywords
        keywords = keywords or []
        if len(keywords) > MAX_KEYWORDS:
            raise ValueError(
                f"keywords list exceeds maximum of {MAX_KEYWORDS}, "
                f"got {len(keywords)}"
            )
        self.keywords = keywords

        # Validate and set accounts
        accounts = accounts or []
        if len(accounts) > MAX_ACCOUNTS:
            raise ValueError(
                f"accounts list exceeds maximum of {MAX_ACCOUNTS}, "
                f"got {len(accounts)}"
            )
        self.accounts = accounts

        # Validate poll interval
        if not isinstance(poll_interval_seconds, int) or poll_interval_seconds < 1:
            raise ValueError(
                f"poll_interval_seconds must be a positive integer, "
                f"got {poll_interval_seconds}"
            )
        self.poll_interval_seconds = poll_interval_seconds

        logger.info(
            "SocialMediaCollector initialized: platform=%s, keywords=%d, "
            "accounts=%d, poll_interval=%ds",
            self.platform,
            len(self.keywords),
            len(self.accounts),
            self.poll_interval_seconds,
        )

    async def fetch_posts(self) -> list[dict[str, Any]]:
        """Fetch posts from the platform using the registered adapter.

        Looks up the registered PlatformAdapter for this collector's platform
        and delegates the actual API call to it. This method is separated from
        collect() to allow easy mocking in tests.

        Returns:
            List of raw post dictionaries from the platform adapter.

        Raises:
            RuntimeError: If no adapter is registered for the platform.
        """
        adapter_class = _platform_adapters.get(self.platform)
        if adapter_class is None:
            raise RuntimeError(
                f"No platform adapter registered for '{self.platform}'. "
                f"Registered platforms: {list(_platform_adapters.keys())}"
            )

        adapter = adapter_class()
        return await adapter.fetch_posts(
            keywords=self.keywords,
            accounts=self.accounts,
        )

    async def collect(self) -> list[dict[str, Any]]:
        """Fetch and normalize posts from the configured platform.

        Fetches raw posts via the platform adapter, then normalizes each post
        to ensure all required fields are present and within limits:
        - text truncated to 50,000 characters
        - author_handle truncated to 200 characters
        - media_urls limited to 20 entries
        - engagement metrics default to 0 if missing

        Returns:
            List of normalized post dictionaries ready for storage.
        """
        logger.info(
            "Collecting posts from platform=%s, keywords=%d, accounts=%d",
            self.platform,
            len(self.keywords),
            len(self.accounts),
        )

        try:
            raw_posts = await self.fetch_posts()
        except RuntimeError as e:
            logger.error("Failed to fetch posts: %s", str(e))
            return []
        except Exception as e:
            logger.error(
                "Unexpected error fetching posts from %s: %s",
                self.platform,
                str(e),
            )
            return []

        normalized: list[dict[str, Any]] = []
        for post in raw_posts:
            try:
                normalized_post = self._normalize_post(post)
                normalized.append(normalized_post)
            except Exception as e:
                logger.warning(
                    "Failed to normalize post from %s: %s",
                    self.platform,
                    str(e),
                )
                continue

        logger.info(
            "Collected %d posts from platform=%s",
            len(normalized),
            self.platform,
        )
        return normalized

    def _normalize_post(self, post: dict[str, Any]) -> dict[str, Any]:
        """Normalize a raw post dictionary to standard schema.

        Applies field extraction, truncation, and default values to ensure
        the post conforms to storage requirements.

        Args:
            post: Raw post dictionary from the platform adapter.

        Returns:
            Normalized post dictionary with all required fields.

        Raises:
            ValueError: If platform_post_id is missing from the post.
        """
        platform_post_id = post.get("platform_post_id")
        if not platform_post_id:
            raise ValueError("Post missing required field 'platform_post_id'")

        # Extract and truncate text
        text = post.get("text") or ""
        if len(text) > MAX_POST_TEXT_LENGTH:
            text = text[:MAX_POST_TEXT_LENGTH]

        # Extract author handle
        author_handle = post.get("author_handle") or ""
        if len(author_handle) > MAX_AUTHOR_HANDLE_LENGTH:
            author_handle = author_handle[:MAX_AUTHOR_HANDLE_LENGTH]

        # Parse timestamp
        timestamp = post.get("timestamp")
        if isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            except (ValueError, TypeError):
                timestamp = datetime.now(timezone.utc)
        elif not isinstance(timestamp, datetime):
            timestamp = datetime.now(timezone.utc)

        # Ensure timestamp is timezone-aware
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)

        # Extract engagement metrics (default to 0)
        likes = int(post.get("likes") or 0)
        shares = int(post.get("shares") or 0)
        replies = int(post.get("replies") or 0)
        views = int(post.get("views") or 0)

        # Extract and limit media URLs
        media_urls = post.get("media_urls") or []
        if not isinstance(media_urls, list):
            media_urls = []
        media_urls = [str(url) for url in media_urls[:MAX_MEDIA_URLS]]

        return {
            "platform_post_id": str(platform_post_id),
            "text": text,
            "author_handle": author_handle,
            "timestamp": timestamp,
            "likes": likes,
            "shares": shares,
            "replies": replies,
            "views": views,
            "media_urls": media_urls,
        }

    async def store(
        self,
        posts: list[dict[str, Any]],
        db: AsyncSession,
    ) -> list[str]:
        """Store normalized posts in PostgreSQL with deduplication.

        For each post, checks if a record with the same (platform, platform_post_id)
        combination already exists. Duplicates are skipped. New posts are stored
        as both an IngestedRecord and a linked SocialMediaPost.

        Args:
            posts: List of normalized post dictionaries from collect().
            db: Async SQLAlchemy database session.

        Returns:
            List of record_id strings for successfully stored (non-duplicate) posts.
        """
        if not posts:
            return []

        stored_ids: list[str] = []

        for post in posts:
            platform_post_id = post["platform_post_id"]

            # Deduplication check: (platform, platform_post_id) unique constraint
            existing = await db.execute(
                select(SocialMediaPost.post_id).where(
                    SocialMediaPost.platform == self.platform,
                    SocialMediaPost.platform_post_id == platform_post_id,
                )
            )
            if existing.scalar_one_or_none() is not None:
                logger.debug(
                    "Duplicate post detected: platform=%s, post_id=%s, skipping",
                    self.platform,
                    platform_post_id,
                )
                continue

            # Create the base IngestedRecord
            record_id = uuid.uuid4()
            ingested_record = IngestedRecord(
                record_id=record_id,
                source_type="social_media",
                source_identifier=f"{self.platform}:{platform_post_id}",
                title=None,
                body_text=post["text"] if post["text"] else None,
                raw_content={
                    "platform": self.platform,
                    "platform_post_id": platform_post_id,
                    "author_handle": post["author_handle"],
                    "likes": post["likes"],
                    "shares": post["shares"],
                    "replies": post["replies"],
                    "views": post["views"],
                    "media_urls": post["media_urls"],
                },
                publication_date=post["timestamp"],
                author=post["author_handle"] if post["author_handle"] else None,
                source_url=None,
                source_reliability=None,
                content_hash=None,
                ingested_at=datetime.now(timezone.utc),
                processing_status="pending",
            )
            db.add(ingested_record)

            # Create the linked SocialMediaPost
            social_post = SocialMediaPost(
                post_id=record_id,
                platform=self.platform,
                platform_post_id=platform_post_id,
                author_handle=post["author_handle"] if post["author_handle"] else None,
                likes=post["likes"],
                shares=post["shares"],
                replies=post["replies"],
                views=post["views"],
                media_urls=post["media_urls"] if post["media_urls"] else None,
                last_engagement_update=datetime.now(timezone.utc),
            )
            db.add(social_post)

            stored_ids.append(str(record_id))

        # Commit all new records in a single transaction
        if stored_ids:
            await db.commit()
            logger.info(
                "Stored %d posts from platform=%s",
                len(stored_ids),
                self.platform,
            )

        return stored_ids
