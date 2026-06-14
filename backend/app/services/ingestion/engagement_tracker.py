"""Engagement metric tracker for social media posts.

Tracks and updates engagement metrics (likes, shares, replies, views) for
social media posts collected within the last 7 days. Runs at a configurable
refresh interval (default 15 minutes).

Requirements traced: 2.6
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.social_media_post import SocialMediaPost

logger = logging.getLogger(__name__)

# Default engagement tracking configuration
DEFAULT_REFRESH_INTERVAL_SECONDS = 900  # 15 minutes
MIN_REFRESH_INTERVAL_SECONDS = 60  # 1 minute
MAX_REFRESH_INTERVAL_SECONDS = 86_400  # 24 hours
ENGAGEMENT_LOOKBACK_DAYS = 7


class EngagementTracker:
    """Tracks and updates engagement metrics for recent social media posts.

    Periodically refreshes engagement metrics (likes, shares, replies, views)
    for posts collected within the last 7 days. The refresh interval is
    configurable between 60 seconds and 24 hours (default: 15 minutes).

    The tracker requires a platform-specific fetch function to retrieve
    updated metrics from the social media API.

    Attributes:
        refresh_interval_seconds: Interval between engagement refresh cycles.
        _metric_fetchers: Dict mapping platform names to async metric fetch functions.
        _last_refresh: Dict mapping platform names to their last refresh time.

    Example:
        tracker = EngagementTracker(refresh_interval_seconds=900)

        async def fetch_twitter_metrics(post_ids: list[str]) -> dict:
            # Call Twitter API to get updated metrics
            return {"post123": {"likes": 100, "shares": 50, ...}}

        tracker.register_metric_fetcher("twitter", fetch_twitter_metrics)

        async with get_db() as db:
            updated_count = await tracker.update_engagement_metrics(db, "twitter")
    """

    def __init__(
        self,
        refresh_interval_seconds: int = DEFAULT_REFRESH_INTERVAL_SECONDS,
    ) -> None:
        """Initialize the engagement tracker.

        Args:
            refresh_interval_seconds: Interval between refresh cycles in seconds.
                Must be between 60 and 86,400. Defaults to 900 (15 minutes).

        Raises:
            ValueError: If refresh_interval_seconds is outside valid range.
        """
        if not (
            MIN_REFRESH_INTERVAL_SECONDS
            <= refresh_interval_seconds
            <= MAX_REFRESH_INTERVAL_SECONDS
        ):
            raise ValueError(
                f"refresh_interval_seconds must be between "
                f"{MIN_REFRESH_INTERVAL_SECONDS} and {MAX_REFRESH_INTERVAL_SECONDS}, "
                f"got {refresh_interval_seconds}"
            )
        self.refresh_interval_seconds = refresh_interval_seconds
        self._metric_fetchers: dict[str, object] = {}
        self._last_refresh: dict[str, datetime] = {}

        logger.info(
            "EngagementTracker initialized: refresh_interval=%ds",
            self.refresh_interval_seconds,
        )

    def register_metric_fetcher(
        self,
        platform: str,
        fetcher_fn: object,
    ) -> None:
        """Register an async callable that fetches updated metrics for a platform.

        The callable should accept a list of platform_post_id strings and return
        a dict mapping each post ID to its updated metrics dict containing
        keys: likes, shares, replies, views.

        Args:
            platform: The platform identifier.
            fetcher_fn: An async callable: (list[str]) -> dict[str, dict].
        """
        self._metric_fetchers[platform] = fetcher_fn
        logger.info("Registered metric fetcher for platform=%s", platform)

    def should_refresh(self, platform: str) -> bool:
        """Check if enough time has elapsed to warrant a refresh.

        Args:
            platform: The platform identifier.

        Returns:
            True if the refresh interval has elapsed since last refresh,
            or if no refresh has occurred yet.
        """
        last = self._last_refresh.get(platform)
        if last is None:
            return True
        now = datetime.now(timezone.utc)
        elapsed = (now - last).total_seconds()
        return elapsed >= self.refresh_interval_seconds

    async def update_engagement_metrics(
        self,
        db: AsyncSession,
        platform: str,
    ) -> int:
        """Update engagement metrics for posts within the last 7 days.

        Queries for all posts on the given platform that were ingested
        within the last 7 days, fetches their current engagement metrics
        from the platform API, and updates the database records.

        Args:
            db: Async SQLAlchemy database session.
            platform: The platform identifier to update metrics for.

        Returns:
            Number of posts whose metrics were updated.
        """
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(days=ENGAGEMENT_LOOKBACK_DAYS)

        # Query posts from the last 7 days for this platform
        result = await db.execute(
            select(SocialMediaPost).where(
                SocialMediaPost.platform == platform,
                SocialMediaPost.last_engagement_update <= cutoff.__class__(
                    year=9999, month=12, day=31, tzinfo=timezone.utc
                ),
            ).where(
                # Filter to posts ingested within last 7 days using
                # the last_engagement_update or post creation as proxy
                SocialMediaPost.last_engagement_update.is_not(None)
                | SocialMediaPost.last_engagement_update.is_(None),
            )
        )
        posts = result.scalars().all()

        # Filter to posts within the lookback window
        # We need to get posts that were originally collected within last 7 days
        # Use a simpler query: get all posts for platform, then filter
        result = await db.execute(
            select(SocialMediaPost).where(
                SocialMediaPost.platform == platform,
            )
        )
        all_posts = result.scalars().all()

        # Filter to posts within 7-day lookback
        eligible_posts = [
            post for post in all_posts
            if post.last_engagement_update is None
            or post.last_engagement_update >= cutoff
        ]

        if not eligible_posts:
            logger.debug(
                "No posts found for engagement update: platform=%s",
                platform,
            )
            self._last_refresh[platform] = now
            return 0

        # Fetch updated metrics from the platform
        fetcher = self._metric_fetchers.get(platform)
        if fetcher is None:
            logger.warning(
                "No metric fetcher registered for platform=%s, "
                "skipping engagement update",
                platform,
            )
            return 0

        post_ids = [post.platform_post_id for post in eligible_posts]

        try:
            metrics: dict[str, dict[str, Any]] = await fetcher(post_ids)
        except Exception as e:
            logger.error(
                "Failed to fetch engagement metrics for platform=%s: %s",
                platform,
                str(e),
            )
            return 0

        # Update each post's metrics in the database
        updated_count = 0
        for post in eligible_posts:
            post_metrics = metrics.get(post.platform_post_id)
            if post_metrics is None:
                continue

            # Update engagement columns
            update_values: dict[str, Any] = {
                "last_engagement_update": now,
            }
            if "likes" in post_metrics:
                update_values["likes"] = int(post_metrics["likes"])
            if "shares" in post_metrics:
                update_values["shares"] = int(post_metrics["shares"])
            if "replies" in post_metrics:
                update_values["replies"] = int(post_metrics["replies"])
            if "views" in post_metrics:
                update_values["views"] = int(post_metrics["views"])

            await db.execute(
                update(SocialMediaPost)
                .where(SocialMediaPost.post_id == post.post_id)
                .values(**update_values)
            )
            updated_count += 1

        if updated_count > 0:
            await db.commit()

        self._last_refresh[platform] = now

        logger.info(
            "Updated engagement metrics for %d/%d posts on platform=%s",
            updated_count,
            len(eligible_posts),
            platform,
        )

        return updated_count

    def get_last_refresh(self, platform: str) -> datetime | None:
        """Get the timestamp of the last engagement refresh for a platform.

        Args:
            platform: The platform identifier.

        Returns:
            UTC datetime of last refresh, or None if never refreshed.
        """
        return self._last_refresh.get(platform)
