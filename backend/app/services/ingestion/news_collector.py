"""News feed collector for RSS/Atom feed polling and ingestion.

Implements configurable RSS/Atom feed polling with HTML stripping,
content truncation, deduplication via SHA-256 content hashing, and
PostgreSQL storage. Uses httpx for async HTTP fetch and the existing
XML parser for feed parsing.

Requirements traced: 1.1, 1.2, 1.3, 1.6
"""

import hashlib
import html
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urlparse

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.ingested_record import IngestedRecord
from app.schemas.ingestion import NormalizedRecord
from app.services.parsers.xml_parser import parse_rss_feed

logger = logging.getLogger(__name__)

# Constants
MAX_TITLE_LENGTH = 500
MAX_BODY_LENGTH = 100_000
MIN_POLL_INTERVAL_SECONDS = 60  # 1 minute
MAX_POLL_INTERVAL_SECONDS = 3600  # 60 minutes
DEFAULT_POLL_INTERVAL_SECONDS = 300  # 5 minutes
MIN_RELIABILITY = 1
MAX_RELIABILITY = 5
DEFAULT_RELIABILITY = 3

# HTML tag stripping regex
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def strip_html(text: str) -> str:
    """Strip HTML tags from text and normalize whitespace.

    Uses regex-based tag removal followed by HTML entity decoding.
    Normalizes multiple whitespace characters to single spaces.

    Args:
        text: Input text potentially containing HTML tags.

    Returns:
        Clean text with HTML tags removed and entities decoded.
    """
    if not text:
        return ""
    # Remove HTML tags
    cleaned = _HTML_TAG_RE.sub(" ", text)
    # Decode HTML entities (e.g., &amp; -> &, &lt; -> <)
    cleaned = html.unescape(cleaned)
    # Normalize whitespace
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def generate_content_hash(title: Optional[str], body_text: Optional[str], source_url: Optional[str]) -> str:
    """Generate SHA-256 content hash for deduplication.

    Combines title, body text, and source URL into a single hash for
    detecting duplicate articles across feed polls.

    Args:
        title: Article title (may be None).
        body_text: Article body text (may be None).
        source_url: Source URL of the article (may be None).

    Returns:
        Hex-encoded SHA-256 hash string (64 characters).
    """
    hasher = hashlib.sha256()
    hasher.update((title or "").encode("utf-8"))
    hasher.update((body_text or "").encode("utf-8"))
    hasher.update((source_url or "").encode("utf-8"))
    return hasher.hexdigest()


def validate_feed_url(feed_url: str) -> bool:
    """Validate that the feed URL is a well-formed HTTP/HTTPS URL.

    Args:
        feed_url: The URL to validate.

    Returns:
        True if the URL is valid, False otherwise.
    """
    try:
        parsed = urlparse(feed_url)
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def _parse_publication_date(date_str: Optional[str]) -> Optional[datetime]:
    """Attempt to parse a publication date string into a datetime.

    Tries multiple common date formats used in RSS/Atom feeds.

    Args:
        date_str: Date string from the feed (may be None).

    Returns:
        Parsed datetime with timezone info, or None if parsing fails.
    """
    if not date_str:
        return None

    # Common RSS/Atom date formats
    formats = [
        "%a, %d %b %Y %H:%M:%S %z",  # RFC 822 (RSS)
        "%a, %d %b %Y %H:%M:%S %Z",  # RFC 822 variant
        "%Y-%m-%dT%H:%M:%S%z",  # ISO 8601 (Atom)
        "%Y-%m-%dT%H:%M:%SZ",  # ISO 8601 UTC
        "%Y-%m-%d %H:%M:%S",  # Simple datetime
        "%Y-%m-%d",  # Date only
    ]

    for fmt in formats:
        try:
            parsed = datetime.strptime(date_str.strip(), fmt)
            # Ensure timezone awareness
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed
        except (ValueError, TypeError):
            continue

    logger.warning("Could not parse publication date: %s", date_str)
    return None


class NewsCollector:
    """Collects news articles from RSS/Atom feeds.

    Polls a configured RSS/Atom feed URL at a configurable interval,
    extracts article data, strips HTML from body text, truncates fields
    to schema limits, generates content hashes for deduplication, and
    stores records in PostgreSQL.

    Attributes:
        feed_url: The RSS/Atom feed URL to poll.
        poll_interval_seconds: Interval between polls in seconds (60–3600, default 300).
        source_reliability: Reliability rating for this feed source (1–5, default 3).

    Example:
        collector = NewsCollector(
            feed_url="https://feeds.example.com/rss",
            poll_interval_seconds=300,
            source_reliability=4,
        )
        records = await collector.collect()
        async with get_db() as db:
            record_ids = await collector.store(records, db)
    """

    def __init__(
        self,
        feed_url: str,
        poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
        source_reliability: int = DEFAULT_RELIABILITY,
    ):
        """Initialize the NewsCollector.

        Args:
            feed_url: The RSS/Atom feed URL to poll.
            poll_interval_seconds: Polling interval in seconds.
                Must be between 60 (1 min) and 3600 (60 min). Defaults to 300 (5 min).
            source_reliability: Source reliability rating (1–5). Defaults to 3.

        Raises:
            ValueError: If feed_url is invalid, poll_interval_seconds is out of range,
                or source_reliability is out of range.
        """
        # Validate feed URL
        if not validate_feed_url(feed_url):
            raise ValueError(
                f"Invalid feed URL: {feed_url!r}. Must be a valid HTTP/HTTPS URL."
            )
        self.feed_url = feed_url

        # Validate and clamp poll interval
        if not isinstance(poll_interval_seconds, int):
            raise ValueError(
                f"poll_interval_seconds must be an integer, got {type(poll_interval_seconds).__name__}"
            )
        if poll_interval_seconds < MIN_POLL_INTERVAL_SECONDS:
            raise ValueError(
                f"poll_interval_seconds must be >= {MIN_POLL_INTERVAL_SECONDS} (1 minute), "
                f"got {poll_interval_seconds}"
            )
        if poll_interval_seconds > MAX_POLL_INTERVAL_SECONDS:
            raise ValueError(
                f"poll_interval_seconds must be <= {MAX_POLL_INTERVAL_SECONDS} (60 minutes), "
                f"got {poll_interval_seconds}"
            )
        self.poll_interval_seconds = poll_interval_seconds

        # Validate source reliability
        if not isinstance(source_reliability, int):
            raise ValueError(
                f"source_reliability must be an integer, got {type(source_reliability).__name__}"
            )
        if source_reliability < MIN_RELIABILITY or source_reliability > MAX_RELIABILITY:
            raise ValueError(
                f"source_reliability must be between {MIN_RELIABILITY} and {MAX_RELIABILITY}, "
                f"got {source_reliability}"
            )
        self.source_reliability = source_reliability

        logger.info(
            "NewsCollector initialized: feed_url=%s, poll_interval=%ds, reliability=%d",
            self.feed_url,
            self.poll_interval_seconds,
            self.source_reliability,
        )

    async def fetch_feed(self) -> bytes:
        """Fetch raw feed content from the configured URL.

        Uses httpx async client with a 30-second timeout for the HTTP request.
        This method is separated to allow easy mocking in tests.

        Returns:
            Raw bytes content of the feed response.

        Raises:
            httpx.HTTPStatusError: If the server returns a non-2xx response.
            httpx.TimeoutException: If the request times out after 30 seconds.
            httpx.RequestError: If a connection error occurs.
        """
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                self.feed_url,
                headers={"User-Agent": "SentinelFusion/1.0 NewsCollector"},
                follow_redirects=True,
            )
            response.raise_for_status()
            return response.content

    async def collect(self) -> list[NormalizedRecord]:
        """Fetch and parse the RSS/Atom feed, returning normalized records.

        Fetches the feed content, parses it using the XML parser, extracts
        article fields, strips HTML from body text, truncates to schema limits,
        and generates content hashes for deduplication.

        Returns:
            List of NormalizedRecord objects ready for storage.

        Raises:
            httpx.HTTPStatusError: If the feed HTTP request fails.
            httpx.TimeoutException: If the feed request times out.
            httpx.RequestError: If a connection error occurs.
        """
        logger.info("Collecting news feed: %s", self.feed_url)

        # Fetch raw feed content
        raw_content = await self.fetch_feed()

        # Parse the feed using the existing XML parser
        parse_result = parse_rss_feed(raw_content)

        if not parse_result.success:
            error_msg = parse_result.error.message if parse_result.error else "Unknown parse error"
            logger.error(
                "Failed to parse feed %s: %s", self.feed_url, error_msg
            )
            return []

        if parse_result.partial_errors:
            for err in parse_result.partial_errors:
                logger.warning("Partial parse error in feed %s: %s", self.feed_url, err)

        # Convert parsed items to NormalizedRecords
        records: list[NormalizedRecord] = []
        for item in parse_result.items:
            try:
                record = self._item_to_record(item)
                records.append(record)
            except Exception as e:
                logger.warning(
                    "Failed to normalize feed item from %s: %s",
                    self.feed_url,
                    str(e),
                )
                continue

        logger.info(
            "Collected %d records from feed %s", len(records), self.feed_url
        )
        return records

    def _item_to_record(self, item: dict) -> NormalizedRecord:
        """Convert a parsed feed item dictionary into a NormalizedRecord.

        Applies HTML stripping, field truncation, content hashing,
        and reliability rating assignment.

        Args:
            item: Dictionary from the XML parser with keys: title, link,
                content/description, pub_date, author.

        Returns:
            A fully populated NormalizedRecord.
        """
        # Extract and truncate title
        raw_title = item.get("title") or ""
        title = strip_html(raw_title)[:MAX_TITLE_LENGTH] or None

        # Extract body text: prefer 'content', fall back to 'description'
        raw_body = item.get("content") or item.get("description") or ""
        body_text = strip_html(raw_body)[:MAX_BODY_LENGTH] or None

        # Extract source URL
        source_url = item.get("link")

        # Extract and parse publication date
        pub_date_str = item.get("pub_date")
        publication_date = _parse_publication_date(pub_date_str)

        # Extract author
        author = item.get("author")
        if author:
            author = author[:200]  # Truncate to schema limit

        # Generate content hash for deduplication
        content_hash = generate_content_hash(title, body_text, source_url)

        # Build the NormalizedRecord
        record = NormalizedRecord(
            record_id=uuid.uuid4(),
            source_type="news",
            source_identifier=self.feed_url,
            title=title,
            body_text=body_text,
            raw_content=item,
            publication_date=publication_date,
            author=author,
            source_url=source_url,
            source_reliability=self.source_reliability,
            content_hash=content_hash,
            ingested_at=datetime.now(timezone.utc),
            processing_status="pending",
        )

        return record

    async def store(
        self, records: list[NormalizedRecord], db: AsyncSession
    ) -> list[str]:
        """Store normalized records in PostgreSQL, skipping duplicates.

        Checks for existing content hashes to avoid storing duplicate articles.
        Records that already exist (by content_hash) are silently skipped.

        Args:
            records: List of NormalizedRecord objects to store.
            db: Async SQLAlchemy database session.

        Returns:
            List of record_id strings for successfully stored records.
        """
        if not records:
            return []

        stored_ids: list[str] = []

        for record in records:
            # Check for duplicate by content hash
            if record.content_hash:
                existing = await db.execute(
                    select(IngestedRecord.record_id).where(
                        IngestedRecord.content_hash == record.content_hash
                    )
                )
                if existing.scalar_one_or_none() is not None:
                    logger.debug(
                        "Duplicate detected (content_hash=%s), skipping",
                        record.content_hash,
                    )
                    continue

            # Create ORM instance
            db_record = IngestedRecord(
                record_id=record.record_id,
                source_type=record.source_type,
                source_identifier=record.source_identifier,
                title=record.title,
                body_text=record.body_text,
                raw_content=record.raw_content,
                publication_date=record.publication_date,
                author=record.author,
                source_url=record.source_url,
                source_reliability=record.source_reliability,
                content_hash=record.content_hash,
                ingested_at=record.ingested_at,
                processing_status=record.processing_status,
            )

            db.add(db_record)
            stored_ids.append(str(record.record_id))

        # Commit all new records in a single transaction
        if stored_ids:
            await db.commit()
            logger.info(
                "Stored %d records from feed %s",
                len(stored_ids),
                self.feed_url,
            )

        return stored_ids
