"""Unit tests for the news feed collector.

Tests NewsCollector initialization, validation, HTML stripping, content hashing,
field truncation, feed parsing, and the collect/store workflow.
"""

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.ingestion.news_collector import (
    DEFAULT_POLL_INTERVAL_SECONDS,
    DEFAULT_RELIABILITY,
    MAX_BODY_LENGTH,
    MAX_TITLE_LENGTH,
    NewsCollector,
    generate_content_hash,
    strip_html,
    validate_feed_url,
)


# --- Test strip_html ---


class TestStripHtml:
    """Tests for HTML stripping utility."""

    def test_strip_basic_tags(self):
        assert strip_html("<p>Hello <b>world</b></p>") == "Hello world"

    def test_strip_empty_string(self):
        assert strip_html("") == ""

    def test_strip_no_html(self):
        assert strip_html("plain text") == "plain text"

    def test_decode_html_entities(self):
        assert strip_html("&amp; &lt; &gt; &quot;") == "& < > \""

    def test_normalize_whitespace(self):
        assert strip_html("<p>  Hello  </p>  <p>  World  </p>") == "Hello World"

    def test_strip_complex_html(self):
        html_input = '<div class="article"><h1>Title</h1><p>Body with <a href="link">link</a></p></div>'
        result = strip_html(html_input)
        assert "Title" in result
        assert "Body with" in result
        assert "link" in result
        assert "<" not in result
        assert ">" not in result


# --- Test generate_content_hash ---


class TestGenerateContentHash:
    """Tests for content hash generation."""

    def test_deterministic(self):
        h1 = generate_content_hash("title", "body", "http://example.com")
        h2 = generate_content_hash("title", "body", "http://example.com")
        assert h1 == h2

    def test_different_inputs_different_hash(self):
        h1 = generate_content_hash("title1", "body", "http://example.com")
        h2 = generate_content_hash("title2", "body", "http://example.com")
        assert h1 != h2

    def test_hash_length(self):
        h = generate_content_hash("title", "body", "url")
        assert len(h) == 64  # SHA-256 hex digest

    def test_none_values(self):
        h = generate_content_hash(None, None, None)
        assert len(h) == 64
        # Should be deterministic even with None values
        assert h == generate_content_hash(None, None, None)


# --- Test validate_feed_url ---


class TestValidateFeedUrl:
    """Tests for feed URL validation."""

    def test_valid_https_url(self):
        assert validate_feed_url("https://feeds.example.com/rss") is True

    def test_valid_http_url(self):
        assert validate_feed_url("http://example.com/feed.xml") is True

    def test_invalid_scheme(self):
        assert validate_feed_url("ftp://example.com/feed") is False

    def test_no_scheme(self):
        assert validate_feed_url("example.com/feed") is False

    def test_empty_string(self):
        assert validate_feed_url("") is False

    def test_no_netloc(self):
        assert validate_feed_url("http://") is False


# --- Test NewsCollector initialization ---


class TestNewsCollectorInit:
    """Tests for NewsCollector __init__ validation."""

    def test_valid_defaults(self):
        collector = NewsCollector(feed_url="https://example.com/rss")
        assert collector.feed_url == "https://example.com/rss"
        assert collector.poll_interval_seconds == DEFAULT_POLL_INTERVAL_SECONDS
        assert collector.source_reliability == DEFAULT_RELIABILITY

    def test_valid_custom_params(self):
        collector = NewsCollector(
            feed_url="https://example.com/rss",
            poll_interval_seconds=120,
            source_reliability=5,
        )
        assert collector.poll_interval_seconds == 120
        assert collector.source_reliability == 5

    def test_invalid_feed_url(self):
        with pytest.raises(ValueError, match="Invalid feed URL"):
            NewsCollector(feed_url="not-a-url")

    def test_poll_interval_too_low(self):
        with pytest.raises(ValueError, match="poll_interval_seconds must be >= 60"):
            NewsCollector(
                feed_url="https://example.com/rss",
                poll_interval_seconds=30,
            )

    def test_poll_interval_too_high(self):
        with pytest.raises(ValueError, match="poll_interval_seconds must be <= 3600"):
            NewsCollector(
                feed_url="https://example.com/rss",
                poll_interval_seconds=7200,
            )

    def test_reliability_too_low(self):
        with pytest.raises(ValueError, match="source_reliability must be between"):
            NewsCollector(
                feed_url="https://example.com/rss",
                source_reliability=0,
            )

    def test_reliability_too_high(self):
        with pytest.raises(ValueError, match="source_reliability must be between"):
            NewsCollector(
                feed_url="https://example.com/rss",
                source_reliability=6,
            )

    def test_min_valid_poll_interval(self):
        collector = NewsCollector(
            feed_url="https://example.com/rss",
            poll_interval_seconds=60,
        )
        assert collector.poll_interval_seconds == 60

    def test_max_valid_poll_interval(self):
        collector = NewsCollector(
            feed_url="https://example.com/rss",
            poll_interval_seconds=3600,
        )
        assert collector.poll_interval_seconds == 3600


# --- Test NewsCollector.collect ---


SAMPLE_RSS_FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Test Feed</title>
    <item>
      <title>Test Article &amp; More</title>
      <link>https://example.com/article/1</link>
      <description>&lt;p&gt;This is the &lt;b&gt;body&lt;/b&gt; text.&lt;/p&gt;</description>
      <pubDate>Mon, 15 Jan 2024 10:30:00 +0000</pubDate>
      <author>John Doe</author>
    </item>
    <item>
      <title>Second Article</title>
      <link>https://example.com/article/2</link>
      <description>Simple description without HTML</description>
      <pubDate>Tue, 16 Jan 2024 11:00:00 +0000</pubDate>
    </item>
  </channel>
</rss>
"""

SAMPLE_ATOM_FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Atom Feed</title>
  <entry>
    <title>Atom Article</title>
    <link rel="alternate" href="https://example.com/atom/1"/>
    <content type="html">&lt;p&gt;Atom content&lt;/p&gt;</content>
    <published>2024-01-15T10:30:00Z</published>
    <author><name>Jane Smith</name></author>
  </entry>
</feed>
"""


class TestNewsCollectorCollect:
    """Tests for the collect method."""

    @pytest.mark.asyncio
    async def test_collect_rss_feed(self):
        collector = NewsCollector(
            feed_url="https://example.com/rss",
            source_reliability=4,
        )

        # Mock the fetch_feed method
        collector.fetch_feed = AsyncMock(return_value=SAMPLE_RSS_FEED)

        records = await collector.collect()

        assert len(records) == 2

        # Check first record
        first = records[0]
        assert first.source_type == "news"
        assert first.source_identifier == "https://example.com/rss"
        assert first.title == "Test Article & More"  # XML parser decodes &amp; to &
        assert "body" in first.body_text.lower()
        assert "<p>" not in (first.body_text or "")  # HTML stripped
        assert first.source_url == "https://example.com/article/1"
        assert first.author == "John Doe"
        assert first.source_reliability == 4
        assert first.content_hash is not None
        assert len(first.content_hash) == 64
        assert first.publication_date is not None

    @pytest.mark.asyncio
    async def test_collect_atom_feed(self):
        collector = NewsCollector(
            feed_url="https://example.com/atom",
            source_reliability=3,
        )

        collector.fetch_feed = AsyncMock(return_value=SAMPLE_ATOM_FEED)

        records = await collector.collect()

        assert len(records) == 1
        record = records[0]
        assert record.title == "Atom Article"
        assert record.source_url == "https://example.com/atom/1"
        assert record.author == "Jane Smith"
        assert "Atom content" in (record.body_text or "")
        assert "<p>" not in (record.body_text or "")

    @pytest.mark.asyncio
    async def test_collect_empty_feed(self):
        collector = NewsCollector(feed_url="https://example.com/rss")
        empty_feed = b"""<?xml version="1.0"?>
        <rss version="2.0"><channel><title>Empty</title></channel></rss>
        """
        collector.fetch_feed = AsyncMock(return_value=empty_feed)

        records = await collector.collect()
        assert records == []

    @pytest.mark.asyncio
    async def test_collect_malformed_xml(self):
        collector = NewsCollector(feed_url="https://example.com/rss")
        collector.fetch_feed = AsyncMock(return_value=b"not xml at all <broken")

        records = await collector.collect()
        assert records == []

    @pytest.mark.asyncio
    async def test_title_truncation(self):
        long_title = "A" * 1000
        feed = f"""<?xml version="1.0"?>
        <rss version="2.0">
          <channel>
            <item>
              <title>{long_title}</title>
              <link>https://example.com/long</link>
              <description>Body</description>
            </item>
          </channel>
        </rss>
        """.encode()

        collector = NewsCollector(feed_url="https://example.com/rss")
        collector.fetch_feed = AsyncMock(return_value=feed)

        records = await collector.collect()
        assert len(records) == 1
        assert len(records[0].title) <= MAX_TITLE_LENGTH

    @pytest.mark.asyncio
    async def test_body_truncation(self):
        long_body = "B" * 200_000
        feed = f"""<?xml version="1.0"?>
        <rss version="2.0">
          <channel>
            <item>
              <title>Title</title>
              <link>https://example.com/long-body</link>
              <description>{long_body}</description>
            </item>
          </channel>
        </rss>
        """.encode()

        collector = NewsCollector(feed_url="https://example.com/rss")
        collector.fetch_feed = AsyncMock(return_value=feed)

        records = await collector.collect()
        assert len(records) == 1
        assert len(records[0].body_text) <= MAX_BODY_LENGTH

    @pytest.mark.asyncio
    async def test_source_reliability_assignment(self):
        collector = NewsCollector(
            feed_url="https://example.com/rss",
            source_reliability=5,
        )
        collector.fetch_feed = AsyncMock(return_value=SAMPLE_RSS_FEED)

        records = await collector.collect()
        for record in records:
            assert record.source_reliability == 5


# --- Test NewsCollector.store ---


class TestNewsCollectorStore:
    """Tests for the store method."""

    @pytest.mark.asyncio
    async def test_store_returns_ids(self):
        """Test that store returns IDs for new records."""
        collector = NewsCollector(feed_url="https://example.com/rss")
        collector.fetch_feed = AsyncMock(return_value=SAMPLE_RSS_FEED)

        records = await collector.collect()

        # Mock DB session
        mock_db = AsyncMock(spec=AsyncSession)
        # Simulate no duplicates found
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_db.execute = AsyncMock(return_value=mock_result)
        mock_db.commit = AsyncMock()
        mock_db.add = MagicMock()

        stored_ids = await collector.store(records, mock_db)

        assert len(stored_ids) == 2
        for sid in stored_ids:
            # Verify it's a valid UUID string
            uuid.UUID(sid)

    @pytest.mark.asyncio
    async def test_store_skips_duplicates(self):
        """Test that store skips records with existing content_hash."""
        collector = NewsCollector(feed_url="https://example.com/rss")
        collector.fetch_feed = AsyncMock(return_value=SAMPLE_RSS_FEED)

        records = await collector.collect()

        # Mock DB session - simulate first record already exists
        mock_db = AsyncMock(spec=AsyncSession)
        existing_uuid = uuid.uuid4()

        call_count = [0]

        async def mock_execute(stmt):
            result = MagicMock()
            if call_count[0] == 0:
                # First record: duplicate found
                result.scalar_one_or_none.return_value = existing_uuid
            else:
                # Second record: no duplicate
                result.scalar_one_or_none.return_value = None
            call_count[0] += 1
            return result

        mock_db.execute = mock_execute
        mock_db.commit = AsyncMock()
        mock_db.add = MagicMock()

        stored_ids = await collector.store(records, mock_db)

        # Only the second record should be stored
        assert len(stored_ids) == 1

    @pytest.mark.asyncio
    async def test_store_empty_list(self):
        """Test that store with empty list returns empty."""
        collector = NewsCollector(feed_url="https://example.com/rss")
        mock_db = AsyncMock(spec=AsyncSession)

        stored_ids = await collector.store([], mock_db)
        assert stored_ids == []


# --- Test publication date parsing ---


class TestPublicationDateParsing:
    """Tests for date parsing in feed items."""

    @pytest.mark.asyncio
    async def test_rss_date_parsing(self):
        collector = NewsCollector(feed_url="https://example.com/rss")
        collector.fetch_feed = AsyncMock(return_value=SAMPLE_RSS_FEED)

        records = await collector.collect()
        first = records[0]
        assert first.publication_date is not None
        assert first.publication_date.year == 2024
        assert first.publication_date.month == 1
        assert first.publication_date.day == 15

    @pytest.mark.asyncio
    async def test_missing_date_returns_none(self):
        feed = b"""<?xml version="1.0"?>
        <rss version="2.0">
          <channel>
            <item>
              <title>No Date</title>
              <link>https://example.com/nodate</link>
              <description>Body</description>
            </item>
          </channel>
        </rss>
        """
        collector = NewsCollector(feed_url="https://example.com/rss")
        collector.fetch_feed = AsyncMock(return_value=feed)

        records = await collector.collect()
        assert len(records) == 1
        assert records[0].publication_date is None
