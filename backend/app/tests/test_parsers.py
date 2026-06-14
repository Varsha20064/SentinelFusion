"""Unit tests for data format parsers.

Tests JSON, XML (RSS/Atom), CSV parsers and encoding detection.
"""

import importlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# We need to import the parsers sub-package directly without triggering
# the parent services __init__.py which depends on fastapi.
# We do this by importing the modules directly from their file paths.
_parsers_dir = Path(__file__).resolve().parent.parent / "services" / "parsers"

# Import using importlib.util to bypass package __init__.py chain
import importlib.util


def _load_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# Load encoding first (dependency of other modules)
_encoding_mod = _load_module(
    "app.services.parsers.encoding", _parsers_dir / "encoding.py"
)
detect_and_decode = _encoding_mod.detect_and_decode

# Patch the import target in the other modules
sys.modules["app.services.parsers"] = type(sys)("app.services.parsers")
sys.modules["app.services.parsers"].encoding = _encoding_mod
sys.modules["app.services.parsers"].detect_and_decode = detect_and_decode

# Now load the other parser modules
_json_mod = _load_module(
    "app.services.parsers.json_parser", _parsers_dir / "json_parser.py"
)
parse_json = _json_mod.parse_json

_xml_mod = _load_module(
    "app.services.parsers.xml_parser", _parsers_dir / "xml_parser.py"
)
parse_rss_feed = _xml_mod.parse_rss_feed

_csv_mod = _load_module(
    "app.services.parsers.csv_parser", _parsers_dir / "csv_parser.py"
)
parse_csv = _csv_mod.parse_csv


# ============================================================================
# Encoding Detection Tests
# ============================================================================


class TestDetectAndDecode:
    """Tests for encoding detection and decoding."""

    def test_empty_bytes(self):
        result = detect_and_decode(b"")
        assert result == ""

    def test_utf8_bytes(self):
        text = "Hello, World! Héllo café"
        raw = text.encode("utf-8")
        result = detect_and_decode(raw)
        assert result == text

    def test_ascii_bytes(self):
        text = "Hello, ASCII World"
        raw = text.encode("ascii")
        result = detect_and_decode(raw)
        assert result == text

    def test_latin1_bytes(self):
        # Bytes that are valid latin-1 but not valid UTF-8
        raw = b"\xff\xfe"  # Invalid UTF-8 but valid latin-1
        result = detect_and_decode(raw)
        # Should succeed without raising
        assert isinstance(result, str)
        assert len(result) > 0

    def test_utf8_with_bom(self):
        text = "Hello BOM"
        raw = b"\xef\xbb\xbf" + text.encode("utf-8")
        result = detect_and_decode(raw)
        # BOM may be included in UTF-8 decode
        assert "Hello BOM" in result


# ============================================================================
# JSON Parser Tests
# ============================================================================


class TestParseJson:
    """Tests for JSON parsing with schema validation."""

    def test_valid_json_with_all_fields(self):
        data = {
            "source_identifier": "news-feed-1",
            "timestamp": "2024-01-15T10:30:00Z",
            "raw_content": "Breaking news: test event occurred.",
            "title": "Test Article",
            "author": "Test Author",
        }
        result = parse_json(json.dumps(data))
        assert result.success is True
        assert result.data == data
        assert result.error is None

    def test_valid_json_required_fields_only(self):
        data = {
            "source_identifier": "social-media-1",
            "timestamp": "2024-01-15T10:30:00+00:00",
            "raw_content": {"text": "Post content here"},
        }
        result = parse_json(json.dumps(data))
        assert result.success is True
        assert result.data == data

    def test_invalid_json_syntax(self):
        result = parse_json("{invalid json")
        assert result.success is False
        assert result.error is not None
        assert "Invalid JSON syntax" in result.error.message

    def test_missing_required_field(self):
        data = {
            "source_identifier": "test",
            "raw_content": "content",
            # missing timestamp
        }
        result = parse_json(json.dumps(data))
        assert result.success is False
        assert "Missing required field" in result.error.message
        assert "timestamp" in result.error.message

    def test_null_required_field(self):
        data = {
            "source_identifier": None,
            "timestamp": "2024-01-15T10:30:00Z",
            "raw_content": "content",
        }
        result = parse_json(json.dumps(data))
        assert result.success is False
        assert "cannot be null" in result.error.message

    def test_invalid_timestamp_format(self):
        data = {
            "source_identifier": "test",
            "timestamp": "not-a-date",
            "raw_content": "content",
        }
        result = parse_json(json.dumps(data))
        assert result.success is False
        assert "invalid ISO format" in result.error.message

    def test_invalid_field_type(self):
        data = {
            "source_identifier": 123,  # should be string
            "timestamp": "2024-01-15T10:30:00Z",
            "raw_content": "content",
        }
        result = parse_json(json.dumps(data))
        assert result.success is False
        assert "invalid type" in result.error.message

    def test_json_array_rejected(self):
        result = parse_json("[1, 2, 3]")
        assert result.success is False
        assert "Expected JSON object" in result.error.message

    def test_bytes_input(self):
        data = {
            "source_identifier": "test",
            "timestamp": "2024-01-15T10:30:00Z",
            "raw_content": "content",
        }
        raw_bytes = json.dumps(data).encode("utf-8")
        result = parse_json(raw_bytes)
        assert result.success is True
        assert result.data == data

    def test_empty_input(self):
        result = parse_json("")
        assert result.success is False

    def test_raw_content_as_dict(self):
        data = {
            "source_identifier": "test",
            "timestamp": "2024-01-15T10:30:00Z",
            "raw_content": {"nested": "object", "with": ["array"]},
        }
        result = parse_json(json.dumps(data))
        assert result.success is True

    def test_raw_content_as_list(self):
        data = {
            "source_identifier": "test",
            "timestamp": "2024-01-15T10:30:00Z",
            "raw_content": ["item1", "item2"],
        }
        result = parse_json(json.dumps(data))
        assert result.success is True


# ============================================================================
# XML (RSS/Atom) Parser Tests
# ============================================================================


class TestParseRssFeed:
    """Tests for RSS/Atom XML feed parsing."""

    def test_valid_rss_feed(self):
        rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0">
            <channel>
                <title>Test Feed</title>
                <item>
                    <title>Article 1</title>
                    <link>https://example.com/article1</link>
                    <description>Description of article 1</description>
                    <pubDate>Mon, 15 Jan 2024 10:30:00 GMT</pubDate>
                    <author>author@example.com</author>
                </item>
                <item>
                    <title>Article 2</title>
                    <link>https://example.com/article2</link>
                    <description>Description of article 2</description>
                    <pubDate>Tue, 16 Jan 2024 11:00:00 GMT</pubDate>
                </item>
            </channel>
        </rss>"""

        result = parse_rss_feed(rss_xml)
        assert result.success is True
        assert len(result.items) == 2
        assert result.items[0]["title"] == "Article 1"
        assert result.items[0]["link"] == "https://example.com/article1"
        assert result.items[0]["description"] == "Description of article 1"
        assert result.items[0]["pub_date"] == "Mon, 15 Jan 2024 10:30:00 GMT"
        assert result.items[0]["author"] == "author@example.com"
        assert result.items[1]["title"] == "Article 2"
        assert result.items[1]["author"] is None

    def test_valid_atom_feed(self):
        atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
            <title>Test Atom Feed</title>
            <entry>
                <title>Atom Entry 1</title>
                <link rel="alternate" href="https://example.com/entry1"/>
                <summary>Summary of entry 1</summary>
                <published>2024-01-15T10:30:00Z</published>
                <author>
                    <name>John Doe</name>
                </author>
            </entry>
        </feed>"""

        result = parse_rss_feed(atom_xml)
        assert result.success is True
        assert len(result.items) == 1
        assert result.items[0]["title"] == "Atom Entry 1"
        assert result.items[0]["link"] == "https://example.com/entry1"
        assert result.items[0]["pub_date"] == "2024-01-15T10:30:00Z"
        assert result.items[0]["author"] == "John Doe"

    def test_malformed_xml(self):
        result = parse_rss_feed("<rss><channel><item><title>Unclosed")
        assert result.success is False
        assert "Malformed XML" in result.error.message

    def test_empty_input(self):
        result = parse_rss_feed("")
        assert result.success is False
        assert "Empty XML input" in result.error.message

    def test_unrecognized_format(self):
        xml = """<?xml version="1.0"?>
        <html><body>Not a feed</body></html>"""
        result = parse_rss_feed(xml)
        assert result.success is False
        assert "Unrecognized feed format" in result.error.message

    def test_rss_with_dc_creator(self):
        rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0" xmlns:dc="http://purl.org/dc/elements/1.1/">
            <channel>
                <title>Test Feed</title>
                <item>
                    <title>Article with DC Creator</title>
                    <link>https://example.com/article</link>
                    <description>Test</description>
                    <dc:creator>Jane Smith</dc:creator>
                </item>
            </channel>
        </rss>"""

        result = parse_rss_feed(rss_xml)
        assert result.success is True
        assert result.items[0]["author"] == "Jane Smith"

    def test_bytes_input(self):
        rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0">
            <channel>
                <title>Test</title>
                <item>
                    <title>Byte Article</title>
                    <link>https://example.com/byte</link>
                    <description>Bytes test</description>
                </item>
            </channel>
        </rss>"""
        result = parse_rss_feed(rss_xml.encode("utf-8"))
        assert result.success is True
        assert len(result.items) == 1

    def test_empty_feed(self):
        rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0">
            <channel>
                <title>Empty Feed</title>
            </channel>
        </rss>"""
        result = parse_rss_feed(rss_xml)
        assert result.success is True
        assert len(result.items) == 0


# ============================================================================
# CSV Parser Tests
# ============================================================================


class TestParseCsv:
    """Tests for CSV parsing with column count validation."""

    def test_valid_csv(self):
        csv_data = "name,age,city\nAlice,30,New York\nBob,25,London"
        result = parse_csv(csv_data)
        assert result.success is True
        assert result.total_records == 2
        assert result.records[0] == {"name": "Alice", "age": "30", "city": "New York"}
        assert result.records[1] == {"name": "Bob", "age": "25", "city": "London"}

    def test_expected_columns_match(self):
        csv_data = "name,age,city\nAlice,30,New York\nBob,25,London"
        result = parse_csv(csv_data, expected_columns=3)
        assert result.success is True
        assert result.total_records == 2
        assert result.total_rejected == 0

    def test_expected_columns_header_mismatch(self):
        csv_data = "name,age,city\nAlice,30,New York"
        result = parse_csv(csv_data, expected_columns=4)
        assert result.success is False
        assert "Header row" in result.error.message

    def test_row_column_mismatch_rejected(self):
        csv_data = "name,age,city\nAlice,30,New York\nBob,25\nCharlie,35,Paris"
        result = parse_csv(csv_data)
        assert result.success is True
        assert result.total_records == 2
        assert result.total_rejected == 1
        assert result.rejected_rows[0]["row_number"] == 3
        assert result.rejected_rows[0]["actual_columns"] == 2

    def test_extra_columns_rejected(self):
        csv_data = "name,age\nAlice,30\nBob,25,extra"
        result = parse_csv(csv_data)
        assert result.success is True
        assert result.total_records == 1
        assert result.total_rejected == 1

    def test_empty_input(self):
        result = parse_csv("")
        assert result.success is False
        assert "Empty CSV input" in result.error.message

    def test_bytes_input(self):
        csv_data = "name,age\nAlice,30\nBob,25"
        result = parse_csv(csv_data.encode("utf-8"))
        assert result.success is True
        assert result.total_records == 2

    def test_skip_empty_rows(self):
        csv_data = "name,age\nAlice,30\n\nBob,25"
        result = parse_csv(csv_data)
        assert result.success is True
        assert result.total_records == 2

    def test_header_only(self):
        csv_data = "name,age,city"
        result = parse_csv(csv_data)
        assert result.success is True
        assert result.total_records == 0

    def test_with_expected_columns_validation(self):
        csv_data = "source,timestamp,content\nfeed-1,2024-01-15,article text\nfeed-2,2024-01-16"
        result = parse_csv(csv_data, expected_columns=3)
        assert result.success is True
        assert result.total_records == 1
        assert result.total_rejected == 1
        # Valid row
        assert result.records[0]["source"] == "feed-1"
        assert result.records[0]["timestamp"] == "2024-01-15"
        assert result.records[0]["content"] == "article text"
