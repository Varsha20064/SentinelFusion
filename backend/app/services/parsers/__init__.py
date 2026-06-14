"""SentinelFusion data format parsers.

This package provides parsers for JSON, XML (RSS/Atom), and CSV formats
used in the data ingestion pipeline. All parsers handle encoding detection
and graceful error handling for malformed input. The batch processor
coordinates parsing of record batches with consecutive failure tracking.

Modules:
    - json_parser: JSON parsing with schema validation
    - xml_parser: RSS/Atom XML feed parsing
    - csv_parser: CSV parsing with column count validation
    - encoding: Encoding detection and UTF-8 decoding utilities
    - batch_processor: Batch processing with failure tracking and halt logic
"""

from .batch_processor import (
    BatchProcessor,
    BatchResult,
    RawRecord,
    RecordError,
)
from .csv_parser import CsvParseError, CsvParseResult, parse_csv
from .encoding import detect_and_decode
from .json_parser import (
    INGESTED_RECORD_SCHEMA,
    ParseError,
    ParseResult,
    parse_json,
)
from .xml_parser import XmlParseError, XmlParseResult, parse_rss_feed

__all__ = [
    # Batch processor
    "BatchProcessor",
    "BatchResult",
    "RawRecord",
    "RecordError",
    # Encoding
    "detect_and_decode",
    # JSON parser
    "INGESTED_RECORD_SCHEMA",
    "ParseError",
    "ParseResult",
    "parse_json",
    # XML parser
    "XmlParseError",
    "XmlParseResult",
    "parse_rss_feed",
    # CSV parser
    "CsvParseError",
    "CsvParseResult",
    "parse_csv",
]
