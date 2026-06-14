"""Batch processing with consecutive failure tracking.

Processes batches of raw records through the appropriate parser, tracking
consecutive failures and halting the batch if failures exceed a threshold.
Per-record errors are logged with raw input references.

Requirements:
    - 13.5: Reject individual malformed records, log parsing error with raw input
            reference, continue processing remaining records.
    - 13.6: Halt batch after 1,000 consecutive parsing failures and emit error
            notification indicating batch-level failure.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from .csv_parser import CsvParseResult, parse_csv
from .json_parser import ParseResult, parse_json
from .xml_parser import XmlParseResult, parse_rss_feed

logger = logging.getLogger(__name__)

# Default threshold for consecutive failures before halting a batch
DEFAULT_CONSECUTIVE_FAILURE_THRESHOLD = 1000


@dataclass
class RawRecord:
    """Represents a raw record to be parsed.

    Attributes:
        record_id: Unique identifier for this raw record.
        content: The raw content (string or bytes) to be parsed.
        metadata: Optional metadata associated with the record.
    """

    record_id: str
    content: str | bytes
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RecordError:
    """Details of a single record parsing failure.

    Attributes:
        record_id: Identifier of the failed record.
        error_message: Description of the parsing failure.
        raw_input_ref: Reference to the raw input that caused the failure
                       (truncated for logging purposes).
    """

    record_id: str
    error_message: str
    raw_input_ref: str


@dataclass
class BatchResult:
    """Result of batch processing.

    Attributes:
        total_processed: Total number of records attempted.
        total_success: Number of records parsed successfully.
        total_failed: Number of records that failed parsing.
        halted: Whether the batch was halted due to consecutive failures.
        halt_reason: Explanation of why the batch was halted (None if not halted).
        errors: List of per-record error details.
        successful_records: List of successfully parsed data records.
    """

    total_processed: int = 0
    total_success: int = 0
    total_failed: int = 0
    halted: bool = False
    halt_reason: str | None = None
    errors: list[RecordError] = field(default_factory=list)
    successful_records: list[dict[str, Any]] = field(default_factory=list)


class BatchProcessor:
    """Processes batches of raw records through parsers with failure tracking.

    Tracks consecutive parsing failures and halts the batch when the threshold
    is exceeded (default: 1,000 consecutive failures). Each individual failure
    is logged with the raw input reference. On batch halt, an error notification
    is emitted via logging (and optionally a callback).

    Args:
        consecutive_failure_threshold: Number of consecutive failures before
            halting the batch. Defaults to 1,000.
        on_batch_halt: Optional callback invoked when the batch is halted.
            Receives the BatchResult at the point of halting.
    """

    def __init__(
        self,
        consecutive_failure_threshold: int = DEFAULT_CONSECUTIVE_FAILURE_THRESHOLD,
        on_batch_halt: Callable[["BatchResult"], None] | None = None,
    ):
        if consecutive_failure_threshold < 1:
            raise ValueError(
                "consecutive_failure_threshold must be at least 1, "
                f"got {consecutive_failure_threshold}"
            )
        self.consecutive_failure_threshold = consecutive_failure_threshold
        self.on_batch_halt = on_batch_halt

    def process_batch(
        self,
        records: list[RawRecord],
        parser_type: str,
    ) -> BatchResult:
        """Process a batch of raw records using the specified parser.

        Iterates through each record, parses it with the appropriate parser,
        and tracks consecutive failures. If consecutive failures reach the
        threshold, processing is halted and an error notification is emitted.

        Args:
            records: List of raw records to process.
            parser_type: The parser to use. One of 'json', 'xml', 'csv'.

        Returns:
            BatchResult containing processing statistics and error details.

        Raises:
            ValueError: If an unsupported parser_type is provided.
        """
        supported_parsers = ("json", "xml", "csv")
        if parser_type not in supported_parsers:
            raise ValueError(
                f"Unsupported parser_type: '{parser_type}'. "
                f"Must be one of: {supported_parsers}"
            )

        result = BatchResult()
        consecutive_failures = 0

        for record in records:
            result.total_processed += 1

            # Parse the individual record
            parse_success, parsed_data, error_message, raw_input_ref = (
                self._parse_record(record, parser_type)
            )

            if parse_success:
                # Reset consecutive failure counter on success
                consecutive_failures = 0
                result.total_success += 1
                result.successful_records.append(parsed_data)
            else:
                # Track failure
                consecutive_failures += 1
                result.total_failed += 1

                # Log per-record error with raw input reference (Req 13.5)
                record_error = RecordError(
                    record_id=record.record_id,
                    error_message=error_message,
                    raw_input_ref=raw_input_ref,
                )
                result.errors.append(record_error)

                logger.error(
                    "Batch parse failure: record_id=%s, error=%s, raw_input_ref=%s",
                    record.record_id,
                    error_message,
                    raw_input_ref,
                )

                # Check if consecutive failures exceed threshold (Req 13.6)
                if consecutive_failures >= self.consecutive_failure_threshold:
                    halt_reason = (
                        f"Batch halted: {consecutive_failures} consecutive parsing "
                        f"failures exceeded threshold of "
                        f"{self.consecutive_failure_threshold}. "
                        f"Last failed record: {record.record_id}"
                    )
                    result.halted = True
                    result.halt_reason = halt_reason

                    # Emit error notification via logging
                    logger.critical(
                        "BATCH HALT NOTIFICATION: %s. "
                        "total_processed=%d, total_success=%d, total_failed=%d",
                        halt_reason,
                        result.total_processed,
                        result.total_success,
                        result.total_failed,
                    )

                    # Invoke optional callback for external notification
                    if self.on_batch_halt is not None:
                        try:
                            self.on_batch_halt(result)
                        except Exception as cb_err:
                            logger.error(
                                "on_batch_halt callback raised an exception: %s",
                                cb_err,
                            )

                    # Stop processing remaining records
                    break

        return result

    def _parse_record(
        self,
        record: RawRecord,
        parser_type: str,
    ) -> tuple[bool, dict[str, Any] | None, str, str]:
        """Parse a single record using the specified parser.

        Args:
            record: The raw record to parse.
            parser_type: Parser type ('json', 'xml', 'csv').

        Returns:
            Tuple of (success, parsed_data, error_message, raw_input_ref).
            On success, error_message and raw_input_ref are empty strings.
        """
        # Generate raw input reference (truncated for logging)
        raw_ref = self._get_raw_input_ref(record)

        try:
            if parser_type == "json":
                return self._parse_json_record(record, raw_ref)
            elif parser_type == "xml":
                return self._parse_xml_record(record, raw_ref)
            elif parser_type == "csv":
                return self._parse_csv_record(record, raw_ref)
            else:
                return (False, None, f"Unknown parser type: {parser_type}", raw_ref)
        except Exception as e:
            error_msg = f"Unexpected error parsing record: {e}"
            logger.error(
                "Unexpected parse error: record_id=%s, parser=%s, error=%s",
                record.record_id,
                parser_type,
                str(e),
            )
            return (False, None, error_msg, raw_ref)

    def _parse_json_record(
        self,
        record: RawRecord,
        raw_ref: str,
    ) -> tuple[bool, dict[str, Any] | None, str, str]:
        """Parse a single record as JSON."""
        result: ParseResult = parse_json(record.content)

        if result.success:
            return (True, result.data, "", "")
        else:
            error_msg = result.error.message if result.error else "Unknown JSON error"
            error_raw_ref = (
                result.error.raw_input_ref if result.error else raw_ref
            )
            return (False, None, error_msg, error_raw_ref or raw_ref)

    def _parse_xml_record(
        self,
        record: RawRecord,
        raw_ref: str,
    ) -> tuple[bool, dict[str, Any] | None, str, str]:
        """Parse a single record as XML (RSS/Atom feed)."""
        result: XmlParseResult = parse_rss_feed(record.content)

        if result.success:
            # Return parsed items as dictionary data
            return (True, {"items": result.items}, "", "")
        else:
            error_msg = result.error.message if result.error else "Unknown XML error"
            error_raw_ref = (
                result.error.raw_input_ref if result.error else raw_ref
            )
            return (False, None, error_msg, error_raw_ref or raw_ref)

    def _parse_csv_record(
        self,
        record: RawRecord,
        raw_ref: str,
    ) -> tuple[bool, dict[str, Any] | None, str, str]:
        """Parse a single record as CSV."""
        result: CsvParseResult = parse_csv(record.content)

        if result.success:
            return (True, {"records": result.records}, "", "")
        else:
            error_msg = result.error.message if result.error else "Unknown CSV error"
            error_raw_ref = (
                result.error.raw_input_ref if result.error else raw_ref
            )
            return (False, None, error_msg, error_raw_ref or raw_ref)

    @staticmethod
    def _get_raw_input_ref(record: RawRecord) -> str:
        """Generate a truncated raw input reference for logging.

        Args:
            record: The raw record.

        Returns:
            A truncated string representation of the raw content (max 200 chars).
        """
        content = record.content
        if isinstance(content, bytes):
            ref = repr(content[:200])
        elif isinstance(content, str):
            ref = repr(content[:200])
        else:
            ref = repr(str(content)[:200])
        return ref
