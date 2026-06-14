"""CSV parser with column count validation.

Parses CSV data with support for column count validation. Rejects individual
records with mismatched column counts, logs the error, and continues processing.
"""

import csv
import io
import logging
from typing import Any

from .encoding import detect_and_decode

logger = logging.getLogger(__name__)


class CsvParseError:
    """Represents a CSV parsing error with context."""

    def __init__(self, message: str, raw_input_ref: str | None = None):
        self.message = message
        self.raw_input_ref = raw_input_ref

    def __repr__(self) -> str:
        return f"CsvParseError(message={self.message!r})"


class CsvParseResult:
    """Result of a CSV parse operation."""

    def __init__(
        self,
        success: bool,
        records: list[dict[str, Any]] | None = None,
        error: CsvParseError | None = None,
        rejected_rows: list[dict[str, Any]] | None = None,
    ):
        self.success = success
        self.records = records or []
        self.error = error
        self.rejected_rows = rejected_rows or []

    @property
    def total_records(self) -> int:
        """Total number of successfully parsed records."""
        return len(self.records)

    @property
    def total_rejected(self) -> int:
        """Total number of rejected rows."""
        return len(self.rejected_rows)

    def __repr__(self) -> str:
        if self.success:
            return (
                f"CsvParseResult(success=True, records={self.total_records}, "
                f"rejected={self.total_rejected})"
            )
        return f"CsvParseResult(success=False, error={self.error!r})"


def parse_csv(
    raw: str | bytes,
    expected_columns: int | None = None,
) -> CsvParseResult:
    """Parse CSV data with optional column count validation.

    Parses CSV content, using the first row as column headers. If
    expected_columns is provided, validates that each row has the expected
    number of columns. Rows with mismatched column counts are rejected
    individually with logging; processing continues for remaining rows.

    Args:
        raw: CSV content as string or bytes.
        expected_columns: Expected number of columns per row. If None,
            column count is inferred from the header row.

    Returns:
        CsvParseResult with parsed records and any rejected rows.
    """
    # Decode bytes if necessary
    if isinstance(raw, bytes):
        try:
            text = detect_and_decode(raw)
        except Exception as e:
            error = CsvParseError(
                message=f"Encoding detection failed: {e}",
                raw_input_ref=repr(raw[:100]) if raw else None,
            )
            logger.error("CSV parsing failed: encoding detection error. error=%s", str(e))
            return CsvParseResult(success=False, error=error)
    else:
        text = raw

    if not text or not text.strip():
        return CsvParseResult(
            success=False,
            error=CsvParseError(message="Empty CSV input"),
        )

    try:
        reader = csv.reader(io.StringIO(text))
        rows = list(reader)
    except csv.Error as e:
        error = CsvParseError(
            message=f"CSV parsing error: {e}",
            raw_input_ref=repr(text[:200]) if text else None,
        )
        logger.error(
            "CSV parsing failed: csv library error. raw_input_ref=%s, error=%s",
            error.raw_input_ref,
            str(e),
        )
        return CsvParseResult(success=False, error=error)
    except Exception as e:
        error = CsvParseError(
            message=f"Unexpected error during CSV parsing: {e}",
            raw_input_ref=repr(text[:200]) if text else None,
        )
        logger.error("CSV parsing failed: unexpected error. error=%s", str(e))
        return CsvParseResult(success=False, error=error)

    if not rows:
        return CsvParseResult(
            success=False,
            error=CsvParseError(message="CSV contains no rows"),
        )

    # First row is treated as headers
    headers = rows[0]
    header_count = len(headers)

    # Determine effective expected column count
    effective_expected = expected_columns if expected_columns is not None else header_count

    # Validate header row column count against expected_columns if provided
    if expected_columns is not None and header_count != expected_columns:
        error = CsvParseError(
            message=(
                f"Header row has {header_count} columns, "
                f"expected {expected_columns}"
            ),
            raw_input_ref=repr(text[:200]) if text else None,
        )
        logger.error(
            "CSV parsing failed: header column count mismatch. "
            "header_count=%d, expected=%d",
            header_count,
            expected_columns,
        )
        return CsvParseResult(success=False, error=error)

    records: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []

    for row_idx, row in enumerate(rows[1:], start=2):
        # Skip empty rows
        if not row or all(cell.strip() == "" for cell in row):
            continue

        row_col_count = len(row)

        if row_col_count != effective_expected:
            rejection_info = {
                "row_number": row_idx,
                "expected_columns": effective_expected,
                "actual_columns": row_col_count,
                "raw_row": row,
            }
            rejected_rows.append(rejection_info)
            logger.warning(
                "CSV record rejected: column count mismatch at row %d. "
                "expected=%d, actual=%d, raw_row=%r",
                row_idx,
                effective_expected,
                row_col_count,
                row,
            )
            continue

        # Create record dict using headers as keys
        record = {}
        for col_idx, header in enumerate(headers):
            if col_idx < len(row):
                record[header] = row[col_idx]
            else:
                record[header] = None
        records.append(record)

    return CsvParseResult(
        success=True,
        records=records,
        rejected_rows=rejected_rows,
    )
