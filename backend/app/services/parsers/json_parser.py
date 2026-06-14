"""JSON parser with schema validation for ingested records.

Parses JSON data and validates against the expected schema for SentinelFusion
ingested records. Handles invalid JSON syntax gracefully without crashing.
"""

import json
import logging
from datetime import datetime
from typing import Any

from .encoding import detect_and_decode

logger = logging.getLogger(__name__)

# Schema definition for ingested records.
# Required fields: source_identifier, timestamp, raw_content
INGESTED_RECORD_SCHEMA = {
    "required_fields": ["source_identifier", "timestamp", "raw_content"],
    "optional_fields": ["title", "body_text", "author", "source_url", "entities"],
    "field_types": {
        "source_identifier": str,
        "timestamp": str,
        "raw_content": (str, dict, list),
        "title": str,
        "body_text": str,
        "author": str,
        "source_url": str,
        "entities": list,
    },
}


class ParseError:
    """Represents a parsing error with context."""

    def __init__(self, message: str, raw_input_ref: str | None = None):
        self.message = message
        self.raw_input_ref = raw_input_ref

    def __repr__(self) -> str:
        return f"ParseError(message={self.message!r}, raw_input_ref={self.raw_input_ref!r})"


class ParseResult:
    """Result of a JSON parse operation."""

    def __init__(
        self,
        success: bool,
        data: dict[str, Any] | None = None,
        error: ParseError | None = None,
    ):
        self.success = success
        self.data = data
        self.error = error

    def __repr__(self) -> str:
        if self.success:
            return f"ParseResult(success=True, data={self.data!r})"
        return f"ParseResult(success=False, error={self.error!r})"


def _validate_schema(data: dict[str, Any]) -> list[str]:
    """Validate parsed JSON data against the ingested record schema.

    Args:
        data: Parsed JSON dictionary to validate.

    Returns:
        List of validation error messages. Empty if valid.
    """
    errors: list[str] = []

    # Check required fields
    for field in INGESTED_RECORD_SCHEMA["required_fields"]:
        if field not in data:
            errors.append(f"Missing required field: '{field}'")
        elif data[field] is None:
            errors.append(f"Required field '{field}' cannot be null")

    # Check field types for present fields
    for field, value in data.items():
        if field in INGESTED_RECORD_SCHEMA["field_types"] and value is not None:
            expected_type = INGESTED_RECORD_SCHEMA["field_types"][field]
            if not isinstance(value, expected_type):
                errors.append(
                    f"Field '{field}' has invalid type: expected "
                    f"{expected_type}, got {type(value).__name__}"
                )

    # Validate timestamp format if present
    if "timestamp" in data and data["timestamp"] is not None:
        try:
            datetime.fromisoformat(data["timestamp"].replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            errors.append(
                f"Field 'timestamp' has invalid ISO format: '{data['timestamp']}'"
            )

    return errors


def parse_json(raw: str | bytes) -> ParseResult:
    """Parse JSON input with schema validation.

    Parses JSON content and validates it against the expected ingested record
    schema. Handles invalid JSON syntax gracefully by returning an error result
    instead of raising exceptions.

    Args:
        raw: JSON content as string or bytes.

    Returns:
        ParseResult with success=True and parsed data, or success=False with error details.
    """
    # Decode bytes if necessary
    if isinstance(raw, bytes):
        try:
            text = detect_and_decode(raw)
        except Exception as e:
            error = ParseError(
                message=f"Encoding detection failed: {e}",
                raw_input_ref=repr(raw[:100]) if raw else None,
            )
            logger.error(
                "JSON parsing failed: encoding detection error. raw_input_ref=%s",
                error.raw_input_ref,
            )
            return ParseResult(success=False, error=error)
    else:
        text = raw

    # Attempt JSON parsing
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        error = ParseError(
            message=f"Invalid JSON syntax: {e}",
            raw_input_ref=repr(text[:200]) if text else None,
        )
        logger.error(
            "JSON parsing failed: invalid syntax. raw_input_ref=%s, error=%s",
            error.raw_input_ref,
            str(e),
        )
        return ParseResult(success=False, error=error)
    except Exception as e:
        error = ParseError(
            message=f"Unexpected error during JSON parsing: {e}",
            raw_input_ref=repr(text[:200]) if text else None,
        )
        logger.error(
            "JSON parsing failed: unexpected error. raw_input_ref=%s, error=%s",
            error.raw_input_ref,
            str(e),
        )
        return ParseResult(success=False, error=error)

    # Validate that parsed content is a dictionary
    if not isinstance(data, dict):
        error = ParseError(
            message=f"Expected JSON object (dict), got {type(data).__name__}",
            raw_input_ref=repr(text[:200]) if text else None,
        )
        logger.error(
            "JSON parsing failed: not a JSON object. raw_input_ref=%s",
            error.raw_input_ref,
        )
        return ParseResult(success=False, error=error)

    # Validate against schema
    validation_errors = _validate_schema(data)
    if validation_errors:
        error = ParseError(
            message=f"Schema validation failed: {'; '.join(validation_errors)}",
            raw_input_ref=repr(text[:200]) if text else None,
        )
        logger.error(
            "JSON schema validation failed: %s. raw_input_ref=%s",
            error.message,
            error.raw_input_ref,
        )
        return ParseResult(success=False, error=error)

    return ParseResult(success=True, data=data)
