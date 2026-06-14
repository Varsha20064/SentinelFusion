"""Serialization utilities for internal data models.

Implements JSON serialization to UTF-8 with payload size enforcement
and round-trip fidelity verification per Requirements 13.2 and 13.4.
"""

import json

from pydantic import BaseModel

# Maximum serialized payload size: 5MB (Requirement 13.2)
MAX_PAYLOAD_SIZE: int = 5 * 1024 * 1024  # 5,242,880 bytes


class PayloadTooLargeError(Exception):
    """Raised when serialized payload exceeds the maximum allowed size."""

    def __init__(self, actual_size: int, max_size: int = MAX_PAYLOAD_SIZE) -> None:
        self.actual_size = actual_size
        self.max_size = max_size
        super().__init__(
            f"Serialized payload size ({actual_size} bytes) exceeds "
            f"maximum allowed size ({max_size} bytes)"
        )


class RoundTripError(Exception):
    """Raised when round-trip serialization fidelity check fails."""

    def __init__(self, field: str, original: object, reparsed: object) -> None:
        self.field = field
        self.original = original
        self.reparsed = reparsed
        super().__init__(
            f"Round-trip fidelity failure on field '{field}': "
            f"original={original!r}, reparsed={reparsed!r}"
        )


def serialize_to_json(model: BaseModel) -> bytes:
    """Serialize a Pydantic model to UTF-8 encoded JSON bytes.

    Uses Pydantic's model serialization with ISO 8601 datetime formatting
    to ensure consistent output suitable for API responses and inter-service
    communication.

    Args:
        model: A Pydantic BaseModel instance to serialize.

    Returns:
        UTF-8 encoded JSON bytes representation of the model.

    Raises:
        PayloadTooLargeError: If the serialized output exceeds MAX_PAYLOAD_SIZE.
    """
    json_str = model.model_dump_json()
    data = json_str.encode("utf-8")

    if len(data) > MAX_PAYLOAD_SIZE:
        raise PayloadTooLargeError(actual_size=len(data))

    return data


def validate_payload_size(data: bytes) -> bool:
    """Check if serialized data is within the 5MB payload size limit.

    Args:
        data: The serialized bytes to check.

    Returns:
        True if the data is within the allowed size limit, False otherwise.
    """
    return len(data) <= MAX_PAYLOAD_SIZE


def verify_round_trip(model: BaseModel) -> bool:
    """Verify round-trip serialization fidelity for a Pydantic model.

    Serializes the model to JSON, parses it back, and verifies that all
    field names, values, and data types are identical. Key ordering and
    insignificant whitespace differences are disregarded per Requirement 13.4.

    Args:
        model: A Pydantic BaseModel instance to verify.

    Returns:
        True if round-trip produces identical output.

    Raises:
        RoundTripError: If any field differs after round-trip serialization.
    """
    # Serialize to JSON bytes
    json_bytes = serialize_to_json(model)

    # Parse back from JSON
    json_str = json_bytes.decode("utf-8")
    parsed_data = json.loads(json_str)

    # Re-create model from parsed data
    reparsed_model = model.__class__.model_validate(parsed_data)

    # Re-serialize the reparsed model
    reparsed_json_bytes = serialize_to_json(reparsed_model)
    reparsed_json_str = reparsed_json_bytes.decode("utf-8")
    reparsed_data = json.loads(reparsed_json_str)

    # Compare field-by-field (disregarding key ordering)
    original_data = json.loads(json_str)

    if original_data != reparsed_data:
        # Find the specific field that differs for error reporting
        for key in original_data:
            if key not in reparsed_data:
                raise RoundTripError(field=key, original=original_data[key], reparsed=None)
            if original_data[key] != reparsed_data[key]:
                raise RoundTripError(
                    field=key,
                    original=original_data[key],
                    reparsed=reparsed_data[key],
                )
        for key in reparsed_data:
            if key not in original_data:
                raise RoundTripError(field=key, original=None, reparsed=reparsed_data[key])

    return True
