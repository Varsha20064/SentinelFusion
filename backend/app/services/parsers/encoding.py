"""Encoding detection and decoding utilities.

Handles character encoding detection for raw bytes input, defaulting to
UTF-8 when encoding is undeclared or unsupported.
"""

import logging

logger = logging.getLogger(__name__)


def detect_and_decode(raw: bytes) -> str:
    """Detect encoding of raw bytes and decode to string.

    Attempts UTF-8 decoding first. If that fails, attempts common encodings.
    Defaults to UTF-8 with error replacement when encoding is undeclared or
    unsupported, logging a warning about the encoding assumption.

    Args:
        raw: Raw bytes to decode.

    Returns:
        Decoded string content.
    """
    if not raw:
        return ""

    # Try UTF-8 first (most common and preferred)
    try:
        return raw.decode("utf-8")
    except (UnicodeDecodeError, ValueError):
        pass

    # Try common encodings
    common_encodings = ["utf-8-sig", "latin-1", "iso-8859-1", "cp1252", "ascii"]
    for encoding in common_encodings:
        try:
            decoded = raw.decode(encoding)
            logger.warning(
                "Encoding undeclared or unsupported; defaulting to UTF-8 interpretation. "
                "Detected encoding: %s",
                encoding,
            )
            return decoded
        except (UnicodeDecodeError, ValueError):
            continue

    # Fallback: decode as UTF-8 with error replacement
    logger.warning(
        "Encoding undeclared or unsupported; defaulting to UTF-8 interpretation "
        "with error replacement. Some characters may be lost."
    )
    return raw.decode("utf-8", errors="replace")
