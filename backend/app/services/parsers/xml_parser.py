"""RSS/Atom XML parser for news feed ingestion.

Parses RSS 2.0 and Atom feed formats using xml.etree.ElementTree,
extracting title, link, description/content, pubDate, and author from each item.
Handles malformed XML gracefully.
"""

import logging
import xml.etree.ElementTree as ET
from typing import Any

from .encoding import detect_and_decode

logger = logging.getLogger(__name__)

# Atom namespace
ATOM_NS = "http://www.w3.org/2005/Atom"


class XmlParseError:
    """Represents an XML parsing error with context."""

    def __init__(self, message: str, raw_input_ref: str | None = None):
        self.message = message
        self.raw_input_ref = raw_input_ref

    def __repr__(self) -> str:
        return f"XmlParseError(message={self.message!r})"


class XmlParseResult:
    """Result of an XML parse operation."""

    def __init__(
        self,
        success: bool,
        items: list[dict[str, Any]] | None = None,
        error: XmlParseError | None = None,
        partial_errors: list[str] | None = None,
    ):
        self.success = success
        self.items = items or []
        self.error = error
        self.partial_errors = partial_errors or []

    def __repr__(self) -> str:
        if self.success:
            return f"XmlParseResult(success=True, items_count={len(self.items)})"
        return f"XmlParseResult(success=False, error={self.error!r})"


def _get_text(element: ET.Element | None) -> str | None:
    """Safely extract text from an XML element."""
    if element is not None and element.text:
        return element.text.strip()
    return None


def _parse_rss_item(item: ET.Element) -> dict[str, Any]:
    """Parse a single RSS <item> element.

    Args:
        item: An RSS item XML element.

    Returns:
        Dictionary with extracted fields.
    """
    entry: dict[str, Any] = {}

    entry["title"] = _get_text(item.find("title"))
    entry["link"] = _get_text(item.find("link"))
    entry["description"] = _get_text(item.find("description"))
    entry["pub_date"] = _get_text(item.find("pubDate"))
    entry["author"] = _get_text(item.find("author"))

    # Try dc:creator if author not found
    if entry["author"] is None:
        dc_creator = item.find("{http://purl.org/dc/elements/1.1/}creator")
        entry["author"] = _get_text(dc_creator)

    # Try content:encoded for full content
    content_encoded = item.find("{http://purl.org/rss/1.0/modules/content/}encoded")
    if content_encoded is not None and content_encoded.text:
        entry["content"] = content_encoded.text.strip()
    else:
        entry["content"] = entry["description"]

    return entry


def _parse_atom_entry(entry_elem: ET.Element) -> dict[str, Any]:
    """Parse a single Atom <entry> element.

    Args:
        entry_elem: An Atom entry XML element.

    Returns:
        Dictionary with extracted fields.
    """
    entry: dict[str, Any] = {}

    entry["title"] = _get_text(entry_elem.find(f"{{{ATOM_NS}}}title"))

    # Atom links use href attribute
    link_elem = entry_elem.find(f"{{{ATOM_NS}}}link[@rel='alternate']")
    if link_elem is None:
        link_elem = entry_elem.find(f"{{{ATOM_NS}}}link")
    entry["link"] = link_elem.get("href") if link_elem is not None else None

    # Content or summary
    content_elem = entry_elem.find(f"{{{ATOM_NS}}}content")
    summary_elem = entry_elem.find(f"{{{ATOM_NS}}}summary")
    entry["content"] = _get_text(content_elem) or _get_text(summary_elem)
    entry["description"] = _get_text(summary_elem) or entry["content"]

    # Published date (prefer <published>, fallback to <updated>)
    published = entry_elem.find(f"{{{ATOM_NS}}}published")
    updated = entry_elem.find(f"{{{ATOM_NS}}}updated")
    entry["pub_date"] = _get_text(published) or _get_text(updated)

    # Author
    author_elem = entry_elem.find(f"{{{ATOM_NS}}}author")
    if author_elem is not None:
        author_name = author_elem.find(f"{{{ATOM_NS}}}name")
        entry["author"] = _get_text(author_name)
    else:
        entry["author"] = None

    return entry


def parse_rss_feed(raw: str | bytes) -> XmlParseResult:
    """Parse RSS/Atom XML feed content.

    Supports both RSS 2.0 and Atom feed formats. Extracts title, link,
    description/content, pubDate, and author from each item/entry.
    Handles malformed XML gracefully.

    Args:
        raw: XML content as string or bytes.

    Returns:
        XmlParseResult with parsed items or error details.
    """
    # Decode bytes if necessary
    if isinstance(raw, bytes):
        try:
            text = detect_and_decode(raw)
        except Exception as e:
            error = XmlParseError(
                message=f"Encoding detection failed: {e}",
                raw_input_ref=repr(raw[:100]) if raw else None,
            )
            logger.error(
                "XML parsing failed: encoding detection error. error=%s", str(e)
            )
            return XmlParseResult(success=False, error=error)
    else:
        text = raw

    if not text or not text.strip():
        return XmlParseResult(
            success=False,
            error=XmlParseError(message="Empty XML input"),
        )

    # Attempt to parse XML
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        error = XmlParseError(
            message=f"Malformed XML: {e}",
            raw_input_ref=repr(text[:200]) if text else None,
        )
        logger.error(
            "XML parsing failed: malformed XML. raw_input_ref=%s, error=%s",
            error.raw_input_ref,
            str(e),
        )
        return XmlParseResult(success=False, error=error)
    except Exception as e:
        error = XmlParseError(
            message=f"Unexpected XML parsing error: {e}",
            raw_input_ref=repr(text[:200]) if text else None,
        )
        logger.error(
            "XML parsing failed: unexpected error. error=%s", str(e)
        )
        return XmlParseResult(success=False, error=error)

    items: list[dict[str, Any]] = []
    partial_errors: list[str] = []

    # Detect feed format and parse accordingly
    if root.tag == "rss" or root.tag == "RDF" or root.find("channel") is not None:
        # RSS 2.0 format
        channel = root.find("channel")
        if channel is None:
            # Try direct item children (RSS 1.0/RDF style)
            rss_items = root.findall("item")
        else:
            rss_items = channel.findall("item")

        for idx, item in enumerate(rss_items):
            try:
                parsed_item = _parse_rss_item(item)
                items.append(parsed_item)
            except Exception as e:
                error_msg = f"Failed to parse RSS item at index {idx}: {e}"
                partial_errors.append(error_msg)
                logger.warning(error_msg)

    elif root.tag == f"{{{ATOM_NS}}}feed" or root.tag == "feed":
        # Atom format
        # Handle both namespaced and non-namespaced
        if root.tag == f"{{{ATOM_NS}}}feed":
            entries = root.findall(f"{{{ATOM_NS}}}entry")
        else:
            entries = root.findall("entry")

        for idx, entry_elem in enumerate(entries):
            try:
                parsed_entry = _parse_atom_entry(entry_elem)
                items.append(parsed_entry)
            except Exception as e:
                error_msg = f"Failed to parse Atom entry at index {idx}: {e}"
                partial_errors.append(error_msg)
                logger.warning(error_msg)
    else:
        error = XmlParseError(
            message=f"Unrecognized feed format: root element is '{root.tag}'",
            raw_input_ref=repr(text[:200]) if text else None,
        )
        logger.error("XML parsing failed: unrecognized feed format. root_tag=%s", root.tag)
        return XmlParseResult(success=False, error=error)

    return XmlParseResult(
        success=True,
        items=items,
        partial_errors=partial_errors,
    )
