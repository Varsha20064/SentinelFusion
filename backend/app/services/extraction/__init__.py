"""Entity extraction service package.

Provides SpaCy-based NER entity extraction for intelligence data,
mapping standard NER labels and custom patterns to SentinelFusion
entity types: Person, Organization, Location, Vessel, Aircraft, Event.

Also provides co-occurrence detection for identifying entity pairs that
appear within the same context window of 5 sentences or fewer.
"""

from .cooccurrence_detector import CoOccurrence, CoOccurrenceDetector
from .entity_extractor import EntityExtractor, ExtractionResult

__all__ = [
    "CoOccurrence",
    "CoOccurrenceDetector",
    "EntityExtractor",
    "ExtractionResult",
]
