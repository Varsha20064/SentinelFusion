"""SpaCy-based NER entity extractor for SentinelFusion.

Processes ingested text to identify and classify named entities using SpaCy v3
with custom entity type mappings and domain-specific pattern matching for
maritime (Vessel), aviation (Aircraft), and intelligence (Event) entities.

Requirements traced: 5.1, 5.2, 5.3, 5.4
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.entity_mention import EntityMention
from app.schemas.entities import EntityMentionSchema

logger = logging.getLogger(__name__)

# Confidence threshold below which entities are flagged as low confidence
LOW_CONFIDENCE_THRESHOLD = 0.5

# Mapping from SpaCy NER labels to SentinelFusion entity types
SPACY_LABEL_MAP: dict[str, str] = {
    "PERSON": "Person",
    "ORG": "Organization",
    "GPE": "Location",
    "LOC": "Location",
    "FAC": "Location",
}

# Default confidence scores for entities from standard SpaCy NER
# (SpaCy doesn't provide per-entity confidence natively, so we use heuristics)
DEFAULT_CONFIDENCE_BY_TYPE: dict[str, float] = {
    "Person": 0.85,
    "Organization": 0.80,
    "Location": 0.82,
    "Vessel": 0.70,
    "Aircraft": 0.70,
    "Event": 0.60,
}

# Regex patterns for domain-specific entity detection

# Vessel patterns: MMSI (9 digits), IMO numbers (IMO followed by 7 digits), vessel name patterns
VESSEL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bMMSI\s*[:# ]?\s*(\d{9})\b", re.IGNORECASE),
    re.compile(r"\bIMO\s*[:# ]?\s*(\d{7})\b", re.IGNORECASE),
    re.compile(r"\b(?:M/?V|S/?S|HMS|HMCS|USS)\s+([A-Z][A-Za-z\s\-]{2,30})\b"),
]

# Aircraft patterns: callsigns (2-3 letter ICAO airline code + 1-4 digit flight number),
# ICAO24 hex codes (6 hex chars), registration numbers
AIRCRAFT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bICAO24\s*[:# ]?\s*([0-9a-fA-F]{6})\b", re.IGNORECASE),
    re.compile(r"\b([A-Z]{2,3}\d{1,4})\b"),  # Airline callsigns like UAL123, BA456
    re.compile(r"\b([A-Z]-[A-Z]{4}|[A-Z]{2}-[A-Z]{3}|N\d{1,5}[A-Z]{0,2})\b"),  # Registration
]

# Event patterns: keywords indicating security/intelligence events
EVENT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(bombing|explosion|attack|coup|assassination|hijacking|kidnapping|"
        r"sabotage|cyber\s*attack|chemical\s+spill|missile\s+launch|"
        r"drone\s+strike|ambush|siege|hostage\s+situation)\b",
        re.IGNORECASE,
    ),
]


@dataclass
class ExtractedEntity:
    """A single extracted entity with metadata."""

    entity_text: str
    entity_type: str
    confidence: float
    span_start: int
    span_end: int
    low_confidence: bool
    source_record_id: UUID

    def to_schema(self) -> EntityMentionSchema:
        """Convert to EntityMentionSchema for storage."""
        return EntityMentionSchema(
            mention_id=uuid.uuid4(),
            source_record_id=self.source_record_id,
            entity_text=self.entity_text,
            entity_type=self.entity_type,
            confidence=self.confidence,
            span_start=self.span_start,
            span_end=self.span_end,
            low_confidence=self.low_confidence,
            extracted_at=datetime.now(timezone.utc),
        )


@dataclass
class ExtractionResult:
    """Result of entity extraction from a text document."""

    entities: list[ExtractedEntity] = field(default_factory=list)
    processing_time_ms: int = 0
    source_record_id: UUID | None = None
    error: str | None = None


class NLPModel(Protocol):
    """Protocol for SpaCy-like NLP model to enable mockability."""

    def __call__(self, text: str) -> Any:
        """Process text and return a doc-like object with .ents attribute."""
        ...


class EntityExtractor:
    """SpaCy v3 NER-based entity extractor for SentinelFusion.

    Extracts entities from text using SpaCy's NER pipeline with custom
    type mappings and domain-specific pattern matching. Designed to be
    easily mockable for testing without requiring the actual SpaCy model.

    Entity type mappings:
        - PERSON → Person
        - ORG → Organization
        - GPE/LOC/FAC → Location
        - Custom patterns → Vessel, Aircraft, Event

    Confidence scoring heuristic:
        - Base confidence from entity type defaults
        - Adjusted by entity text length (longer = slightly higher confidence)
        - Entities with confidence < 0.5 flagged as low_confidence=True
    """

    def __init__(self, model_name: str | None = None, nlp_model: NLPModel | None = None) -> None:
        """Initialize the entity extractor.

        Args:
            model_name: SpaCy model name to load. Defaults to settings.spacy_model.
                       If nlp_model is provided, this is ignored.
            nlp_model: Pre-loaded NLP model (for testing/mocking). If None,
                      SpaCy model is loaded lazily on first extract() call.
        """
        self._model_name = model_name or settings.spacy_model
        self._nlp: NLPModel | None = nlp_model
        self._model_loaded = nlp_model is not None

    @property
    def model_name(self) -> str:
        """Return the configured SpaCy model name."""
        return self._model_name

    def _load_model(self) -> None:
        """Lazily load the SpaCy model.

        Raises:
            RuntimeError: If SpaCy or the model is not available.
        """
        if self._model_loaded:
            return

        try:
            import spacy  # type: ignore[import-not-found]
            self._nlp = spacy.load(self._model_name)
            self._model_loaded = True
            logger.info("Loaded SpaCy model: %s", self._model_name)
        except ImportError as e:
            raise RuntimeError(
                "SpaCy is not installed. Install with: pip install spacy"
            ) from e
        except OSError as e:
            raise RuntimeError(
                f"SpaCy model '{self._model_name}' not found. "
                f"Download with: python -m spacy download {self._model_name}"
            ) from e

    def _compute_confidence(self, entity_text: str, entity_type: str) -> float:
        """Compute confidence score for an extracted entity using heuristics.

        Heuristic factors:
        - Base confidence from entity type defaults
        - Length bonus: longer entity names (3+ words) get a small boost
        - Length penalty: very short entity names (1 char) get penalized

        Args:
            entity_text: The extracted entity text.
            entity_type: The resolved SentinelFusion entity type.

        Returns:
            Confidence score between 0.0 and 1.0.
        """
        base_confidence = DEFAULT_CONFIDENCE_BY_TYPE.get(entity_type, 0.60)

        # Length-based adjustment
        word_count = len(entity_text.split())
        char_count = len(entity_text.strip())

        if char_count <= 1:
            # Single character entities are very low confidence
            adjustment = -0.4
        elif char_count <= 2:
            adjustment = -0.2
        elif word_count >= 3:
            # Multi-word entities tend to be more precise
            adjustment = 0.05
        elif word_count >= 2:
            adjustment = 0.02
        else:
            adjustment = 0.0

        confidence = max(0.0, min(1.0, base_confidence + adjustment))
        return round(confidence, 4)

    def _extract_spacy_entities(
        self, text: str, source_record_id: UUID
    ) -> list[ExtractedEntity]:
        """Extract entities using the SpaCy NER model.

        Maps SpaCy labels to SentinelFusion entity types using SPACY_LABEL_MAP.

        Args:
            text: Input text to process.
            source_record_id: UUID of the source ingested record.

        Returns:
            List of extracted entities from SpaCy NER.
        """
        if self._nlp is None:
            return []

        doc = self._nlp(text)
        entities: list[ExtractedEntity] = []

        # Access ents from the processed doc
        ents = getattr(doc, "ents", [])
        for ent in ents:
            # Get entity label and map to our types
            label = getattr(ent, "label_", None)
            if label is None:
                continue

            entity_type = SPACY_LABEL_MAP.get(label)
            if entity_type is None:
                # Skip entity types we don't handle
                continue

            entity_text = getattr(ent, "text", str(ent))
            span_start = getattr(ent, "start_char", 0)
            span_end = getattr(ent, "end_char", len(entity_text))

            confidence = self._compute_confidence(entity_text, entity_type)
            low_confidence = confidence < LOW_CONFIDENCE_THRESHOLD

            entities.append(
                ExtractedEntity(
                    entity_text=entity_text,
                    entity_type=entity_type,
                    confidence=confidence,
                    span_start=span_start,
                    span_end=span_end,
                    low_confidence=low_confidence,
                    source_record_id=source_record_id,
                )
            )

        return entities

    def _extract_pattern_entities(
        self, text: str, source_record_id: UUID
    ) -> list[ExtractedEntity]:
        """Extract domain-specific entities using regex patterns.

        Identifies Vessel, Aircraft, and Event entities that SpaCy's standard
        NER model would not detect.

        Args:
            text: Input text to process.
            source_record_id: UUID of the source ingested record.

        Returns:
            List of extracted entities from pattern matching.
        """
        entities: list[ExtractedEntity] = []
        seen_spans: set[tuple[int, int]] = set()

        # Extract Vessel entities
        for pattern in VESSEL_PATTERNS:
            for match in pattern.finditer(text):
                span_start = match.start()
                span_end = match.end()
                span_key = (span_start, span_end)
                if span_key in seen_spans:
                    continue
                seen_spans.add(span_key)

                entity_text = match.group(0).strip()
                confidence = self._compute_confidence(entity_text, "Vessel")
                entities.append(
                    ExtractedEntity(
                        entity_text=entity_text,
                        entity_type="Vessel",
                        confidence=confidence,
                        span_start=span_start,
                        span_end=span_end,
                        low_confidence=confidence < LOW_CONFIDENCE_THRESHOLD,
                        source_record_id=source_record_id,
                    )
                )

        # Extract Aircraft entities
        for pattern in AIRCRAFT_PATTERNS:
            for match in pattern.finditer(text):
                span_start = match.start()
                span_end = match.end()
                span_key = (span_start, span_end)
                if span_key in seen_spans:
                    continue
                seen_spans.add(span_key)

                entity_text = match.group(0).strip()
                confidence = self._compute_confidence(entity_text, "Aircraft")
                entities.append(
                    ExtractedEntity(
                        entity_text=entity_text,
                        entity_type="Aircraft",
                        confidence=confidence,
                        span_start=span_start,
                        span_end=span_end,
                        low_confidence=confidence < LOW_CONFIDENCE_THRESHOLD,
                        source_record_id=source_record_id,
                    )
                )

        # Extract Event entities
        for pattern in EVENT_PATTERNS:
            for match in pattern.finditer(text):
                span_start = match.start()
                span_end = match.end()
                span_key = (span_start, span_end)
                if span_key in seen_spans:
                    continue
                seen_spans.add(span_key)

                entity_text = match.group(0).strip()
                confidence = self._compute_confidence(entity_text, "Event")
                entities.append(
                    ExtractedEntity(
                        entity_text=entity_text,
                        entity_type="Event",
                        confidence=confidence,
                        span_start=span_start,
                        span_end=span_end,
                        low_confidence=confidence < LOW_CONFIDENCE_THRESHOLD,
                        source_record_id=source_record_id,
                    )
                )

        return entities

    async def extract(self, text: str, source_record_id: UUID) -> ExtractionResult:
        """Extract entities from text using SpaCy NER and pattern matching.

        Processes the text through SpaCy's NER pipeline to identify standard
        entity types (Person, Organization, Location) and applies custom regex
        patterns to detect domain-specific entities (Vessel, Aircraft, Event).

        Each entity is assigned a confidence score and flagged as low_confidence
        if the score falls below 0.5.

        Args:
            text: The text content to extract entities from.
            source_record_id: UUID of the source ingested record for provenance.

        Returns:
            ExtractionResult containing all extracted entities with metadata.
        """
        import time

        start_time = time.perf_counter()

        # Load model lazily if not already loaded
        if not self._model_loaded:
            try:
                self._load_model()
            except RuntimeError as e:
                logger.warning("SpaCy model not available, using pattern-only extraction: %s", e)

        # Extract entities from SpaCy NER
        spacy_entities = self._extract_spacy_entities(text, source_record_id)

        # Extract domain-specific entities from patterns
        pattern_entities = self._extract_pattern_entities(text, source_record_id)

        # Merge results, avoiding duplicate spans
        all_entities: list[ExtractedEntity] = []
        seen_spans: set[tuple[int, int]] = set()

        # SpaCy entities take priority
        for entity in spacy_entities:
            span_key = (entity.span_start, entity.span_end)
            if span_key not in seen_spans:
                seen_spans.add(span_key)
                all_entities.append(entity)

        # Add pattern entities that don't overlap with SpaCy results
        for entity in pattern_entities:
            span_key = (entity.span_start, entity.span_end)
            if span_key not in seen_spans:
                # Check for overlapping spans (not just exact matches)
                overlaps = any(
                    entity.span_start < end and entity.span_end > start
                    for start, end in seen_spans
                )
                if not overlaps:
                    seen_spans.add(span_key)
                    all_entities.append(entity)

        elapsed_ms = int((time.perf_counter() - start_time) * 1000)

        return ExtractionResult(
            entities=all_entities,
            processing_time_ms=elapsed_ms,
            source_record_id=source_record_id,
        )

    async def store(
        self, entities: list[EntityMentionSchema], db: AsyncSession
    ) -> list[str]:
        """Store extracted entity mentions in PostgreSQL.

        Persists entity mentions to the entity_mentions table with source
        record references for provenance tracking.

        Args:
            entities: List of EntityMentionSchema objects to store.
            db: SQLAlchemy async session for database operations.

        Returns:
            List of stored mention_id UUIDs as strings.
        """
        stored_ids: list[str] = []

        for entity_schema in entities:
            mention = EntityMention(
                mention_id=entity_schema.mention_id,
                source_record_id=entity_schema.source_record_id,
                entity_text=entity_schema.entity_text,
                entity_type=entity_schema.entity_type,
                confidence=entity_schema.confidence,
                span_start=entity_schema.span_start,
                span_end=entity_schema.span_end,
                low_confidence=entity_schema.low_confidence,
                extracted_at=entity_schema.extracted_at,
            )
            db.add(mention)
            stored_ids.append(str(entity_schema.mention_id))

        await db.flush()
        logger.info(
            "Stored %d entity mentions for source record %s",
            len(stored_ids),
            entities[0].source_record_id if entities else "N/A",
        )

        return stored_ids
