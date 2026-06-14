"""Co-occurrence detection for SentinelFusion entity extraction.

Detects co-occurrence relationships between entities that appear within
the same context window of 5 sentences or fewer. Co-occurrence pairs are
stored with the surrounding context text and source record reference.

Requirements traced: 5.5
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from uuid import UUID


# Sentence boundary pattern: split on . ! ? followed by whitespace or end of string
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])(?:\s+|\Z)")


@dataclass
class CoOccurrence:
    """A co-occurrence relationship between two entities in the same context window.

    Attributes:
        entity_a_id: Identifier for the first entity (entity_text used as ID).
        entity_b_id: Identifier for the second entity (entity_text used as ID).
        context_window: The text of the context window (up to 5 sentences).
        source_record_id: Reference to the originating data record.
    """

    entity_a_id: str
    entity_b_id: str
    context_window: str
    source_record_id: UUID


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences using simple regex-based splitting.

    Splits on sentence-ending punctuation (. ! ?) followed by whitespace
    or end of string.

    Args:
        text: The input text to split into sentences.

    Returns:
        List of sentence strings (empty strings are filtered out).
    """
    if not text or not text.strip():
        return []

    sentences = _SENTENCE_SPLIT_PATTERN.split(text)
    # Filter out empty strings and whitespace-only segments
    return [s.strip() for s in sentences if s.strip()]


def _get_sentence_index_for_position(
    sentence_boundaries: list[tuple[int, int]], position: int
) -> int | None:
    """Find which sentence index contains the given character position.

    Args:
        sentence_boundaries: List of (start, end) character offsets for each sentence.
        position: Character position to locate.

    Returns:
        Sentence index (0-based) or None if position not within any sentence.
    """
    for idx, (start, end) in enumerate(sentence_boundaries):
        if start <= position < end:
            return idx
    return None


def _compute_sentence_boundaries(text: str, sentences: list[str]) -> list[tuple[int, int]]:
    """Compute the character-level start/end boundaries for each sentence in the text.

    Args:
        text: The original text.
        sentences: List of sentence strings in order.

    Returns:
        List of (start_offset, end_offset) tuples for each sentence.
    """
    boundaries: list[tuple[int, int]] = []
    search_start = 0

    for sentence in sentences:
        # Find the sentence in the original text starting from current position
        idx = text.find(sentence, search_start)
        if idx == -1:
            # Fallback: try to find stripped version
            stripped = sentence.strip()
            idx = text.find(stripped, search_start)
            if idx == -1:
                # Last resort: use current search position
                idx = search_start

        end_idx = idx + len(sentence)
        boundaries.append((idx, end_idx))
        search_start = end_idx

    return boundaries


class CoOccurrenceDetector:
    """Detects co-occurrence relationships between entities in a text.

    Two entities are considered co-occurring if they appear within the same
    context window of N sentences (default 5). The detector avoids duplicate
    pairs (A,B is the same as B,A) and returns results sorted by proximity
    (closest pairs first).

    Usage:
        detector = CoOccurrenceDetector()
        cooccurrences = detector.detect_cooccurrences(
            text="...",
            entities=[entity_a, entity_b, ...],
            context_window_sentences=5,
        )
    """

    def detect_cooccurrences(
        self,
        text: str,
        entities: list,
        context_window_sentences: int = 5,
    ) -> list[CoOccurrence]:
        """Detect co-occurrence relationships within a context window.

        For each pair of entities that appear within the same window of
        `context_window_sentences` sentences, creates a CoOccurrence record
        with the context window text.

        Args:
            text: The full text from which entities were extracted.
            entities: List of ExtractedEntity objects with span_start, span_end,
                     entity_text, and source_record_id attributes.
            context_window_sentences: Number of sentences defining the context
                                     window (default 5).

        Returns:
            List of CoOccurrence objects sorted by proximity (closest first).
            Duplicate pairs (A,B == B,A) are excluded.
        """
        if not text or len(entities) < 2:
            return []

        # Split text into sentences
        sentences = _split_sentences(text)
        if not sentences:
            return []

        # Compute character boundaries for each sentence
        sentence_boundaries = _compute_sentence_boundaries(text, sentences)

        # Map each entity to its sentence index
        entity_sentence_map: list[tuple[int, int | None]] = []
        for idx, entity in enumerate(entities):
            # Use span_start as the reference position for the entity
            span_start = getattr(entity, "span_start", 0)
            sentence_idx = _get_sentence_index_for_position(
                sentence_boundaries, span_start
            )
            entity_sentence_map.append((idx, sentence_idx))

        # Filter out entities that couldn't be mapped to a sentence
        valid_entities = [
            (ent_idx, sent_idx)
            for ent_idx, sent_idx in entity_sentence_map
            if sent_idx is not None
        ]

        # Find all co-occurring pairs within the context window
        cooccurrences: list[CoOccurrence] = []
        seen_pairs: set[tuple[str, str]] = set()

        for i in range(len(valid_entities)):
            for j in range(i + 1, len(valid_entities)):
                ent_i_idx, sent_i = valid_entities[i]
                ent_j_idx, sent_j = valid_entities[j]

                assert sent_i is not None and sent_j is not None

                # Check if entities are within the context window
                sentence_distance = abs(sent_i - sent_j)
                if sentence_distance >= context_window_sentences:
                    continue

                entity_a = entities[ent_i_idx]
                entity_b = entities[ent_j_idx]

                # Create a canonical pair key to avoid duplicates (A,B == B,A)
                entity_a_text = getattr(entity_a, "entity_text", str(entity_a))
                entity_b_text = getattr(entity_b, "entity_text", str(entity_b))

                # Skip self-pairs (same entity text appearing at different positions)
                if entity_a_text == entity_b_text:
                    continue

                pair_key = tuple(sorted([entity_a_text, entity_b_text]))
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                # Compute the context window text (sentences containing both entities)
                min_sent = min(sent_i, sent_j)
                max_sent = max(sent_i, sent_j)
                window_sentences = sentences[min_sent:max_sent + 1]
                context_window_text = " ".join(window_sentences)

                # Get source_record_id from the first entity
                source_record_id = getattr(entity_a, "source_record_id", None)
                if source_record_id is None:
                    source_record_id = getattr(entity_b, "source_record_id", None)
                if source_record_id is None:
                    continue

                cooccurrences.append(
                    CoOccurrence(
                        entity_a_id=entity_a_text,
                        entity_b_id=entity_b_text,
                        context_window=context_window_text,
                        source_record_id=source_record_id,
                    )
                )

        # Sort by proximity (sentence distance ascending = closest first)
        # Recompute distances for sorting
        def _sort_key(cooc: CoOccurrence) -> int:
            """Compute sort key based on context window length (shorter = closer)."""
            return len(cooc.context_window)

        cooccurrences.sort(key=_sort_key)

        return cooccurrences
