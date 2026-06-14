"""Entity resolution service using Sentence Transformer embeddings and pgvector.

Generates 384-dimensional embedding vectors for entity mentions and performs
cosine similarity search against canonical entity embeddings stored in PostgreSQL
via pgvector. Returns ranked candidates above a configurable similarity threshold.

Implements resolution decision logic:
- MERGED: exactly one candidate above threshold → merge mention into canonical entity
- CREATED: no candidates above threshold → create new canonical entity
- FLAGGED_FOR_REVIEW: multiple candidates above threshold or contradictory attributes
- UNRESOLVED: embedding generation failed after 3 retries

Requirements traced: 6.1, 6.2, 6.3, 6.4, 6.7, 6.8
"""

import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings

if TYPE_CHECKING:
    from app.services.extraction.entity_extractor import ExtractedEntity

logger = logging.getLogger(__name__)


class ResolutionAction(str, Enum):
    """Possible resolution actions for an entity mention.

    MERGED: The mention was merged into an existing canonical entity.
    CREATED: A new canonical entity was created from the mention.
    FLAGGED_FOR_REVIEW: The mention requires analyst review (ambiguous match or contradictions).
    UNRESOLVED: The resolution could not be completed (e.g., embedding failure after retries).
    """

    MERGED = "MERGED"
    CREATED = "CREATED"
    FLAGGED_FOR_REVIEW = "FLAGGED_FOR_REVIEW"
    UNRESOLVED = "UNRESOLVED"


@dataclass
class ResolutionCandidate:
    """A candidate match from cosine similarity search.

    Attributes:
        canonical_entity_id: UUID of the matched canonical entity.
        similarity_score: Cosine similarity score (0.0 to 1.0).
        entity_name: Primary name of the canonical entity.
        attributes: Attributes of the canonical entity (used for contradiction check).
    """

    canonical_entity_id: str
    similarity_score: float
    entity_name: str
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class ResolutionResult:
    """Result of entity resolution decision logic.

    Attributes:
        action: The resolution action taken (MERGED, CREATED, FLAGGED_FOR_REVIEW, UNRESOLVED).
        canonical_entity_id: UUID of the canonical entity (if merged or created).
        candidates: List of candidate matches found during similarity search.
        embedding_vector: The generated embedding vector for the mention.
        flag_reason: Reason for flagging (if FLAGGED_FOR_REVIEW or UNRESOLVED).
    """

    action: ResolutionAction
    canonical_entity_id: str | None = None
    candidates: list[ResolutionCandidate] = field(default_factory=list)
    embedding_vector: list[float] = field(default_factory=list)
    flag_reason: str | None = None


class EntityResolver:
    """Resolves entity mentions to canonical entities using embedding similarity.

    Uses Sentence Transformers (all-MiniLM-L6-v2 by default) to generate
    384-dimensional embedding vectors, then performs cosine similarity search
    via pgvector's <=> operator against existing canonical entity embeddings.

    The embedding model can be injected for testing (mock support).

    Attributes:
        model_name: Name of the Sentence Transformer model.
    """

    def __init__(
        self,
        model_name: str | None = None,
        embedding_model=None,
    ) -> None:
        """Initialize the EntityResolver.

        Args:
            model_name: Sentence Transformer model name. Defaults to settings.embedding_model.
            embedding_model: Pre-loaded embedding model instance (for testing/mocking).
                If None, the model will be lazily loaded on first use.
        """
        self.model_name = model_name or settings.embedding_model
        self._embedding_model = embedding_model
        self._model_loaded = embedding_model is not None

    def _load_model(self) -> None:
        """Lazily load the Sentence Transformer model.

        Raises:
            RuntimeError: If sentence-transformers is not installed or model
                cannot be loaded.
        """
        if self._model_loaded:
            return

        try:
            from sentence_transformers import SentenceTransformer

            self._embedding_model = SentenceTransformer(self.model_name)
            self._model_loaded = True
        except ImportError as e:
            raise RuntimeError(
                "sentence-transformers package is not installed. "
                "Install it with: pip install sentence-transformers"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to load Sentence Transformer model '{self.model_name}': {e}"
            ) from e

    def generate_embedding(self, text: str) -> list[float]:
        """Generate a 384-dimensional embedding vector for the given text.

        Args:
            text: The text to generate an embedding for (typically an entity mention).

        Returns:
            A list of 384 float values representing the embedding vector.

        Raises:
            RuntimeError: If the model is not loaded and cannot be loaded.
            ValueError: If the input text is empty.
        """
        if not text or not text.strip():
            raise ValueError("Cannot generate embedding for empty text.")

        if not self._model_loaded:
            self._load_model()

        embedding = self._embedding_model.encode(text)

        # Convert numpy array to list of floats if needed
        if hasattr(embedding, "tolist"):
            return embedding.tolist()

        return list(embedding)

    async def find_candidates(
        self,
        embedding: list[float],
        db: AsyncSession,
        threshold: float | None = None,
    ) -> list[ResolutionCandidate]:
        """Find canonical entity candidates using pgvector cosine similarity.

        Performs a cosine similarity search using pgvector's <=> (cosine distance)
        operator. The operator returns distance (1 - similarity), so we convert
        to similarity scores and filter by threshold.

        Args:
            embedding: 384-dimensional embedding vector to search against.
            db: SQLAlchemy async database session.
            threshold: Minimum cosine similarity score for candidates.
                Defaults to settings.entity_resolution_threshold (0.85).

        Returns:
            List of ResolutionCandidate objects sorted by similarity descending,
            filtered to only include candidates above the threshold.
        """
        if threshold is None:
            threshold = settings.entity_resolution_threshold

        # pgvector's <=> operator computes cosine distance (1 - cosine_similarity)
        # We convert to similarity: 1 - distance
        # Filter where similarity >= threshold, i.e., distance <= (1 - threshold)
        max_distance = 1.0 - threshold

        # Format embedding as a pgvector-compatible string
        embedding_str = "[" + ",".join(str(v) for v in embedding) + "]"

        query = text("""
            SELECT
                entity_id::text AS canonical_entity_id,
                primary_name AS entity_name,
                1 - (embedding_vector <=> :embedding_vector) AS similarity_score,
                attributes
            FROM canonical_entities
            WHERE embedding_vector IS NOT NULL
                AND (embedding_vector <=> :embedding_vector) <= :max_distance
            ORDER BY embedding_vector <=> :embedding_vector ASC
        """)

        result = await db.execute(
            query,
            {
                "embedding_vector": embedding_str,
                "max_distance": max_distance,
            },
        )

        candidates = []
        for row in result.fetchall():
            row_attrs = row.attributes if hasattr(row, "attributes") and row.attributes else {}
            candidates.append(
                ResolutionCandidate(
                    canonical_entity_id=row.canonical_entity_id,
                    similarity_score=float(row.similarity_score),
                    entity_name=row.entity_name,
                    attributes=row_attrs if isinstance(row_attrs, dict) else {},
                )
            )

        # Sort by similarity descending (should already be sorted by query, but explicit)
        candidates.sort(key=lambda c: c.similarity_score, reverse=True)

        return candidates

    # -----------------------------------------------------------------------
    # Resolution decision logic (Requirements 6.2, 6.3, 6.4, 6.7, 6.8)
    # -----------------------------------------------------------------------

    # Attributes considered contradictory when they differ between mention and entity
    CONTRADICTORY_ATTRIBUTE_KEYS: set[str] = {
        "nationality",
        "date_of_birth",
        "dob",
        "affiliation",
        "organizational_affiliation",
    }

    @staticmethod
    def _check_contradictory_attributes(
        mention_attrs: dict[str, Any],
        entity_attrs: dict[str, Any],
    ) -> bool:
        """Check if mention and entity have contradictory attribute values.

        Two attribute sets are contradictory if they both have a value for the
        same sensitive key (nationality, date_of_birth, affiliation) and those
        values differ (case-insensitive string comparison).

        Args:
            mention_attrs: Attributes from the incoming entity mention.
            entity_attrs: Attributes from the existing canonical entity.

        Returns:
            True if contradictory attributes are detected, False otherwise.
        """
        if not mention_attrs or not entity_attrs:
            return False

        for key in EntityResolver.CONTRADICTORY_ATTRIBUTE_KEYS:
            mention_val = mention_attrs.get(key)
            entity_val = entity_attrs.get(key)

            # Both must have a value for the attribute to be contradictory
            if mention_val is None or entity_val is None:
                continue

            # Normalize to lowercase strings for comparison
            mention_str = str(mention_val).strip().lower()
            entity_str = str(entity_val).strip().lower()

            if mention_str and entity_str and mention_str != entity_str:
                return True

        return False

    def _generate_embedding_with_retry(
        self, entity_text: str, max_retries: int = 3
    ) -> list[float] | None:
        """Generate embedding with retry logic for failure resilience.

        Attempts to generate an embedding vector up to max_retries times.
        If all attempts fail, returns None (caller should flag as UNRESOLVED).

        Args:
            entity_text: The entity text to generate an embedding for.
            max_retries: Maximum number of retry attempts (default 3).

        Returns:
            Embedding vector list on success, None if all retries fail.
        """
        last_error: Exception | None = None

        for attempt in range(1, max_retries + 1):
            try:
                embedding = self.generate_embedding(entity_text)
                return embedding
            except (RuntimeError, ValueError, OSError, Exception) as e:
                last_error = e
                logger.warning(
                    "Embedding generation attempt %d/%d failed for '%s': %s",
                    attempt,
                    max_retries,
                    entity_text[:50],
                    str(e),
                )

        logger.error(
            "All %d embedding generation attempts failed for '%s'. Last error: %s",
            max_retries,
            entity_text[:50],
            str(last_error),
        )
        return None

    async def resolve(
        self,
        mention: "ExtractedEntity",
        db: AsyncSession,
        threshold: float | None = None,
    ) -> ResolutionResult:
        """Resolve an entity mention into a canonical entity record.

        Implements the full resolution decision logic:
        1. Generate embedding for the mention text (with 3x retry)
        2. Search for candidates via find_candidates()
        3. Decision logic:
           - 0 candidates above threshold → CREATE new canonical entity
           - 1 candidate above threshold → MERGE (unless contradictory attributes)
           - 2+ candidates above threshold → FLAG for analyst review

        Args:
            mention: The extracted entity to resolve.
            db: SQLAlchemy async database session.
            threshold: Cosine similarity threshold (defaults to settings value 0.85).

        Returns:
            ResolutionResult with the action taken, canonical entity ID, candidates,
            and the generated embedding vector.
        """
        if threshold is None:
            threshold = settings.entity_resolution_threshold

        # Step 1: Generate embedding with retry (Requirement 6.8)
        embedding = self._generate_embedding_with_retry(mention.entity_text)

        if embedding is None:
            return ResolutionResult(
                action=ResolutionAction.UNRESOLVED,
                canonical_entity_id=None,
                candidates=[],
                embedding_vector=[],
                flag_reason="Embedding generation failed after 3 retry attempts",
            )

        # Step 2: Find candidates via cosine similarity search (Requirement 6.1)
        candidates = await self.find_candidates(embedding, db, threshold=threshold)

        # Step 3: Decision logic based on candidate count
        if len(candidates) == 0:
            # No matches → CREATE new canonical entity (Requirement 6.4)
            new_entity_id = str(uuid.uuid4())
            return ResolutionResult(
                action=ResolutionAction.CREATED,
                canonical_entity_id=new_entity_id,
                candidates=candidates,
                embedding_vector=embedding,
            )

        elif len(candidates) == 1:
            # Exactly one match → check for contradictory attributes (Requirement 6.7)
            candidate = candidates[0]
            mention_attrs = getattr(mention, "attributes", None) or {}
            if not isinstance(mention_attrs, dict):
                mention_attrs = {}

            if self._check_contradictory_attributes(mention_attrs, candidate.attributes):
                # Contradictory attributes detected → FLAG for review
                return ResolutionResult(
                    action=ResolutionAction.FLAGGED_FOR_REVIEW,
                    canonical_entity_id=None,
                    candidates=candidates,
                    embedding_vector=embedding,
                    flag_reason=(
                        f"Contradictory attributes detected with candidate "
                        f"'{candidate.entity_name}' ({candidate.canonical_entity_id})"
                    ),
                )

            # No contradictions → MERGE (Requirement 6.2)
            return ResolutionResult(
                action=ResolutionAction.MERGED,
                canonical_entity_id=candidate.canonical_entity_id,
                candidates=candidates,
                embedding_vector=embedding,
            )

        else:
            # Multiple matches → FLAG for analyst review (Requirement 6.3)
            return ResolutionResult(
                action=ResolutionAction.FLAGGED_FOR_REVIEW,
                canonical_entity_id=None,
                candidates=candidates,
                embedding_vector=embedding,
                flag_reason=(
                    f"Multiple candidates ({len(candidates)}) exceed similarity "
                    f"threshold {threshold}"
                ),
            )
