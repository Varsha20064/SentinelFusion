"""Entity resolution service package.

Provides embedding-based entity resolution using Sentence Transformers
and pgvector cosine similarity search for matching entity mentions
to canonical entity records.

Also provides:
- merge_service: Analyst-confirmed entity merge and provenance tracking.
"""

from .entity_resolver import EntityResolver, ResolutionCandidate
from .merge_service import merge_canonical_entities, record_provenance

__all__ = [
    "EntityResolver",
    "ResolutionCandidate",
    "merge_canonical_entities",
    "record_provenance",
]
