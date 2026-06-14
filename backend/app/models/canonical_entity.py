"""SQLAlchemy model for the canonical_entities table."""

import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import DateTime, Integer, String, func
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from pgvector.sqlalchemy import Vector

from .base import Base


class CanonicalEntity(Base):
    """Resolved entity records representing canonical real-world entities."""

    __tablename__ = "canonical_entities"

    entity_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=func.gen_random_uuid(),
    )
    entity_type: Mapped[str] = mapped_column(String(50), nullable=False)
    primary_name: Mapped[str] = mapped_column(String(500), nullable=False)
    aliases: Mapped[Optional[list[str]]] = mapped_column(
        ARRAY(String), server_default="{}", nullable=True
    )
    attributes: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSONB, server_default="{}", nullable=True
    )
    embedding_vector = mapped_column(Vector(384), nullable=True)
    source_count: Mapped[Optional[int]] = mapped_column(
        Integer, server_default="1", nullable=True
    )
    scoring_status: Mapped[Optional[str]] = mapped_column(
        String(20), server_default="pending", nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    # Relationships
    entity_mentions: Mapped[list["EntityMention"]] = relationship(
        "EntityMention", back_populates="canonical_entity"
    )
    entity_provenance: Mapped[list["EntityProvenance"]] = relationship(
        "EntityProvenance", back_populates="canonical_entity"
    )
    threat_scores: Mapped[list["ThreatScore"]] = relationship(
        "ThreatScore", back_populates="canonical_entity"
    )
    threat_score_history: Mapped[list["ThreatScoreHistory"]] = relationship(
        "ThreatScoreHistory", back_populates="canonical_entity"
    )
