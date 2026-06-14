"""SQLAlchemy model for the entity_mentions table."""

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, ForeignKey, Integer, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from pgvector.sqlalchemy import Vector

from .base import Base


class EntityMention(Base):
    """Raw entity extractions from ingested records with embedding vectors."""

    __tablename__ = "entity_mentions"
    __table_args__ = (
        CheckConstraint(
            "confidence BETWEEN 0.0 AND 1.0", name="ck_entity_mentions_confidence"
        ),
    )

    mention_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=func.gen_random_uuid(),
    )
    source_record_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("ingested_records.record_id"),
        nullable=False,
    )
    entity_text: Mapped[str] = mapped_column(String(500), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(50), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    span_start: Mapped[int] = mapped_column(Integer, nullable=False)
    span_end: Mapped[int] = mapped_column(Integer, nullable=False)
    low_confidence: Mapped[Optional[bool]] = mapped_column(
        Boolean, server_default="false", nullable=True
    )
    canonical_entity_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("canonical_entities.entity_id"),
        nullable=True,
    )
    embedding_vector = mapped_column(Vector(384), nullable=True)
    extracted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    # Relationships
    ingested_record: Mapped["IngestedRecord"] = relationship(
        "IngestedRecord", back_populates="entity_mentions"
    )
    canonical_entity: Mapped[Optional["CanonicalEntity"]] = relationship(
        "CanonicalEntity", back_populates="entity_mentions"
    )
    provenance_records: Mapped[list["EntityProvenance"]] = relationship(
        "EntityProvenance", back_populates="mention"
    )
