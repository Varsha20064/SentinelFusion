"""SQLAlchemy model for the entity_provenance table."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base


class EntityProvenance(Base):
    """Entity provenance tracking linking canonical entities to source mentions."""

    __tablename__ = "entity_provenance"

    provenance_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=func.gen_random_uuid(),
    )
    canonical_entity_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("canonical_entities.entity_id"),
        nullable=False,
    )
    mention_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("entity_mentions.mention_id"),
        nullable=False,
    )
    source_record_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("ingested_records.record_id"),
        nullable=False,
    )
    source_type: Mapped[str] = mapped_column(String(50), nullable=False)
    contributed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    # Relationships
    canonical_entity: Mapped["CanonicalEntity"] = relationship(
        "CanonicalEntity", back_populates="entity_provenance"
    )
    mention: Mapped["EntityMention"] = relationship(
        "EntityMention", back_populates="provenance_records"
    )
    ingested_record: Mapped["IngestedRecord"] = relationship("IngestedRecord")
