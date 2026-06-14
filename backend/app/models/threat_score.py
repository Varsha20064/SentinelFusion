"""SQLAlchemy model for the threat_scores and threat_score_history tables."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, Integer, String, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base


class ThreatScore(Base):
    """Entity threat score records."""

    __tablename__ = "threat_scores"
    __table_args__ = (
        CheckConstraint("score BETWEEN 0 AND 100", name="ck_threat_scores_score"),
    )

    score_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=func.gen_random_uuid(),
    )
    entity_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("canonical_entities.entity_id"),
        nullable=False,
    )
    score: Mapped[int] = mapped_column(Integer, nullable=False)
    scoring_status: Mapped[str] = mapped_column(String(20), nullable=False)
    contributing_factors: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    # Relationships
    canonical_entity: Mapped["CanonicalEntity"] = relationship(
        "CanonicalEntity", back_populates="threat_scores"
    )


class ThreatScoreHistory(Base):
    """Score change history for threat score tracking."""

    __tablename__ = "threat_score_history"

    history_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=func.gen_random_uuid(),
    )
    entity_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("canonical_entities.entity_id"),
        nullable=False,
    )
    previous_score: Mapped[int] = mapped_column(Integer, nullable=False)
    new_score: Mapped[int] = mapped_column(Integer, nullable=False)
    change_magnitude: Mapped[int] = mapped_column(Integer, nullable=False)
    top_factors: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    # Relationships
    canonical_entity: Mapped["CanonicalEntity"] = relationship(
        "CanonicalEntity", back_populates="threat_score_history"
    )
