"""SQLAlchemy model for the ingested_records table."""

import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import CheckConstraint, DateTime, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base


class IngestedRecord(Base):
    """Core data records from all ingestion sources."""

    __tablename__ = "ingested_records"
    __table_args__ = (
        CheckConstraint(
            "source_reliability BETWEEN 1 AND 5",
            name="ck_ingested_records_reliability",
        ),
    )

    record_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=func.gen_random_uuid(),
    )
    source_type: Mapped[str] = mapped_column(String(50), nullable=False)
    source_identifier: Mapped[str] = mapped_column(String(500), nullable=False)
    title: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    body_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    raw_content: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONB, nullable=True)
    publication_date: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    author: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    source_url: Mapped[Optional[str]] = mapped_column(String(2000), nullable=True)
    source_reliability: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    content_hash: Mapped[Optional[str]] = mapped_column(
        String(64), unique=True, nullable=True
    )
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    processing_status: Mapped[Optional[str]] = mapped_column(
        String(20), server_default="pending", nullable=True
    )

    # Relationships
    social_media_post: Mapped[Optional["SocialMediaPost"]] = relationship(
        "SocialMediaPost", back_populates="ingested_record", uselist=False
    )
    flight_positions: Mapped[list["FlightPosition"]] = relationship(
        "FlightPosition", back_populates="ingested_record"
    )
    vessel_positions: Mapped[list["VesselPosition"]] = relationship(
        "VesselPosition", back_populates="ingested_record"
    )
    entity_mentions: Mapped[list["EntityMention"]] = relationship(
        "EntityMention", back_populates="ingested_record"
    )
