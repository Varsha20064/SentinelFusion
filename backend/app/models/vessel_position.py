"""SQLAlchemy model for the vessel_positions table."""

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, Integer, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base


class VesselPosition(Base):
    """AIS vessel position data."""

    __tablename__ = "vessel_positions"
    __table_args__ = (
        CheckConstraint(
            "latitude BETWEEN -90 AND 90", name="ck_vessel_positions_latitude"
        ),
        CheckConstraint(
            "longitude BETWEEN -180 AND 180", name="ck_vessel_positions_longitude"
        ),
        CheckConstraint(
            "speed_over_ground BETWEEN 0 AND 102.2", name="ck_vessel_positions_speed"
        ),
        CheckConstraint(
            "course_over_ground BETWEEN 0 AND 359.9", name="ck_vessel_positions_course"
        ),
        CheckConstraint(
            "heading BETWEEN 0 AND 359", name="ck_vessel_positions_heading"
        ),
    )

    position_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=func.gen_random_uuid(),
    )
    record_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("ingested_records.record_id"),
        nullable=True,
    )
    mmsi: Mapped[str] = mapped_column(String(9), nullable=False)
    imo_number: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    vessel_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    latitude: Mapped[float] = mapped_column(Float(precision=53), nullable=False)
    longitude: Mapped[float] = mapped_column(Float(precision=53), nullable=False)
    speed_over_ground: Mapped[Optional[float]] = mapped_column(
        Float(precision=53), nullable=True
    )
    course_over_ground: Mapped[Optional[float]] = mapped_column(
        Float(precision=53), nullable=True
    )
    heading: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    vessel_status: Mapped[Optional[str]] = mapped_column(
        String(20), server_default="active", nullable=True
    )
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    # Relationships
    ingested_record: Mapped[Optional["IngestedRecord"]] = relationship(
        "IngestedRecord", back_populates="vessel_positions"
    )
