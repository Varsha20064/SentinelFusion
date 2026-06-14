"""SQLAlchemy model for the flight_positions table."""

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, ForeignKey, Integer, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base


class FlightPosition(Base):
    """ADS-B aircraft position data."""

    __tablename__ = "flight_positions"
    __table_args__ = (
        CheckConstraint(
            "latitude BETWEEN -90 AND 90", name="ck_flight_positions_latitude"
        ),
        CheckConstraint(
            "longitude BETWEEN -180 AND 180", name="ck_flight_positions_longitude"
        ),
        CheckConstraint(
            "altitude_feet BETWEEN 0 AND 60000", name="ck_flight_positions_altitude"
        ),
        CheckConstraint(
            "heading BETWEEN 0 AND 360", name="ck_flight_positions_heading"
        ),
        CheckConstraint(
            "velocity_knots BETWEEN 0 AND 2000", name="ck_flight_positions_velocity"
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
    callsign: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)
    icao24: Mapped[str] = mapped_column(String(6), nullable=False)
    latitude: Mapped[float] = mapped_column(Float(precision=53), nullable=False)
    longitude: Mapped[float] = mapped_column(Float(precision=53), nullable=False)
    altitude_feet: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    heading: Mapped[Optional[float]] = mapped_column(
        Float(precision=53), nullable=True
    )
    velocity_knots: Mapped[Optional[float]] = mapped_column(
        Float(precision=53), nullable=True
    )
    signal_lost: Mapped[Optional[bool]] = mapped_column(
        Boolean, server_default="false", nullable=True
    )
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    # Relationships
    ingested_record: Mapped[Optional["IngestedRecord"]] = relationship(
        "IngestedRecord", back_populates="flight_positions"
    )
