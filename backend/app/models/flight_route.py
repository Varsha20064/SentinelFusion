"""SQLAlchemy model for the flight_routes table."""

import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import DateTime, Float, String, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class FlightRoute(Base):
    """Computed flight routes from ADS-B position data."""

    __tablename__ = "flight_routes"

    route_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=func.gen_random_uuid(),
    )
    icao24: Mapped[str] = mapped_column(String(6), nullable=False)
    departure_lat: Mapped[Optional[float]] = mapped_column(
        Float(precision=53), nullable=True
    )
    departure_lon: Mapped[Optional[float]] = mapped_column(
        Float(precision=53), nullable=True
    )
    destination_lat: Mapped[Optional[float]] = mapped_column(
        Float(precision=53), nullable=True
    )
    destination_lon: Mapped[Optional[float]] = mapped_column(
        Float(precision=53), nullable=True
    )
    waypoints: Mapped[Optional[Any]] = mapped_column(JSONB, nullable=True)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
