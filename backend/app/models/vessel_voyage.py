"""SQLAlchemy model for the vessel_voyages table."""

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, Integer, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class VesselVoyage(Base):
    """Computed vessel voyages from AIS position data."""

    __tablename__ = "vessel_voyages"

    voyage_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=func.gen_random_uuid(),
    )
    mmsi: Mapped[str] = mapped_column(String(9), nullable=False)
    departure_port: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    destination_port: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    eta: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    position_count: Mapped[int] = mapped_column(Integer, nullable=False)
    track_duration_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
