"""SQLAlchemy model for the intelligence_reports table."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Float, String, Text, func
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class IntelligenceReport(Base):
    """LLM-generated intelligence reports."""

    __tablename__ = "intelligence_reports"

    report_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=func.gen_random_uuid(),
    )
    entity_ids: Mapped[list[uuid.UUID]] = mapped_column(
        ARRAY(UUID(as_uuid=True)), nullable=False
    )
    report_type: Mapped[str] = mapped_column(String(30), nullable=False)
    situation_summary: Mapped[str] = mapped_column(Text, nullable=False)
    patterns: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    hypotheses: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    evidence_chains: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    recommended_steps: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    generation_time_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    generated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
