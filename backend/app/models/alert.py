"""SQLAlchemy models for the alerts and alert_audit_trail tables."""

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, String, func
from sqlalchemy.dialects.postgresql import ARRAY, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base


class Alert(Base):
    """Generated alerts for analyst notification."""

    __tablename__ = "alerts"
    __table_args__ = (
        CheckConstraint(
            "severity IN ('critical', 'high', 'medium', 'low')",
            name="ck_alerts_severity",
        ),
    )

    alert_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=func.gen_random_uuid(),
    )
    severity: Mapped[str] = mapped_column(String(10), nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    summary: Mapped[str] = mapped_column(String(2000), nullable=False)
    trigger_type: Mapped[str] = mapped_column(String(50), nullable=False)
    source_event_id: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    entity_references: Mapped[Optional[list[uuid.UUID]]] = mapped_column(
        ARRAY(UUID(as_uuid=True)), server_default="{}", nullable=True
    )
    composite_alert_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("alerts.alert_id"),
        nullable=True,
    )
    acknowledged_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    acknowledged_by: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), nullable=True
    )
    escalated: Mapped[Optional[bool]] = mapped_column(
        Boolean, server_default="false", nullable=True
    )
    notes: Mapped[Optional[str]] = mapped_column(String(5000), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    # Self-referential relationship for composite alerts
    composite_alert: Mapped[Optional["Alert"]] = relationship(
        "Alert", remote_side=[alert_id], backref="sub_alerts"
    )

    # Relationship to audit trail
    audit_trail: Mapped[list["AlertAuditTrail"]] = relationship(
        "AlertAuditTrail", back_populates="alert"
    )


class AlertAuditTrail(Base):
    """Alert action audit trail for tracking analyst actions."""

    __tablename__ = "alert_audit_trail"

    audit_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=func.gen_random_uuid(),
    )
    alert_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("alerts.alert_id"),
        nullable=False,
    )
    action: Mapped[str] = mapped_column(String(50), nullable=False)
    analyst_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(String(5000), nullable=True)
    performed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    # Relationships
    alert: Mapped["Alert"] = relationship("Alert", back_populates="audit_trail")
