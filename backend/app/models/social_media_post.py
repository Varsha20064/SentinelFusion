"""SQLAlchemy model for the social_media_posts table."""

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import ARRAY, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base


class SocialMediaPost(Base):
    """Social media specific metadata, linked 1:1 to ingested_records."""

    __tablename__ = "social_media_posts"
    __table_args__ = (
        UniqueConstraint(
            "platform", "platform_post_id", name="uq_social_media_platform_post"
        ),
    )

    post_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("ingested_records.record_id"),
        primary_key=True,
    )
    platform: Mapped[str] = mapped_column(String(50), nullable=False)
    platform_post_id: Mapped[str] = mapped_column(String(200), nullable=False)
    author_handle: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    likes: Mapped[Optional[int]] = mapped_column(
        Integer, server_default="0", nullable=True
    )
    shares: Mapped[Optional[int]] = mapped_column(
        Integer, server_default="0", nullable=True
    )
    replies: Mapped[Optional[int]] = mapped_column(
        Integer, server_default="0", nullable=True
    )
    views: Mapped[Optional[int]] = mapped_column(
        Integer, server_default="0", nullable=True
    )
    media_urls: Mapped[Optional[list[str]]] = mapped_column(
        ARRAY(String), nullable=True
    )
    last_engagement_update: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Relationships
    ingested_record: Mapped["IngestedRecord"] = relationship(
        "IngestedRecord", back_populates="social_media_post"
    )
