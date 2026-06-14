"""Duplicate detection for ingested records.

Provides URL-based and content hash (SHA-256) deduplication to prevent
storing the same article/record multiple times across feed polls.

Requirements traced: 1.5
"""

import logging

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.ingested_record import IngestedRecord

logger = logging.getLogger(__name__)


async def is_duplicate(
    db: AsyncSession,
    content_hash: str | None = None,
    source_url: str | None = None,
) -> bool:
    """Check if a record already exists based on content hash or source URL.

    Queries PostgreSQL for existing records matching either the content hash
    (SHA-256) or the source URL. If either match is found, the record is
    considered a duplicate.

    Args:
        db: Async SQLAlchemy database session.
        content_hash: SHA-256 content hash of the article (64-character hex string).
            If None, content hash check is skipped.
        source_url: Source URL of the article.
            If None, source URL check is skipped.

    Returns:
        True if a duplicate record exists, False otherwise.

    Raises:
        ValueError: If both content_hash and source_url are None.
    """
    if content_hash is None and source_url is None:
        raise ValueError(
            "At least one of content_hash or source_url must be provided "
            "for duplicate detection."
        )

    # Build conditions for the query
    conditions = []

    if content_hash is not None:
        conditions.append(IngestedRecord.content_hash == content_hash)

    if source_url is not None:
        conditions.append(IngestedRecord.source_url == source_url)

    # Query for any existing record matching either condition
    stmt = select(IngestedRecord.record_id).where(or_(*conditions)).limit(1)
    result = await db.execute(stmt)
    existing = result.scalar_one_or_none()

    if existing is not None:
        # Log the duplicate occurrence as required by Requirement 1.5
        logger.info(
            "Duplicate detected: content_hash=%s, source_url=%s, "
            "matched existing record_id=%s",
            content_hash,
            source_url,
            existing,
        )
        return True

    return False
