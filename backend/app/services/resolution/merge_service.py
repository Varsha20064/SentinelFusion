"""Entity merge and provenance tracking service.

Provides analyst-confirmed merge of canonical entities and provenance
chain maintenance for tracking all source mentions, data sources, and
timestamps per canonical entity.

The merge operation:
- Merges multiple canonical entities into one target entity
- Updates all entity_mention references to point to the merged entity
- Updates all entity_provenance records to reference the merged entity
- Unions all aliases from merged entities
- Updates source_count on the merged entity
- Deletes old (merged-away) entities
- Completes within 5 seconds

Requirements traced: 6.5, 6.6
"""

import logging
import uuid
from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.canonical_entity import CanonicalEntity
from app.models.entity_mention import EntityMention
from app.models.entity_provenance import EntityProvenance

logger = logging.getLogger(__name__)


async def merge_canonical_entities(
    entity_ids: list[UUID],
    target_id: UUID | None,
    analyst_id: UUID,
    db: AsyncSession,
) -> str:
    """Merge multiple canonical entities into a single entity.

    When an analyst confirms a merge of two or more canonical entities,
    this function merges them into a single canonical entity and updates
    all associated references (entity_mentions, entity_provenance) within
    5 seconds of confirmation.

    The target entity absorbs all aliases, provenance records, and mentions
    from the other entities. Non-target entities are deleted after merge.

    Args:
        entity_ids: List of canonical entity UUIDs to merge (must contain >= 2).
        target_id: UUID of the entity that survives the merge.
            If None, the first entity in entity_ids is used as the target.
        analyst_id: UUID of the analyst who confirmed the merge.
        db: AsyncSession for database operations.

    Returns:
        The UUID string of the merged (surviving) canonical entity.

    Raises:
        ValueError: If fewer than 2 entity_ids are provided or target_id
            is not in entity_ids.
    """
    if len(entity_ids) < 2:
        raise ValueError("At least 2 entity_ids are required for a merge operation.")

    # Determine target entity
    if target_id is None:
        target_id = entity_ids[0]
    elif target_id not in entity_ids:
        raise ValueError(
            f"target_id {target_id} must be one of the provided entity_ids."
        )

    # IDs of entities that will be merged into the target (and then deleted)
    source_ids = [eid for eid in entity_ids if eid != target_id]

    logger.info(
        "Merging entities %s into target %s (analyst: %s)",
        [str(sid) for sid in source_ids],
        str(target_id),
        str(analyst_id),
    )

    # Step 1: Load target entity
    target_result = await db.execute(
        select(CanonicalEntity).where(CanonicalEntity.entity_id == target_id)
    )
    target_entity = target_result.scalar_one_or_none()

    if target_entity is None:
        raise ValueError(f"Target entity {target_id} not found in database.")

    # Step 2: Load source entities
    source_result = await db.execute(
        select(CanonicalEntity).where(CanonicalEntity.entity_id.in_(source_ids))
    )
    source_entities = source_result.scalars().all()

    if len(source_entities) != len(source_ids):
        found_ids = {e.entity_id for e in source_entities}
        missing = [str(sid) for sid in source_ids if sid not in found_ids]
        raise ValueError(f"Source entities not found: {missing}")

    # Step 3: Collect all unique aliases from all entities
    all_aliases: set[str] = set()

    # Add target entity aliases and primary name
    if target_entity.aliases:
        all_aliases.update(target_entity.aliases)
    all_aliases.add(target_entity.primary_name)

    # Add source entity aliases and primary names
    for source_entity in source_entities:
        if source_entity.aliases:
            all_aliases.update(source_entity.aliases)
        all_aliases.add(source_entity.primary_name)

    # Remove the target's primary name from aliases (it's already the primary name)
    all_aliases.discard(target_entity.primary_name)

    # Step 4: Update all entity_mentions to point to the target entity
    await db.execute(
        update(EntityMention)
        .where(EntityMention.canonical_entity_id.in_(source_ids))
        .values(canonical_entity_id=target_id)
    )

    # Step 5: Update all entity_provenance records to reference the target entity
    await db.execute(
        update(EntityProvenance)
        .where(EntityProvenance.canonical_entity_id.in_(source_ids))
        .values(canonical_entity_id=target_id)
    )

    # Step 6: Calculate new source_count (sum of all merged entities)
    total_source_count = (target_entity.source_count or 1)
    for source_entity in source_entities:
        total_source_count += (source_entity.source_count or 1)

    # Step 7: Update the target entity with merged data
    target_entity.aliases = sorted(all_aliases) if all_aliases else []
    target_entity.source_count = total_source_count
    target_entity.updated_at = datetime.now(timezone.utc)

    # Step 8: Delete source entities (they have been absorbed into target)
    await db.execute(
        delete(CanonicalEntity).where(CanonicalEntity.entity_id.in_(source_ids))
    )

    # Commit the transaction
    await db.commit()

    logger.info(
        "Entity merge completed: target=%s, merged_count=%d, "
        "new_alias_count=%d, new_source_count=%d",
        str(target_id),
        len(source_ids),
        len(all_aliases),
        total_source_count,
    )

    return str(target_id)


async def record_provenance(
    canonical_entity_id: UUID,
    mention_id: UUID,
    source_record_id: UUID,
    source_type: str,
    db: AsyncSession,
) -> str:
    """Create an EntityProvenance record linking a canonical entity to source evidence.

    Maintains the provenance chain for a canonical entity by recording which
    mention, from which source, contributed to the entity's resolution.

    Args:
        canonical_entity_id: UUID of the canonical entity.
        mention_id: UUID of the entity mention that contributed.
        source_record_id: UUID of the ingested record containing the mention.
        source_type: Type of data source (e.g., 'news', 'social_media', 'flight', 'maritime').
        db: AsyncSession for database operations.

    Returns:
        The UUID string of the created provenance record.
    """
    provenance_id = uuid.uuid4()

    provenance = EntityProvenance(
        provenance_id=provenance_id,
        canonical_entity_id=canonical_entity_id,
        mention_id=mention_id,
        source_record_id=source_record_id,
        source_type=source_type,
        contributed_at=datetime.now(timezone.utc),
    )

    db.add(provenance)
    await db.flush()

    logger.info(
        "Provenance recorded: provenance_id=%s, canonical_entity=%s, "
        "mention=%s, source_record=%s, source_type=%s",
        str(provenance_id),
        str(canonical_entity_id),
        str(mention_id),
        str(source_record_id),
        source_type,
    )

    return str(provenance_id)
