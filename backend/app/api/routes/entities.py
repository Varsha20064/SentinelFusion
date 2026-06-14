"""Entity management API routes for SentinelFusion.

Provides REST endpoints for entity search/list, entity profiles with provenance,
relationships, timeline, threat score with explanation, analyst merge, and
review queue operations.

Requirements traced: 11.3, 11.4, 13.3
"""

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_active_user
from app.core.database import get_db
from app.core.neo4j_client import execute_read_query
from app.core.rbac import UserRole, require_role
from app.models.canonical_entity import CanonicalEntity
from app.models.entity_mention import EntityMention
from app.models.entity_provenance import EntityProvenance
from app.models.threat_score import ThreatScore, ThreatScoreHistory
from app.models.user import User
from app.services.resolution.merge_service import merge_canonical_entities
from app.services.scoring.score_change_detector import ScoreChangeDetector

logger = logging.getLogger(__name__)

router = APIRouter()


# --------------------------------------------------------------------------
# Response schemas
# --------------------------------------------------------------------------


class EntitySearchResult(BaseModel):
    """Individual entity in search results."""

    entity_id: str
    entity_type: str
    primary_name: str
    aliases: list[str] = Field(default_factory=list)
    source_count: int = 1
    scoring_status: Optional[str] = None
    threat_score: Optional[int] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class EntitySearchResponse(BaseModel):
    """Paginated entity search response."""

    results: list[EntitySearchResult]
    total: int
    limit: int
    offset: int


class ProvenanceRecord(BaseModel):
    """Provenance record for an entity."""

    provenance_id: str
    mention_id: str
    source_record_id: str
    source_type: str
    contributed_at: Optional[datetime] = None


class EntityProfileResponse(BaseModel):
    """Full entity profile with provenance."""

    entity_id: str
    entity_type: str
    primary_name: str
    aliases: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    source_count: int = 1
    scoring_status: Optional[str] = None
    threat_score: Optional[int] = None
    provenance: list[ProvenanceRecord] = Field(default_factory=list)
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class RelationshipResponse(BaseModel):
    """Entity relationship from the knowledge graph."""

    source_entity_id: str
    target_entity_id: str
    target_name: str
    target_type: str
    relationship_type: str
    weight: int = 1
    confidence: float = 0.0
    stale: bool = False


class EntityRelationshipsResponse(BaseModel):
    """Collection of entity relationships."""

    entity_id: str
    relationships: list[RelationshipResponse]
    total: int


class TimelineEvent(BaseModel):
    """Single event in the entity activity timeline."""

    event_type: str
    timestamp: datetime
    description: str
    source_type: Optional[str] = None
    source_record_id: Optional[str] = None


class EntityTimelineResponse(BaseModel):
    """Entity activity timeline for the last 90 days."""

    entity_id: str
    events: list[TimelineEvent]
    period_start: datetime
    period_end: datetime


class ScoreBreakdownFactor(BaseModel):
    """Score factor breakdown for explainability."""

    category: str
    raw_value: float = 0.0
    weight: float = 0.0
    contribution: float = 0.0
    percentage: float = 0.0
    description: str = ""


class ThreatScoreResponse(BaseModel):
    """Threat score with explanation breakdown."""

    entity_id: str
    score: int
    scoring_status: str
    computed_at: Optional[datetime] = None
    breakdown: list[ScoreBreakdownFactor] = Field(default_factory=list)


class MergeRequest(BaseModel):
    """Request body for entity merge operation."""

    entity_ids: list[str] = Field(
        ..., min_length=2, description="At least 2 entity IDs to merge"
    )
    target_id: Optional[str] = Field(
        None, description="Target entity ID (survivor). Defaults to first entity."
    )


class MergeResponse(BaseModel):
    """Response from a merge operation."""

    merged_entity_id: str
    merged_count: int
    message: str


class ReviewQueueItem(BaseModel):
    """Entity flagged for analyst review."""

    entity_id: str
    entity_type: str
    primary_name: str
    reason: str
    flagged_at: Optional[datetime] = None
    source_count: int = 1


class ReviewQueueResponse(BaseModel):
    """Entities pending analyst review."""

    items: list[ReviewQueueItem]
    total: int


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------


@router.get(
    "",
    response_model=EntitySearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Search/list entities",
    description="Search entities by name, type, attribute, score range, or geographic bounding box. Returns up to 100 results.",
)
async def search_entities(
    name: Optional[str] = Query(None, description="Filter by entity name (partial match)"),
    entity_type: Optional[str] = Query(None, description="Filter by entity type"),
    score_min: Optional[int] = Query(None, ge=0, le=100, description="Minimum threat score"),
    score_max: Optional[int] = Query(None, ge=0, le=100, description="Maximum threat score"),
    attribute_key: Optional[str] = Query(None, description="Attribute key to filter on"),
    attribute_value: Optional[str] = Query(None, description="Attribute value to match"),
    bbox_min_lat: Optional[float] = Query(None, ge=-90, le=90, description="Bounding box min latitude"),
    bbox_max_lat: Optional[float] = Query(None, ge=-90, le=90, description="Bounding box max latitude"),
    bbox_min_lon: Optional[float] = Query(None, ge=-180, le=180, description="Bounding box min longitude"),
    bbox_max_lon: Optional[float] = Query(None, ge=-180, le=180, description="Bounding box max longitude"),
    limit: int = Query(100, ge=1, le=100, description="Maximum results (up to 100)"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> EntitySearchResponse:
    """Search and list entities with filtering.

    Supports querying by name (partial match), type, attribute value,
    score range (0-100), and geographic bounding box. Returns up to
    100 ranked results within 2 seconds.

    Args:
        name: Partial name match filter.
        entity_type: Exact entity type filter.
        score_min: Minimum threat score filter.
        score_max: Maximum threat score filter.
        attribute_key: Attribute key to filter on.
        attribute_value: Attribute value to match.
        bbox_min_lat: Bounding box minimum latitude.
        bbox_max_lat: Bounding box maximum latitude.
        bbox_min_lon: Bounding box minimum longitude.
        bbox_max_lon: Bounding box maximum longitude.
        limit: Maximum number of results (default 100, max 100).
        offset: Pagination offset.
        current_user: Authenticated user.
        db: Database session.

    Returns:
        EntitySearchResponse with matching entities.
    """
    # Build query with filters
    query = select(CanonicalEntity)
    count_query = select(func.count(CanonicalEntity.entity_id))
    conditions = []

    if name:
        conditions.append(
            or_(
                CanonicalEntity.primary_name.ilike(f"%{name}%"),
                CanonicalEntity.aliases.any(name),
            )
        )

    if entity_type:
        conditions.append(CanonicalEntity.entity_type == entity_type)

    if attribute_key and attribute_value:
        # JSONB attribute filtering
        conditions.append(
            CanonicalEntity.attributes[attribute_key].astext == attribute_value
        )

    # Geographic bounding box filtering (for entities with lat/lon attributes)
    if all(v is not None for v in [bbox_min_lat, bbox_max_lat, bbox_min_lon, bbox_max_lon]):
        conditions.append(
            and_(
                CanonicalEntity.attributes["latitude"].astext.cast(float) >= bbox_min_lat,
                CanonicalEntity.attributes["latitude"].astext.cast(float) <= bbox_max_lat,
                CanonicalEntity.attributes["longitude"].astext.cast(float) >= bbox_min_lon,
                CanonicalEntity.attributes["longitude"].astext.cast(float) <= bbox_max_lon,
            )
        )

    if conditions:
        query = query.where(and_(*conditions))
        count_query = count_query.where(and_(*conditions))

    # Handle score range filtering via a subquery on threat_scores
    if score_min is not None or score_max is not None:
        # Subquery to get latest score per entity
        latest_score_subquery = (
            select(
                ThreatScore.entity_id,
                ThreatScore.score,
            )
            .distinct(ThreatScore.entity_id)
            .order_by(ThreatScore.entity_id, ThreatScore.computed_at.desc())
            .subquery()
        )

        query = query.join(
            latest_score_subquery,
            CanonicalEntity.entity_id == latest_score_subquery.c.entity_id,
        )
        count_query = count_query.join(
            latest_score_subquery,
            CanonicalEntity.entity_id == latest_score_subquery.c.entity_id,
        )

        if score_min is not None:
            query = query.where(latest_score_subquery.c.score >= score_min)
            count_query = count_query.where(latest_score_subquery.c.score >= score_min)
        if score_max is not None:
            query = query.where(latest_score_subquery.c.score <= score_max)
            count_query = count_query.where(latest_score_subquery.c.score <= score_max)

    # Get total count
    count_result = await db.execute(count_query)
    total = count_result.scalar() or 0

    # Apply pagination and execute
    query = query.order_by(CanonicalEntity.updated_at.desc())
    query = query.limit(limit).offset(offset)

    result = await db.execute(query)
    entities = result.scalars().all()

    # Fetch latest threat scores for returned entities
    entity_ids = [e.entity_id for e in entities]
    score_map: dict[uuid.UUID, int] = {}

    if entity_ids:
        score_result = await db.execute(
            select(ThreatScore.entity_id, ThreatScore.score)
            .where(ThreatScore.entity_id.in_(entity_ids))
            .distinct(ThreatScore.entity_id)
            .order_by(ThreatScore.entity_id, ThreatScore.computed_at.desc())
        )
        for row in score_result:
            score_map[row.entity_id] = row.score

    results = [
        EntitySearchResult(
            entity_id=str(e.entity_id),
            entity_type=e.entity_type,
            primary_name=e.primary_name,
            aliases=e.aliases or [],
            source_count=e.source_count or 1,
            scoring_status=e.scoring_status,
            threat_score=score_map.get(e.entity_id),
            created_at=e.created_at,
            updated_at=e.updated_at,
        )
        for e in entities
    ]

    return EntitySearchResponse(
        results=results,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/review-queue",
    response_model=ReviewQueueResponse,
    status_code=status.HTTP_200_OK,
    summary="Get review queue",
    description="Get entities flagged for analyst review.",
)
async def get_review_queue(
    limit: int = Query(50, ge=1, le=100),
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> ReviewQueueResponse:
    """Get entities flagged for analyst review.

    Returns entities with unresolved mentions (multiple candidates above
    threshold) or contradictory attributes requiring analyst resolution.

    Args:
        limit: Maximum items to return.
        current_user: Authenticated user.
        db: Database session.

    Returns:
        ReviewQueueResponse with flagged entities.
    """
    # Find entities with mentions that lack a canonical_entity_id (unresolved)
    # or entities in a pending review state
    unresolved_mentions_query = (
        select(
            EntityMention.entity_text,
            EntityMention.entity_type,
            EntityMention.extracted_at,
            EntityMention.source_record_id,
        )
        .where(
            and_(
                EntityMention.canonical_entity_id.is_(None),
                EntityMention.low_confidence == False,  # noqa: E712
            )
        )
        .order_by(EntityMention.extracted_at.desc())
        .limit(limit)
    )

    result = await db.execute(unresolved_mentions_query)
    unresolved = result.all()

    items = [
        ReviewQueueItem(
            entity_id=str(row.source_record_id),
            entity_type=row.entity_type,
            primary_name=row.entity_text,
            reason="Unresolved entity mention - requires analyst review",
            flagged_at=row.extracted_at,
            source_count=1,
        )
        for row in unresolved
    ]

    return ReviewQueueResponse(items=items, total=len(items))


@router.get(
    "/{entity_id}",
    response_model=EntityProfileResponse,
    status_code=status.HTTP_200_OK,
    summary="Get entity profile",
    description="Get entity profile with full provenance chain.",
)
async def get_entity_profile(
    entity_id: str,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> EntityProfileResponse:
    """Get entity profile with full provenance.

    Loads entity details, provenance chain, and latest threat score
    for display within 2 seconds.

    Args:
        entity_id: UUID of the entity.
        current_user: Authenticated user.
        db: Database session.

    Returns:
        EntityProfileResponse with full entity details and provenance.

    Raises:
        HTTPException 404: If entity not found.
    """
    try:
        entity_uuid = uuid.UUID(entity_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid entity ID format: {entity_id}",
        )

    # Load entity
    result = await db.execute(
        select(CanonicalEntity).where(CanonicalEntity.entity_id == entity_uuid)
    )
    entity = result.scalar_one_or_none()

    if entity is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Entity with ID '{entity_id}' not found",
        )

    # Load provenance records
    prov_result = await db.execute(
        select(EntityProvenance)
        .where(EntityProvenance.canonical_entity_id == entity_uuid)
        .order_by(EntityProvenance.contributed_at.desc())
    )
    provenance_records = prov_result.scalars().all()

    provenance = [
        ProvenanceRecord(
            provenance_id=str(p.provenance_id),
            mention_id=str(p.mention_id),
            source_record_id=str(p.source_record_id),
            source_type=p.source_type,
            contributed_at=p.contributed_at,
        )
        for p in provenance_records
    ]

    # Get latest threat score
    score_result = await db.execute(
        select(ThreatScore.score)
        .where(ThreatScore.entity_id == entity_uuid)
        .order_by(ThreatScore.computed_at.desc())
        .limit(1)
    )
    threat_score = score_result.scalar_one_or_none()

    return EntityProfileResponse(
        entity_id=str(entity.entity_id),
        entity_type=entity.entity_type,
        primary_name=entity.primary_name,
        aliases=entity.aliases or [],
        attributes=entity.attributes or {},
        source_count=entity.source_count or 1,
        scoring_status=entity.scoring_status,
        threat_score=threat_score,
        provenance=provenance,
        created_at=entity.created_at,
        updated_at=entity.updated_at,
    )


@router.get(
    "/{entity_id}/relationships",
    response_model=EntityRelationshipsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get entity relationships",
    description="Get entity relationships from the Neo4j knowledge graph.",
)
async def get_entity_relationships(
    entity_id: str,
    current_user: User = Depends(get_current_active_user),
) -> EntityRelationshipsResponse:
    """Get entity relationships from Neo4j.

    Queries the knowledge graph for all relationships connected to
    the specified entity (both incoming and outgoing).

    Args:
        entity_id: UUID of the entity.
        current_user: Authenticated user.

    Returns:
        EntityRelationshipsResponse with all relationships.

    Raises:
        HTTPException 400: If entity ID is invalid.
    """
    try:
        uuid.UUID(entity_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid entity ID format: {entity_id}",
        )

    # Query Neo4j for relationships
    query = """
        MATCH (source:Entity {entity_id: $entity_id})-[r]->(target:Entity)
        RETURN source.entity_id AS source_id,
               target.entity_id AS target_id,
               target.primary_name AS target_name,
               target.entity_type AS target_type,
               type(r) AS rel_type,
               r.weight AS weight,
               r.confidence AS confidence,
               r.stale AS stale
        UNION
        MATCH (source:Entity)-[r]->(target:Entity {entity_id: $entity_id})
        RETURN source.entity_id AS source_id,
               target.entity_id AS target_id,
               source.primary_name AS target_name,
               source.entity_type AS target_type,
               type(r) AS rel_type,
               r.weight AS weight,
               r.confidence AS confidence,
               r.stale AS stale
    """
    params = {"entity_id": entity_id}

    try:
        records = await execute_read_query(query, params)
    except Exception as e:
        logger.error("Failed to query Neo4j for entity relationships: %s", e)
        records = []

    relationships = [
        RelationshipResponse(
            source_entity_id=record.get("source_id", ""),
            target_entity_id=record.get("target_id", ""),
            target_name=record.get("target_name", "Unknown"),
            target_type=record.get("target_type", "Unknown"),
            relationship_type=record.get("rel_type", "RELATED_TO").lower(),
            weight=record.get("weight", 1) or 1,
            confidence=record.get("confidence", 0.0) or 0.0,
            stale=record.get("stale", False) or False,
        )
        for record in records
    ]

    return EntityRelationshipsResponse(
        entity_id=entity_id,
        relationships=relationships,
        total=len(relationships),
    )


@router.get(
    "/{entity_id}/timeline",
    response_model=EntityTimelineResponse,
    status_code=status.HTTP_200_OK,
    summary="Get entity activity timeline",
    description="Get entity activity timeline for the last 90 days.",
)
async def get_entity_timeline(
    entity_id: str,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> EntityTimelineResponse:
    """Get entity activity timeline (last 90 days).

    Aggregates entity mentions and provenance records to construct
    a timeline of entity activity over the last 90 days.

    Args:
        entity_id: UUID of the entity.
        current_user: Authenticated user.
        db: Database session.

    Returns:
        EntityTimelineResponse with timeline events.

    Raises:
        HTTPException 400: If entity ID is invalid.
        HTTPException 404: If entity not found.
    """
    try:
        entity_uuid = uuid.UUID(entity_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid entity ID format: {entity_id}",
        )

    # Verify entity exists
    entity_result = await db.execute(
        select(CanonicalEntity.entity_id).where(
            CanonicalEntity.entity_id == entity_uuid
        )
    )
    if entity_result.scalar_one_or_none() is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Entity with ID '{entity_id}' not found",
        )

    now = datetime.now(timezone.utc)
    period_start = now - timedelta(days=90)

    # Get entity mentions within last 90 days
    mentions_result = await db.execute(
        select(EntityMention)
        .where(
            and_(
                EntityMention.canonical_entity_id == entity_uuid,
                EntityMention.extracted_at >= period_start,
            )
        )
        .order_by(EntityMention.extracted_at.desc())
    )
    mentions = mentions_result.scalars().all()

    # Get score change history within last 90 days
    history_result = await db.execute(
        select(ThreatScoreHistory)
        .where(
            and_(
                ThreatScoreHistory.entity_id == entity_uuid,
                ThreatScoreHistory.recorded_at >= period_start,
            )
        )
        .order_by(ThreatScoreHistory.recorded_at.desc())
    )
    score_changes = history_result.scalars().all()

    events: list[TimelineEvent] = []

    # Mention events
    for mention in mentions:
        events.append(
            TimelineEvent(
                event_type="entity_mention",
                timestamp=mention.extracted_at,
                description=f"Mentioned as '{mention.entity_text}' ({mention.entity_type})",
                source_record_id=str(mention.source_record_id),
            )
        )

    # Score change events
    for change in score_changes:
        events.append(
            TimelineEvent(
                event_type="score_change",
                timestamp=change.recorded_at,
                description=(
                    f"Threat score changed: {change.previous_score} -> "
                    f"{change.new_score} (magnitude: {change.change_magnitude})"
                ),
            )
        )

    # Sort by timestamp descending
    events.sort(key=lambda e: e.timestamp, reverse=True)

    return EntityTimelineResponse(
        entity_id=entity_id,
        events=events,
        period_start=period_start,
        period_end=now,
    )


@router.get(
    "/{entity_id}/threat-score",
    response_model=ThreatScoreResponse,
    status_code=status.HTTP_200_OK,
    summary="Get threat score with explanation",
    description="Get entity threat score with factor breakdown and explanation.",
)
async def get_entity_threat_score(
    entity_id: str,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> ThreatScoreResponse:
    """Get threat score with explanation breakdown.

    Returns the latest threat score along with per-category indicator
    breakdown showing contribution and percentage share.

    Args:
        entity_id: UUID of the entity.
        current_user: Authenticated user.
        db: Database session.

    Returns:
        ThreatScoreResponse with score and explanation breakdown.

    Raises:
        HTTPException 400: If entity ID is invalid.
        HTTPException 404: If entity or score not found.
    """
    try:
        entity_uuid = uuid.UUID(entity_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid entity ID format: {entity_id}",
        )

    # Verify entity exists
    entity_result = await db.execute(
        select(CanonicalEntity.entity_id).where(
            CanonicalEntity.entity_id == entity_uuid
        )
    )
    if entity_result.scalar_one_or_none() is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Entity with ID '{entity_id}' not found",
        )

    # Get latest threat score
    score_result = await db.execute(
        select(ThreatScore)
        .where(ThreatScore.entity_id == entity_uuid)
        .order_by(ThreatScore.computed_at.desc())
        .limit(1)
    )
    score_record = score_result.scalar_one_or_none()

    if score_record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No threat score found for entity '{entity_id}'",
        )

    # Build breakdown from contributing_factors
    breakdown: list[ScoreBreakdownFactor] = []
    contributing_factors = score_record.contributing_factors or []

    total_contribution = sum(
        f.get("contribution", 0.0)
        for f in contributing_factors
        if isinstance(f, dict)
    )

    for factor in contributing_factors:
        if not isinstance(factor, dict):
            continue
        contribution = factor.get("contribution", 0.0)
        percentage = (
            (contribution / total_contribution * 100.0)
            if total_contribution > 0
            else 0.0
        )
        breakdown.append(
            ScoreBreakdownFactor(
                category=factor.get("category", "unknown"),
                raw_value=factor.get("raw_value", 0.0),
                weight=factor.get("weight", 0.0),
                contribution=contribution,
                percentage=round(percentage, 2),
                description=factor.get("description", ""),
            )
        )

    return ThreatScoreResponse(
        entity_id=entity_id,
        score=score_record.score,
        scoring_status=score_record.scoring_status,
        computed_at=score_record.computed_at,
        breakdown=breakdown,
    )


@router.post(
    "/merge",
    response_model=MergeResponse,
    status_code=status.HTTP_200_OK,
    summary="Merge entities",
    description="Analyst-confirmed entity merge. Requires Analyst or Admin role.",
)
async def merge_entities(
    merge_request: MergeRequest,
    current_user: User = Depends(require_role(UserRole.ADMIN, UserRole.ANALYST)),
    db: AsyncSession = Depends(get_db),
) -> MergeResponse:
    """Merge multiple canonical entities into one.

    Requires Analyst or Admin role. Merges entities within 5 seconds,
    updating all references across the knowledge graph.

    Args:
        merge_request: Merge request with entity IDs and optional target.
        current_user: Authenticated analyst or admin.
        db: Database session.

    Returns:
        MergeResponse with the merged entity ID.

    Raises:
        HTTPException 400: If the merge request is invalid.
        HTTPException 500: If the merge operation fails.
    """
    try:
        entity_uuids = [uuid.UUID(eid) for eid in merge_request.entity_ids]
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid entity ID format: {e}",
        )

    target_uuid = None
    if merge_request.target_id:
        try:
            target_uuid = uuid.UUID(merge_request.target_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid target ID format: {merge_request.target_id}",
            )

    try:
        merged_id = await merge_canonical_entities(
            entity_ids=entity_uuids,
            target_id=target_uuid,
            analyst_id=current_user.user_id,
            db=db,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        logger.error("Entity merge failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Entity merge operation failed",
        )

    return MergeResponse(
        merged_entity_id=merged_id,
        merged_count=len(entity_uuids),
        message=f"Successfully merged {len(entity_uuids)} entities into {merged_id}",
    )
