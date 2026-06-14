"""Score change detection and explainability for threat scoring.

Implements:
- score_entity: Computes score, stores in DB, detects >10 point changes,
  records history with top 5 factors.
- explain_score: Returns indicator breakdown with category contributions
  and percentages within 5 seconds.
- recalculate_connected_entities: Recalculates scores for all directly
  connected entities within 120 seconds of new evidence.

Requirements traced: 8.3, 8.4, 8.5
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from .threat_scorer import (
    IndicatorCategory,
    ScoringFactor,
    ThreatScoreResult,
    ThreatScorer,
)

logger = logging.getLogger(__name__)

# Threshold for recording score change events (Requirement 8.3)
SCORE_CHANGE_THRESHOLD = 10

# Maximum factors to record in history (Requirement 8.3)
MAX_TOP_FACTORS = 5

# Timeout for explain_score operation (Requirement 8.4)
EXPLAIN_TIMEOUT_SECONDS = 5.0

# Timeout for recalculate_connected_entities (Requirement 8.5)
RECALCULATE_TIMEOUT_SECONDS = 120.0


class ScoreChangeDetector:
    """Manages score computation, change detection, and explainability.

    Orchestrates the scoring pipeline including:
    - Computing new scores via ThreatScorer
    - Storing scores in the threat_scores table
    - Detecting significant changes (>10 points) and recording history
    - Providing score explanations with category breakdowns
    - Triggering cascade recalculations for connected entities

    Args:
        scorer: A ThreatScorer instance for computing scores.
        db_session_factory: Async session factory for PostgreSQL access.
        neo4j_read_fn: Callable to execute Neo4j read queries.
    """

    def __init__(
        self,
        scorer: ThreatScorer | None = None,
        db_session_factory=None,
        neo4j_read_fn=None,
    ) -> None:
        """Initialize the ScoreChangeDetector.

        Args:
            scorer: Optional ThreatScorer instance. Defaults to a fresh one.
            db_session_factory: Async session factory for database operations.
            neo4j_read_fn: Callable for reading connected entities from Neo4j.
        """
        self._scorer = scorer or ThreatScorer()
        self._db_session_factory = db_session_factory
        self._neo4j_read_fn = neo4j_read_fn

    async def score_entity(
        self,
        entity_id: uuid.UUID,
        indicator_data: dict[str, Any],
        db=None,
    ) -> ThreatScoreResult:
        """Compute score for an entity, store it, and detect changes.

        Computes the threat score, stores it in the threat_scores table,
        compares with the previous score, and if the change exceeds
        10 points, records a score change event in threat_score_history
        with the top 5 contributing factors.

        Args:
            entity_id: UUID of the entity to score.
            indicator_data: Dictionary of indicator category data.
            db: Optional async database session. If None, uses the
                session factory.

        Returns:
            ThreatScoreResult with the computed score, status, and factors.

        Requirements traced: 8.3
        """
        # Compute the new score
        result = self._scorer.compute_score(entity_id, indicator_data)

        # Store in database and detect changes
        if db is not None:
            await self._store_and_detect_change(entity_id, result, db)
        elif self._db_session_factory is not None:
            async with self._db_session_factory() as session:
                await self._store_and_detect_change(entity_id, result, session)
                await session.commit()

        return result

    async def explain_score(
        self,
        entity_id: uuid.UUID,
        db=None,
    ) -> dict[str, Any]:
        """Return indicator breakdown for the most recent score.

        Loads the most recent ThreatScore for the entity and returns
        a breakdown showing each indicator category's numeric contribution
        and its percentage share of the total score.

        Must respond within 5 seconds (Requirement 8.4).

        Args:
            entity_id: UUID of the entity to explain.
            db: Optional async database session.

        Returns:
            Dictionary with:
            - entity_id: str
            - score: int (0-100)
            - scoring_status: str
            - computed_at: ISO timestamp
            - breakdown: list of category breakdowns with:
                - category: str
                - raw_value: float
                - weight: float
                - contribution: float
                - percentage: float (percentage of total score)
                - description: str
            - total_score: int

        Raises:
            asyncio.TimeoutError: If computation exceeds 5 seconds.
            ValueError: If no score exists for the entity.

        Requirements traced: 8.4
        """
        try:
            return await asyncio.wait_for(
                self._explain_score_impl(entity_id, db),
                timeout=EXPLAIN_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            logger.error(
                "explain_score timed out for entity_id=%s (limit: %.0fs)",
                entity_id,
                EXPLAIN_TIMEOUT_SECONDS,
            )
            raise

    async def recalculate_connected_entities(
        self,
        entity_id: uuid.UUID,
        db=None,
        indicator_data_fn=None,
    ) -> list[str]:
        """Recalculate scores for all directly connected entities.

        Queries Neo4j for entities connected to entity_id by one or more
        relationship edges, then recalculates their scores.

        Must complete within 120 seconds (Requirement 8.5).

        Args:
            entity_id: UUID of the entity whose connections to recalculate.
            db: Optional async database session.
            indicator_data_fn: Optional async callable that accepts an
                entity_id (UUID) and returns indicator_data dict. Used to
                fetch fresh indicator data for each connected entity.
                If None, uses empty indicator data (resulting in
                insufficient_data status).

        Returns:
            List of entity_id strings that were recalculated.

        Raises:
            asyncio.TimeoutError: If computation exceeds 120 seconds.

        Requirements traced: 8.5
        """
        try:
            return await asyncio.wait_for(
                self._recalculate_connected_impl(
                    entity_id, db, indicator_data_fn
                ),
                timeout=RECALCULATE_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            logger.error(
                "recalculate_connected_entities timed out for entity_id=%s "
                "(limit: %.0fs)",
                entity_id,
                RECALCULATE_TIMEOUT_SECONDS,
            )
            raise

    # ------------------------------------------------------------------
    # Private implementation methods
    # ------------------------------------------------------------------

    async def _store_and_detect_change(
        self,
        entity_id: uuid.UUID,
        result: ThreatScoreResult,
        db,
    ) -> None:
        """Store the score and record change event if threshold exceeded.

        Args:
            entity_id: UUID of the entity.
            result: The computed ThreatScoreResult.
            db: Active async database session.
        """
        # Get previous score for comparison
        previous_score = await self._get_previous_score(entity_id, db)

        # Store new score
        await self._store_score(entity_id, result, db)

        # Detect change and record history
        if previous_score is not None:
            change_magnitude = abs(result.score - previous_score)
            if change_magnitude > SCORE_CHANGE_THRESHOLD:
                top_factors = self._get_top_factors(result.contributing_factors)
                await self._record_score_change(
                    entity_id=entity_id,
                    previous_score=previous_score,
                    new_score=result.score,
                    change_magnitude=change_magnitude,
                    top_factors=top_factors,
                    db=db,
                )
                logger.info(
                    "Score change detected for entity_id=%s: %d → %d "
                    "(change: %d, threshold: %d)",
                    entity_id,
                    previous_score,
                    result.score,
                    change_magnitude,
                    SCORE_CHANGE_THRESHOLD,
                )

    async def _get_previous_score(
        self,
        entity_id: uuid.UUID,
        db,
    ) -> int | None:
        """Get the most recent score for an entity.

        Args:
            entity_id: UUID of the entity.
            db: Active async database session.

        Returns:
            The previous score integer, or None if no previous score exists.
        """
        try:
            from sqlalchemy import select
            from app.models.threat_score import ThreatScore

            stmt = (
                select(ThreatScore.score)
                .where(ThreatScore.entity_id == entity_id)
                .order_by(ThreatScore.computed_at.desc())
                .limit(1)
            )
            result = await db.execute(stmt)
            row = result.scalar_one_or_none()
            return row
        except Exception as e:
            logger.warning(
                "Failed to get previous score for entity_id=%s: %s",
                entity_id,
                e,
            )
            return None

    async def _store_score(
        self,
        entity_id: uuid.UUID,
        result: ThreatScoreResult,
        db,
    ) -> None:
        """Store the computed score in the threat_scores table.

        Args:
            entity_id: UUID of the entity.
            result: The computed ThreatScoreResult.
            db: Active async database session.
        """
        try:
            from app.models.threat_score import ThreatScore

            score_record = ThreatScore(
                entity_id=entity_id,
                score=result.score,
                scoring_status=result.scoring_status,
                contributing_factors=self._serialize_factors(
                    result.contributing_factors
                ),
                computed_at=datetime.now(timezone.utc),
            )
            db.add(score_record)
            await db.flush()
        except Exception as e:
            logger.error(
                "Failed to store score for entity_id=%s: %s",
                entity_id,
                e,
            )

    async def _record_score_change(
        self,
        entity_id: uuid.UUID,
        previous_score: int,
        new_score: int,
        change_magnitude: int,
        top_factors: list[dict[str, Any]],
        db,
    ) -> None:
        """Record a score change event in threat_score_history.

        Args:
            entity_id: UUID of the entity.
            previous_score: The previous score value.
            new_score: The new score value.
            change_magnitude: Absolute change in points.
            top_factors: Top 5 contributing factors as dicts.
            db: Active async database session.
        """
        try:
            from app.models.threat_score import ThreatScoreHistory

            history_record = ThreatScoreHistory(
                entity_id=entity_id,
                previous_score=previous_score,
                new_score=new_score,
                change_magnitude=change_magnitude,
                top_factors=top_factors,
                recorded_at=datetime.now(timezone.utc),
            )
            db.add(history_record)
            await db.flush()
        except Exception as e:
            logger.error(
                "Failed to record score change for entity_id=%s: %s",
                entity_id,
                e,
            )

    async def _explain_score_impl(
        self,
        entity_id: uuid.UUID,
        db,
    ) -> dict[str, Any]:
        """Internal implementation of explain_score.

        Args:
            entity_id: UUID of the entity.
            db: Active async database session.

        Returns:
            Explanation dictionary.
        """
        # Load the most recent score
        score_data = await self._load_latest_score(entity_id, db)

        if score_data is None:
            raise ValueError(
                f"No score found for entity_id={entity_id}"
            )

        score_value = score_data["score"]
        scoring_status = score_data["scoring_status"]
        contributing_factors = score_data["contributing_factors"]
        computed_at = score_data["computed_at"]

        # Build breakdown with percentages
        breakdown = []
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
                {
                    "category": factor.get("category", "unknown"),
                    "raw_value": factor.get("raw_value", 0.0),
                    "weight": factor.get("weight", 0.0),
                    "contribution": contribution,
                    "percentage": round(percentage, 2),
                    "description": factor.get("description", ""),
                }
            )

        return {
            "entity_id": str(entity_id),
            "score": score_value,
            "scoring_status": scoring_status,
            "computed_at": (
                computed_at.isoformat()
                if isinstance(computed_at, datetime)
                else str(computed_at)
            ),
            "breakdown": breakdown,
            "total_score": score_value,
        }

    async def _load_latest_score(
        self,
        entity_id: uuid.UUID,
        db,
    ) -> dict[str, Any] | None:
        """Load the most recent ThreatScore for an entity from the DB.

        Args:
            entity_id: UUID of the entity.
            db: Active async database session.

        Returns:
            Dictionary with score data, or None if not found.
        """
        if db is None and self._db_session_factory is not None:
            async with self._db_session_factory() as session:
                return await self._query_latest_score(entity_id, session)
        elif db is not None:
            return await self._query_latest_score(entity_id, db)
        return None

    async def _query_latest_score(
        self,
        entity_id: uuid.UUID,
        db,
    ) -> dict[str, Any] | None:
        """Query the latest score from the database.

        Args:
            entity_id: UUID of the entity.
            db: Active async database session.

        Returns:
            Dictionary with score data, or None.
        """
        try:
            from sqlalchemy import select
            from app.models.threat_score import ThreatScore

            stmt = (
                select(ThreatScore)
                .where(ThreatScore.entity_id == entity_id)
                .order_by(ThreatScore.computed_at.desc())
                .limit(1)
            )
            result = await db.execute(stmt)
            record = result.scalar_one_or_none()
            if record is None:
                return None
            return {
                "score": record.score,
                "scoring_status": record.scoring_status,
                "contributing_factors": record.contributing_factors,
                "computed_at": record.computed_at,
            }
        except Exception as e:
            logger.error(
                "Failed to query latest score for entity_id=%s: %s",
                entity_id,
                e,
            )
            return None

    async def _recalculate_connected_impl(
        self,
        entity_id: uuid.UUID,
        db,
        indicator_data_fn,
    ) -> list[str]:
        """Internal implementation of recalculate_connected_entities.

        Args:
            entity_id: UUID of the source entity.
            db: Active async database session.
            indicator_data_fn: Async callable to get indicator data.

        Returns:
            List of recalculated entity_id strings.
        """
        # Query connected entities from Neo4j
        connected_ids = await self._get_connected_entity_ids(entity_id)

        if not connected_ids:
            logger.info(
                "No connected entities found for entity_id=%s",
                entity_id,
            )
            return []

        recalculated: list[str] = []

        for connected_id_str in connected_ids:
            try:
                connected_uuid = uuid.UUID(connected_id_str)

                # Get indicator data for connected entity
                if indicator_data_fn is not None:
                    indicator_data = await indicator_data_fn(connected_uuid)
                else:
                    indicator_data = {}

                # Recalculate score
                await self.score_entity(connected_uuid, indicator_data, db)
                recalculated.append(connected_id_str)

                logger.debug(
                    "Recalculated score for connected entity_id=%s",
                    connected_id_str,
                )
            except Exception as e:
                logger.error(
                    "Failed to recalculate score for connected "
                    "entity_id=%s: %s",
                    connected_id_str,
                    e,
                )

        logger.info(
            "Recalculated scores for %d/%d connected entities of %s",
            len(recalculated),
            len(connected_ids),
            entity_id,
        )
        return recalculated

    async def _get_connected_entity_ids(
        self,
        entity_id: uuid.UUID,
    ) -> list[str]:
        """Query Neo4j for all directly connected entity IDs.

        Finds entities connected by one or more relationship edges in
        either direction (incoming or outgoing).

        Args:
            entity_id: UUID of the source entity.

        Returns:
            List of connected entity_id strings.
        """
        if self._neo4j_read_fn is None:
            logger.warning(
                "No neo4j_read_fn configured; cannot query connected entities"
            )
            return []

        query = """
            MATCH (source:Entity {entity_id: $entity_id})-[r]-(connected:Entity)
            RETURN DISTINCT connected.entity_id AS entity_id
        """
        params = {"entity_id": str(entity_id)}

        try:
            records = await self._neo4j_read_fn(query, params)
            return [
                record["entity_id"]
                for record in records
                if record.get("entity_id")
            ]
        except Exception as e:
            logger.error(
                "Failed to query connected entities for entity_id=%s: %s",
                entity_id,
                e,
            )
            return []

    @staticmethod
    def _get_top_factors(
        factors: list[ScoringFactor],
    ) -> list[dict[str, Any]]:
        """Get the top 5 contributing factors ranked by contribution magnitude.

        Args:
            factors: List of ScoringFactor instances.

        Returns:
            List of top 5 factors as dictionaries.
        """
        sorted_factors = sorted(
            factors,
            key=lambda f: abs(f.contribution),
            reverse=True,
        )
        top = sorted_factors[:MAX_TOP_FACTORS]
        return [
            {
                "category": f.category.value,
                "raw_value": f.raw_value,
                "weight": f.weight,
                "contribution": f.contribution,
                "description": f.description,
            }
            for f in top
        ]

    @staticmethod
    def _serialize_factors(
        factors: list[ScoringFactor],
    ) -> list[dict[str, Any]]:
        """Serialize contributing factors for JSONB storage.

        Args:
            factors: List of ScoringFactor instances.

        Returns:
            List of factor dictionaries.
        """
        return [
            {
                "category": f.category.value,
                "raw_value": f.raw_value,
                "weight": f.weight,
                "contribution": f.contribution,
                "description": f.description,
            }
            for f in factors
        ]
