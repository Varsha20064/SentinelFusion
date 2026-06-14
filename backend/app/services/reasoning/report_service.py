"""Intelligence Report storage service.

Provides async functions to store and retrieve Intelligence Reports
from the PostgreSQL intelligence_reports table.

Requirements traced: 9.2, 9.3, 9.4
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.intelligence_report import IntelligenceReport as IntelligenceReportModel
from app.services.reasoning.llm_reasoner import (
    ConfidenceLevel,
    EvidenceChain,
    Hypothesis,
    IdentifiedPattern,
    IntelligenceReport,
    SourceCitation,
)

logger = logging.getLogger(__name__)


async def store_report(
    report: IntelligenceReport,
    db: AsyncSession,
    report_type: str = "single_entity",
) -> str:
    """Store an Intelligence Report in the intelligence_reports PostgreSQL table.

    Serializes the IntelligenceReport dataclass into the ORM model columns
    and persists it to the database.

    Args:
        report: The IntelligenceReport dataclass produced by LLMReasoner.
        db: Async SQLAlchemy session.
        report_type: Type of report (single_entity or cluster).

    Returns:
        The report_id (UUID string) of the stored report.
    """
    report_id = uuid.UUID(report.report_id) if isinstance(report.report_id, str) else report.report_id

    db_report = IntelligenceReportModel(
        report_id=report_id,
        entity_ids=[
            eid if isinstance(eid, uuid.UUID) else uuid.UUID(str(eid))
            for eid in report.entity_ids
        ],
        report_type=report_type,
        situation_summary=report.situation_summary,
        patterns=[p.to_dict() for p in report.patterns],
        hypotheses=[h.to_dict() for h in report.hypotheses],
        evidence_chains=[ec.to_dict() for ec in report.evidence_chains],
        recommended_steps=report.recommended_steps,
        generation_time_seconds=report.generation_time_seconds,
        generated_at=report.generated_at,
    )

    db.add(db_report)
    await db.commit()
    await db.refresh(db_report)

    logger.info("Stored intelligence report %s", str(report_id))
    return str(report_id)


async def get_report(
    report_id: UUID,
    db: AsyncSession,
) -> IntelligenceReport | None:
    """Load a stored Intelligence Report by ID.

    Retrieves the report from PostgreSQL and reconstructs the
    IntelligenceReport dataclass from the stored JSON columns.

    Args:
        report_id: UUID of the report to retrieve.
        db: Async SQLAlchemy session.

    Returns:
        IntelligenceReport dataclass if found, None otherwise.
    """
    stmt = select(IntelligenceReportModel).where(
        IntelligenceReportModel.report_id == report_id
    )
    result = await db.execute(stmt)
    db_report = result.scalar_one_or_none()

    if db_report is None:
        return None

    # Reconstruct dataclass from stored data
    patterns = _deserialize_patterns(db_report.patterns)
    hypotheses = _deserialize_hypotheses(db_report.hypotheses)
    evidence_chains = _deserialize_evidence_chains(db_report.evidence_chains)

    report = IntelligenceReport(
        report_id=str(db_report.report_id),
        entity_ids=list(db_report.entity_ids),
        situation_summary=db_report.situation_summary,
        patterns=patterns,
        hypotheses=hypotheses,
        evidence_chains=evidence_chains,
        recommended_steps=db_report.recommended_steps,
        generated_at=db_report.generated_at,
        generation_time_seconds=db_report.generation_time_seconds,
    )

    return report


# ---------------------------------------------------------------------------
# Deserialization helpers
# ---------------------------------------------------------------------------


def _deserialize_patterns(data: Any) -> list[IdentifiedPattern]:
    """Deserialize patterns from JSONB storage.

    Args:
        data: List of pattern dictionaries from JSONB column.

    Returns:
        List of IdentifiedPattern dataclass instances.
    """
    if not data or not isinstance(data, list):
        return []

    patterns = []
    for item in data:
        if not isinstance(item, dict):
            continue
        patterns.append(
            IdentifiedPattern(
                pattern_id=item.get("pattern_id", str(uuid.uuid4())),
                description=item.get("description", ""),
                entities_involved=item.get("entities_involved", []),
                evidence_count=item.get("evidence_count", 0),
            )
        )
    return patterns


def _deserialize_hypotheses(data: Any) -> list[Hypothesis]:
    """Deserialize hypotheses from JSONB storage.

    Args:
        data: List of hypothesis dictionaries from JSONB column.

    Returns:
        List of Hypothesis dataclass instances.
    """
    if not data or not isinstance(data, list):
        return []

    hypotheses = []
    for item in data:
        if not isinstance(item, dict):
            continue

        # Reconstruct source citations
        supporting_sources = []
        for src in item.get("supporting_sources", []):
            if isinstance(src, dict):
                supporting_sources.append(
                    SourceCitation(
                        record_id=src.get("record_id", ""),
                        source_type=src.get("source_type", ""),
                        excerpt=src.get("excerpt", ""),
                    )
                )

        # Parse confidence level
        confidence_str = item.get("confidence", "low")
        try:
            confidence = ConfidenceLevel(confidence_str)
        except ValueError:
            confidence = ConfidenceLevel.LOW

        hypotheses.append(
            Hypothesis(
                hypothesis_id=item.get("hypothesis_id", str(uuid.uuid4())),
                statement=item.get("statement", ""),
                confidence=confidence,
                supporting_sources=supporting_sources,
                source_categories=set(item.get("source_categories", [])),
            )
        )
    return hypotheses


def _deserialize_evidence_chains(data: Any) -> list[EvidenceChain]:
    """Deserialize evidence chains from JSONB storage.

    Args:
        data: List of evidence chain dictionaries from JSONB column.

    Returns:
        List of EvidenceChain dataclass instances.
    """
    if not data or not isinstance(data, list):
        return []

    chains = []
    for item in data:
        if not isinstance(item, dict):
            continue

        # Reconstruct source citation links
        links = []
        for link in item.get("links", []):
            if isinstance(link, dict):
                links.append(
                    SourceCitation(
                        record_id=link.get("record_id", ""),
                        source_type=link.get("source_type", ""),
                        excerpt=link.get("excerpt", ""),
                    )
                )

        chains.append(
            EvidenceChain(
                chain_id=item.get("chain_id", str(uuid.uuid4())),
                hypothesis_id=item.get("hypothesis_id", ""),
                links=links,
                summary=item.get("summary", ""),
            )
        )
    return chains
