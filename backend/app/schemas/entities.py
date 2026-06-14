"""Pydantic schemas for entity data models.

Defines internal data representations for entity mentions and canonical entities
used across the entity extraction and resolution pipeline.
"""

import uuid
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class EntityMentionSchema(BaseModel):
    """Extracted entity mention from ingested data.

    Represents a single entity extraction with confidence scoring,
    span offsets, and source record reference per Requirements 5.1-5.4.
    """

    mention_id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        description="Unique identifier for the entity mention",
    )
    source_record_id: uuid.UUID = Field(
        ...,
        description="Reference to the originating ingested record",
    )
    entity_text: str = Field(
        ...,
        max_length=500,
        description="The extracted entity text",
    )
    entity_type: str = Field(
        ...,
        max_length=50,
        description="Entity type: Person, Organization, Location, Vessel, Aircraft, Event",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score for the extraction (0.0 to 1.0)",
    )
    span_start: int = Field(
        ...,
        ge=0,
        description="Start character offset in the source text",
    )
    span_end: int = Field(
        ...,
        ge=0,
        description="End character offset in the source text",
    )
    low_confidence: bool = Field(
        default=False,
        description="Flag indicating confidence < 0.5 (excluded from automatic KG insertion)",
    )
    canonical_entity_id: Optional[uuid.UUID] = Field(
        default=None,
        description="Reference to the resolved canonical entity (if resolved)",
    )
    extracted_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Timestamp when the entity was extracted",
    )

    @field_validator("span_end")
    @classmethod
    def validate_span_ordering(cls, v: int, info: Any) -> int:
        """Validate that span_end is greater than or equal to span_start."""
        if "span_start" in info.data and v < info.data["span_start"]:
            raise ValueError("span_end must be >= span_start")
        return v

    @field_validator("entity_type")
    @classmethod
    def validate_entity_type(cls, v: str) -> str:
        """Validate entity type is one of the supported types."""
        valid_types = {"Person", "Organization", "Location", "Vessel", "Aircraft", "Event"}
        if v not in valid_types:
            raise ValueError(
                f"entity_type must be one of: {', '.join(sorted(valid_types))}"
            )
        return v

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "source_record_id": "550e8400-e29b-41d4-a716-446655440000",
                    "entity_text": "Acme Corporation",
                    "entity_type": "Organization",
                    "confidence": 0.92,
                    "span_start": 15,
                    "span_end": 31,
                    "low_confidence": False,
                }
            ]
        }
    }


class CanonicalEntitySchema(BaseModel):
    """Resolved canonical entity representing a real-world entity.

    A deduplicated, resolved entity record that merges all references
    to the same real-world entity across data sources per Requirement 6.
    """

    entity_id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        description="Unique identifier for the canonical entity",
    )
    entity_type: str = Field(
        ...,
        max_length=50,
        description="Entity type: Person, Organization, Location, Vessel, Aircraft, Event",
    )
    primary_name: str = Field(
        ...,
        max_length=500,
        description="Primary display name for the entity",
    )
    aliases: list[str] = Field(
        default_factory=list,
        description="Alternative names/aliases for the entity",
    )
    attributes: dict[str, Any] = Field(
        default_factory=dict,
        description="Entity attributes as key-value pairs (up to 50 displayed)",
    )
    source_count: int = Field(
        default=1,
        ge=1,
        description="Number of data sources that reference this entity",
    )
    scoring_status: str = Field(
        default="pending",
        description="Scoring status: pending, scored, insufficient_data",
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Timestamp when the entity was first created",
    )
    updated_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Timestamp of the last update",
    )

    @field_validator("entity_type")
    @classmethod
    def validate_entity_type(cls, v: str) -> str:
        """Validate entity type is one of the supported types."""
        valid_types = {"Person", "Organization", "Location", "Vessel", "Aircraft", "Event"}
        if v not in valid_types:
            raise ValueError(
                f"entity_type must be one of: {', '.join(sorted(valid_types))}"
            )
        return v

    @field_validator("scoring_status")
    @classmethod
    def validate_scoring_status(cls, v: str) -> str:
        """Validate scoring status is one of the allowed values."""
        valid_statuses = {"pending", "scored", "insufficient_data"}
        if v not in valid_statuses:
            raise ValueError(
                f"scoring_status must be one of: {', '.join(sorted(valid_statuses))}"
            )
        return v

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "entity_type": "Person",
                    "primary_name": "John Smith",
                    "aliases": ["J. Smith", "Johnny Smith"],
                    "attributes": {"nationality": "US", "occupation": "Engineer"},
                    "source_count": 5,
                    "scoring_status": "scored",
                }
            ]
        }
    }
