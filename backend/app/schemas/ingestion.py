"""Pydantic schemas for ingestion data models.

Defines internal data representations for normalized records, flight positions,
and vessel positions used across the ingestion pipeline.
"""

import uuid
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class NormalizedRecord(BaseModel):
    """Base record for all ingested data.

    Contains the minimum required fields per Requirement 13.1:
    source identifier, timestamp, raw content, and extracted entity fields.
    """

    record_id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        description="Unique identifier for the record",
    )
    source_type: str = Field(
        ...,
        max_length=50,
        description="Type of data source: 'news', 'social_media', 'flight', 'maritime'",
    )
    source_identifier: str = Field(
        ...,
        max_length=500,
        description="Identifier of the data source (feed URL, API endpoint, etc.)",
    )
    title: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Article/record title (up to 500 characters)",
    )
    body_text: Optional[str] = Field(
        default=None,
        max_length=100000,
        description="Body text content (up to 100,000 characters, HTML stripped)",
    )
    raw_content: Optional[dict[str, Any]] = Field(
        default=None,
        description="Original raw content as JSON",
    )
    publication_date: Optional[datetime] = Field(
        default=None,
        description="Publication date from the source",
    )
    author: Optional[str] = Field(
        default=None,
        max_length=200,
        description="Author of the content",
    )
    source_url: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="URL of the original source",
    )
    source_reliability: Optional[int] = Field(
        default=None,
        ge=1,
        le=5,
        description="Source reliability rating (1=lowest, 5=highest)",
    )
    content_hash: Optional[str] = Field(
        default=None,
        max_length=64,
        description="SHA-256 content hash for deduplication",
    )
    ingested_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Timestamp when the record was ingested",
    )
    processing_status: str = Field(
        default="pending",
        max_length=20,
        description="Processing status: pending, processing, completed, failed",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "source_type": "news",
                    "source_identifier": "https://feeds.example.com/rss",
                    "title": "Breaking News Article",
                    "body_text": "Article body text content...",
                    "publication_date": "2024-01-15T10:30:00Z",
                    "author": "John Doe",
                    "source_url": "https://example.com/article/123",
                    "source_reliability": 4,
                    "processing_status": "pending",
                }
            ]
        }
    }


class FlightPositionSchema(BaseModel):
    """Flight position data from ADS-B tracking.

    Validates position data against the ranges specified in Requirement 3.2:
    latitude [-90, 90], longitude [-180, 180], altitude [0, 60000]ft,
    heading [0, 360] degrees, velocity [0, 2000]kt.
    """

    position_id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        description="Unique identifier for the position record",
    )
    record_id: Optional[uuid.UUID] = Field(
        default=None,
        description="Reference to the parent ingested record",
    )
    callsign: Optional[str] = Field(
        default=None,
        max_length=8,
        description="Aircraft callsign (up to 8 characters)",
    )
    icao24: str = Field(
        ...,
        max_length=6,
        min_length=6,
        description="ICAO24 aircraft identifier (6 hexadecimal characters)",
    )
    latitude: float = Field(
        ...,
        ge=-90.0,
        le=90.0,
        description="Latitude in degrees (-90 to 90)",
    )
    longitude: float = Field(
        ...,
        ge=-180.0,
        le=180.0,
        description="Longitude in degrees (-180 to 180)",
    )
    altitude_feet: Optional[int] = Field(
        default=None,
        ge=0,
        le=60000,
        description="Altitude in feet (0 to 60,000)",
    )
    heading: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=360.0,
        description="Heading in degrees (0 to 360)",
    )
    velocity_knots: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2000.0,
        description="Velocity in knots (0 to 2,000)",
    )
    signal_lost: bool = Field(
        default=False,
        description="Whether the aircraft signal has been lost",
    )
    recorded_at: datetime = Field(
        ...,
        description="Timestamp when the position was recorded",
    )

    @field_validator("icao24")
    @classmethod
    def validate_icao24_hex(cls, v: str) -> str:
        """Validate that icao24 is a valid hexadecimal string."""
        try:
            int(v, 16)
        except ValueError:
            raise ValueError("icao24 must be a valid 6-character hexadecimal string")
        return v.lower()

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "callsign": "BAW123",
                    "icao24": "a1b2c3",
                    "latitude": 51.4775,
                    "longitude": -0.4614,
                    "altitude_feet": 35000,
                    "heading": 270.5,
                    "velocity_knots": 450.0,
                    "signal_lost": False,
                    "recorded_at": "2024-01-15T10:30:00Z",
                }
            ]
        }
    }


class VesselPositionSchema(BaseModel):
    """Vessel position data from AIS tracking.

    Validates position data against the ranges specified in Requirement 4.2:
    latitude [-90, 90], longitude [-180, 180], speed [0, 102.2]kt,
    course [0, 359.9] degrees, heading [0, 359] degrees.
    """

    position_id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        description="Unique identifier for the position record",
    )
    record_id: Optional[uuid.UUID] = Field(
        default=None,
        description="Reference to the parent ingested record",
    )
    mmsi: str = Field(
        ...,
        max_length=9,
        description="Maritime Mobile Service Identity (9 digits)",
    )
    imo_number: Optional[str] = Field(
        default=None,
        max_length=10,
        description="IMO number (optional)",
    )
    vessel_name: Optional[str] = Field(
        default=None,
        max_length=200,
        description="Vessel name (optional)",
    )
    latitude: float = Field(
        ...,
        ge=-90.0,
        le=90.0,
        description="Latitude in degrees (-90 to 90)",
    )
    longitude: float = Field(
        ...,
        ge=-180.0,
        le=180.0,
        description="Longitude in degrees (-180 to 180)",
    )
    speed_over_ground: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=102.2,
        description="Speed over ground in knots (0 to 102.2)",
    )
    course_over_ground: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=359.9,
        description="Course over ground in degrees (0 to 359.9)",
    )
    heading: Optional[int] = Field(
        default=None,
        ge=0,
        le=359,
        description="Heading in degrees (0 to 359)",
    )
    vessel_status: str = Field(
        default="active",
        description="Vessel status: active, signal_lost, dark_vessel",
    )
    recorded_at: datetime = Field(
        ...,
        description="Timestamp when the position was recorded",
    )

    @field_validator("mmsi")
    @classmethod
    def validate_mmsi(cls, v: str) -> str:
        """Validate that MMSI is a numeric string of up to 9 digits."""
        if not v.isdigit():
            raise ValueError("MMSI must be a numeric string")
        return v

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "mmsi": "123456789",
                    "imo_number": "9876543",
                    "vessel_name": "MV Example",
                    "latitude": 51.4775,
                    "longitude": -0.4614,
                    "speed_over_ground": 12.5,
                    "course_over_ground": 180.0,
                    "heading": 179,
                    "vessel_status": "active",
                    "recorded_at": "2024-01-15T10:30:00Z",
                }
            ]
        }
    }
