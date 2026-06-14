"""Unit tests for schemas and serialization utilities.

Tests Pydantic model validation, JSON serialization, payload size enforcement,
and round-trip fidelity per Requirements 13.2 and 13.4.
"""

import json
import uuid
from datetime import datetime, timezone

import pytest

from app.schemas.entities import CanonicalEntitySchema, EntityMentionSchema
from app.schemas.ingestion import (
    FlightPositionSchema,
    NormalizedRecord,
    VesselPositionSchema,
)
from app.schemas.serialization import (
    MAX_PAYLOAD_SIZE,
    PayloadTooLargeError,
    serialize_to_json,
    validate_payload_size,
    verify_round_trip,
)


class TestNormalizedRecord:
    """Tests for the NormalizedRecord schema."""

    def test_create_minimal_record(self) -> None:
        """Test creating a record with only required fields."""
        record = NormalizedRecord(
            source_type="news",
            source_identifier="https://feeds.example.com/rss",
        )
        assert record.source_type == "news"
        assert record.source_identifier == "https://feeds.example.com/rss"
        assert record.processing_status == "pending"
        assert record.record_id is not None

    def test_create_full_record(self) -> None:
        """Test creating a record with all fields populated."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        record = NormalizedRecord(
            source_type="news",
            source_identifier="https://feeds.example.com/rss",
            title="Test Article",
            body_text="Article body content",
            raw_content={"html": "<p>content</p>"},
            publication_date=now,
            author="John Doe",
            source_url="https://example.com/article",
            source_reliability=4,
            content_hash="abc123" * 10 + "abcd",
            ingested_at=now,
            processing_status="completed",
        )
        assert record.title == "Test Article"
        assert record.source_reliability == 4

    def test_source_reliability_validation(self) -> None:
        """Test that source_reliability must be between 1 and 5."""
        with pytest.raises(Exception):
            NormalizedRecord(
                source_type="news",
                source_identifier="test",
                source_reliability=0,
            )
        with pytest.raises(Exception):
            NormalizedRecord(
                source_type="news",
                source_identifier="test",
                source_reliability=6,
            )


class TestFlightPositionSchema:
    """Tests for the FlightPositionSchema."""

    def test_valid_flight_position(self) -> None:
        """Test creating a valid flight position."""
        pos = FlightPositionSchema(
            callsign="BAW123",
            icao24="a1b2c3",
            latitude=51.4775,
            longitude=-0.4614,
            altitude_feet=35000,
            heading=270.5,
            velocity_knots=450.0,
            recorded_at=datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc),
        )
        assert pos.icao24 == "a1b2c3"
        assert pos.latitude == 51.4775
        assert pos.signal_lost is False

    def test_icao24_hex_validation(self) -> None:
        """Test that icao24 must be valid hexadecimal."""
        with pytest.raises(Exception):
            FlightPositionSchema(
                icao24="zzzzzz",
                latitude=0.0,
                longitude=0.0,
                recorded_at=datetime.now(tz=timezone.utc),
            )

    def test_latitude_out_of_range(self) -> None:
        """Test that latitude must be between -90 and 90."""
        with pytest.raises(Exception):
            FlightPositionSchema(
                icao24="a1b2c3",
                latitude=91.0,
                longitude=0.0,
                recorded_at=datetime.now(tz=timezone.utc),
            )

    def test_longitude_out_of_range(self) -> None:
        """Test that longitude must be between -180 and 180."""
        with pytest.raises(Exception):
            FlightPositionSchema(
                icao24="a1b2c3",
                latitude=0.0,
                longitude=181.0,
                recorded_at=datetime.now(tz=timezone.utc),
            )

    def test_altitude_out_of_range(self) -> None:
        """Test that altitude must be between 0 and 60000."""
        with pytest.raises(Exception):
            FlightPositionSchema(
                icao24="a1b2c3",
                latitude=0.0,
                longitude=0.0,
                altitude_feet=70000,
                recorded_at=datetime.now(tz=timezone.utc),
            )

    def test_icao24_length_validation(self) -> None:
        """Test that icao24 must be exactly 6 characters."""
        with pytest.raises(Exception):
            FlightPositionSchema(
                icao24="a1b",
                latitude=0.0,
                longitude=0.0,
                recorded_at=datetime.now(tz=timezone.utc),
            )


class TestVesselPositionSchema:
    """Tests for the VesselPositionSchema."""

    def test_valid_vessel_position(self) -> None:
        """Test creating a valid vessel position."""
        pos = VesselPositionSchema(
            mmsi="123456789",
            imo_number="9876543",
            vessel_name="MV Test",
            latitude=51.4775,
            longitude=-0.4614,
            speed_over_ground=12.5,
            course_over_ground=180.0,
            heading=179,
            recorded_at=datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc),
        )
        assert pos.mmsi == "123456789"
        assert pos.vessel_status == "active"

    def test_mmsi_numeric_validation(self) -> None:
        """Test that MMSI must be numeric."""
        with pytest.raises(Exception):
            VesselPositionSchema(
                mmsi="ABCDEFGH1",
                latitude=0.0,
                longitude=0.0,
                recorded_at=datetime.now(tz=timezone.utc),
            )

    def test_optional_fields_nullable(self) -> None:
        """Test that optional fields default to None per Requirement 4.3."""
        pos = VesselPositionSchema(
            mmsi="123456789",
            latitude=0.0,
            longitude=0.0,
            recorded_at=datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc),
        )
        assert pos.imo_number is None
        assert pos.vessel_name is None
        assert pos.speed_over_ground is None
        assert pos.course_over_ground is None
        assert pos.heading is None

    def test_speed_over_ground_out_of_range(self) -> None:
        """Test that speed must be between 0 and 102.2."""
        with pytest.raises(Exception):
            VesselPositionSchema(
                mmsi="123456789",
                latitude=0.0,
                longitude=0.0,
                speed_over_ground=103.0,
                recorded_at=datetime.now(tz=timezone.utc),
            )


class TestEntityMentionSchema:
    """Tests for the EntityMentionSchema."""

    def test_valid_entity_mention(self) -> None:
        """Test creating a valid entity mention."""
        record_id = uuid.uuid4()
        mention = EntityMentionSchema(
            source_record_id=record_id,
            entity_text="Acme Corporation",
            entity_type="Organization",
            confidence=0.92,
            span_start=15,
            span_end=31,
        )
        assert mention.entity_text == "Acme Corporation"
        assert mention.low_confidence is False

    def test_low_confidence_flag(self) -> None:
        """Test that low confidence flag can be set."""
        mention = EntityMentionSchema(
            source_record_id=uuid.uuid4(),
            entity_text="Unknown Corp",
            entity_type="Organization",
            confidence=0.3,
            span_start=0,
            span_end=12,
            low_confidence=True,
        )
        assert mention.low_confidence is True

    def test_invalid_entity_type(self) -> None:
        """Test that invalid entity types are rejected."""
        with pytest.raises(Exception):
            EntityMentionSchema(
                source_record_id=uuid.uuid4(),
                entity_text="Test",
                entity_type="InvalidType",
                confidence=0.8,
                span_start=0,
                span_end=4,
            )

    def test_span_end_before_start_rejected(self) -> None:
        """Test that span_end < span_start is rejected."""
        with pytest.raises(Exception):
            EntityMentionSchema(
                source_record_id=uuid.uuid4(),
                entity_text="Test",
                entity_type="Person",
                confidence=0.8,
                span_start=10,
                span_end=5,
            )

    def test_confidence_range_validation(self) -> None:
        """Test that confidence must be between 0.0 and 1.0."""
        with pytest.raises(Exception):
            EntityMentionSchema(
                source_record_id=uuid.uuid4(),
                entity_text="Test",
                entity_type="Person",
                confidence=1.5,
                span_start=0,
                span_end=4,
            )


class TestCanonicalEntitySchema:
    """Tests for the CanonicalEntitySchema."""

    def test_valid_canonical_entity(self) -> None:
        """Test creating a valid canonical entity."""
        entity = CanonicalEntitySchema(
            entity_type="Person",
            primary_name="John Smith",
            aliases=["J. Smith", "Johnny Smith"],
            attributes={"nationality": "US"},
            source_count=5,
            scoring_status="scored",
        )
        assert entity.primary_name == "John Smith"
        assert len(entity.aliases) == 2

    def test_defaults(self) -> None:
        """Test default values are applied correctly."""
        entity = CanonicalEntitySchema(
            entity_type="Organization",
            primary_name="Test Corp",
        )
        assert entity.aliases == []
        assert entity.attributes == {}
        assert entity.source_count == 1
        assert entity.scoring_status == "pending"

    def test_invalid_scoring_status(self) -> None:
        """Test that invalid scoring status is rejected."""
        with pytest.raises(Exception):
            CanonicalEntitySchema(
                entity_type="Person",
                primary_name="Test",
                scoring_status="invalid_status",
            )


class TestSerializeToJson:
    """Tests for the serialize_to_json function."""

    def test_serializes_to_utf8_bytes(self) -> None:
        """Test that output is UTF-8 encoded bytes."""
        record = NormalizedRecord(
            source_type="news",
            source_identifier="test-feed",
        )
        result = serialize_to_json(record)
        assert isinstance(result, bytes)
        # Should be valid UTF-8
        decoded = result.decode("utf-8")
        assert isinstance(decoded, str)

    def test_serializes_to_valid_json(self) -> None:
        """Test that output is valid JSON."""
        record = NormalizedRecord(
            source_type="news",
            source_identifier="test-feed",
            title="Test Article",
        )
        result = serialize_to_json(record)
        data = json.loads(result)
        assert data["source_type"] == "news"
        assert data["title"] == "Test Article"

    def test_payload_too_large_raises(self) -> None:
        """Test that oversized payloads raise PayloadTooLargeError."""
        # Create a record with body_text that will exceed 5MB when serialized
        large_text = "x" * (MAX_PAYLOAD_SIZE + 1000)
        record = NormalizedRecord(
            source_type="news",
            source_identifier="test",
            body_text=large_text,
        )
        with pytest.raises(PayloadTooLargeError) as exc_info:
            serialize_to_json(record)
        assert exc_info.value.actual_size > MAX_PAYLOAD_SIZE


class TestValidatePayloadSize:
    """Tests for the validate_payload_size function."""

    def test_small_payload_valid(self) -> None:
        """Test that small payloads return True."""
        data = b'{"key": "value"}'
        assert validate_payload_size(data) is True

    def test_exact_limit_valid(self) -> None:
        """Test that payload at exactly 5MB is valid."""
        data = b"x" * MAX_PAYLOAD_SIZE
        assert validate_payload_size(data) is True

    def test_over_limit_invalid(self) -> None:
        """Test that payload over 5MB returns False."""
        data = b"x" * (MAX_PAYLOAD_SIZE + 1)
        assert validate_payload_size(data) is False


class TestVerifyRoundTrip:
    """Tests for the verify_round_trip function."""

    def test_normalized_record_round_trip(self) -> None:
        """Test round-trip fidelity for NormalizedRecord."""
        record = NormalizedRecord(
            source_type="news",
            source_identifier="https://feeds.example.com/rss",
            title="Test Article",
            body_text="Article body content",
            source_reliability=4,
            processing_status="completed",
        )
        assert verify_round_trip(record) is True

    def test_flight_position_round_trip(self) -> None:
        """Test round-trip fidelity for FlightPositionSchema."""
        pos = FlightPositionSchema(
            callsign="BAW123",
            icao24="a1b2c3",
            latitude=51.4775,
            longitude=-0.4614,
            altitude_feet=35000,
            heading=270.5,
            velocity_knots=450.0,
            recorded_at=datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc),
        )
        assert verify_round_trip(pos) is True

    def test_vessel_position_round_trip(self) -> None:
        """Test round-trip fidelity for VesselPositionSchema."""
        pos = VesselPositionSchema(
            mmsi="123456789",
            imo_number="9876543",
            vessel_name="MV Test",
            latitude=51.4775,
            longitude=-0.4614,
            speed_over_ground=12.5,
            course_over_ground=180.0,
            heading=179,
            recorded_at=datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc),
        )
        assert verify_round_trip(pos) is True

    def test_entity_mention_round_trip(self) -> None:
        """Test round-trip fidelity for EntityMentionSchema."""
        mention = EntityMentionSchema(
            source_record_id=uuid.UUID("550e8400-e29b-41d4-a716-446655440000"),
            entity_text="Acme Corporation",
            entity_type="Organization",
            confidence=0.92,
            span_start=15,
            span_end=31,
            low_confidence=False,
        )
        assert verify_round_trip(mention) is True

    def test_canonical_entity_round_trip(self) -> None:
        """Test round-trip fidelity for CanonicalEntitySchema."""
        entity = CanonicalEntitySchema(
            entity_type="Person",
            primary_name="John Smith",
            aliases=["J. Smith", "Johnny Smith"],
            attributes={"nationality": "US", "age": 45},
            source_count=5,
            scoring_status="scored",
        )
        assert verify_round_trip(entity) is True

    def test_round_trip_with_none_fields(self) -> None:
        """Test round-trip with optional fields set to None."""
        record = NormalizedRecord(
            source_type="maritime",
            source_identifier="ais-feed-01",
        )
        assert verify_round_trip(record) is True

    def test_round_trip_preserves_uuid(self) -> None:
        """Test that UUIDs are preserved through round-trip."""
        record_id = uuid.UUID("12345678-1234-5678-1234-567812345678")
        record = NormalizedRecord(
            record_id=record_id,
            source_type="flight",
            source_identifier="adsb-01",
        )
        json_bytes = serialize_to_json(record)
        parsed = json.loads(json_bytes)
        assert parsed["record_id"] == str(record_id)
        reparsed = NormalizedRecord.model_validate(parsed)
        assert reparsed.record_id == record_id
