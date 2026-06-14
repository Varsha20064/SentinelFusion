"""Unit tests for the flight tracking collector.

Tests FlightTracker initialization, validation, position validation,
collect workflow, and store workflow.
"""

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.ingestion.flight_tracker import (
    FlightTracker,
    validate_bounding_box,
    validate_icao24,
    validate_position,
)

# --- Test validate_icao24 ---


class TestValidateIcao24:
    """Tests for ICAO24 identifier validation."""

    def test_valid_lowercase(self):
        assert validate_icao24("a1b2c3") is True

    def test_valid_uppercase(self):
        assert validate_icao24("A1B2C3") is True

    def test_valid_mixed_case(self):
        assert validate_icao24("aB3DeF") is True

    def test_valid_all_digits(self):
        assert validate_icao24("123456") is True

    def test_invalid_too_short(self):
        assert validate_icao24("a1b2c") is False

    def test_invalid_too_long(self):
        assert validate_icao24("a1b2c3d") is False

    def test_invalid_non_hex(self):
        assert validate_icao24("a1b2g3") is False

    def test_invalid_empty(self):
        assert validate_icao24("") is False

    def test_invalid_special_chars(self):
        assert validate_icao24("a1b-c3") is False


# --- Test validate_bounding_box ---


class TestValidateBoundingBox:
    """Tests for bounding box validation."""

    def test_valid_bbox(self):
        bbox = {"min_lat": 40.0, "max_lat": 50.0, "min_lon": -5.0, "max_lon": 5.0}
        assert validate_bounding_box(bbox) is True

    def test_valid_bbox_at_limits(self):
        bbox = {"min_lat": -90.0, "max_lat": 90.0, "min_lon": -180.0, "max_lon": 180.0}
        assert validate_bounding_box(bbox) is True

    def test_missing_key(self):
        bbox = {"min_lat": 40.0, "max_lat": 50.0, "min_lon": -5.0}
        assert validate_bounding_box(bbox) is False

    def test_lat_out_of_range(self):
        bbox = {"min_lat": -91.0, "max_lat": 50.0, "min_lon": -5.0, "max_lon": 5.0}
        assert validate_bounding_box(bbox) is False

    def test_lon_out_of_range(self):
        bbox = {"min_lat": 40.0, "max_lat": 50.0, "min_lon": -181.0, "max_lon": 5.0}
        assert validate_bounding_box(bbox) is False

    def test_min_greater_than_max_lat(self):
        bbox = {"min_lat": 50.0, "max_lat": 40.0, "min_lon": -5.0, "max_lon": 5.0}
        assert validate_bounding_box(bbox) is False

    def test_min_greater_than_max_lon(self):
        bbox = {"min_lat": 40.0, "max_lat": 50.0, "min_lon": 10.0, "max_lon": 5.0}
        assert validate_bounding_box(bbox) is False

    def test_non_numeric_values(self):
        bbox = {"min_lat": "abc", "max_lat": 50.0, "min_lon": -5.0, "max_lon": 5.0}
        assert validate_bounding_box(bbox) is False

    def test_equal_min_max(self):
        bbox = {"min_lat": 50.0, "max_lat": 50.0, "min_lon": 5.0, "max_lon": 5.0}
        assert validate_bounding_box(bbox) is True


# --- Test validate_position ---


class TestValidatePosition:
    """Tests for position data validation."""

    def test_valid_full_position(self):
        position = {
            "icao24": "a1b2c3",
            "latitude": 51.4775,
            "longitude": -0.4614,
            "altitude_feet": 35000,
            "heading": 270.5,
            "velocity_knots": 450.0,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is True
        assert reason is None

    def test_valid_minimal_position(self):
        """Position with only required fields (icao24, lat, lon)."""
        position = {
            "icao24": "a1b2c3",
            "latitude": 0.0,
            "longitude": 0.0,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is True
        assert reason is None

    def test_invalid_icao24_missing(self):
        position = {"latitude": 51.0, "longitude": -0.5}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "icao24" in reason.lower()

    def test_invalid_icao24_format(self):
        position = {"icao24": "zzzzzz", "latitude": 51.0, "longitude": -0.5}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "icao24" in reason.lower()

    def test_invalid_latitude_too_high(self):
        position = {"icao24": "a1b2c3", "latitude": 91.0, "longitude": 0.0}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "latitude" in reason.lower()

    def test_invalid_latitude_too_low(self):
        position = {"icao24": "a1b2c3", "latitude": -91.0, "longitude": 0.0}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "latitude" in reason.lower()

    def test_invalid_longitude_too_high(self):
        position = {"icao24": "a1b2c3", "latitude": 0.0, "longitude": 181.0}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "longitude" in reason.lower()

    def test_invalid_longitude_too_low(self):
        position = {"icao24": "a1b2c3", "latitude": 0.0, "longitude": -181.0}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "longitude" in reason.lower()

    def test_invalid_altitude_too_high(self):
        position = {
            "icao24": "a1b2c3",
            "latitude": 51.0,
            "longitude": -0.5,
            "altitude_feet": 60001,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "altitude" in reason.lower()

    def test_invalid_altitude_negative(self):
        position = {
            "icao24": "a1b2c3",
            "latitude": 51.0,
            "longitude": -0.5,
            "altitude_feet": -1,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "altitude" in reason.lower()

    def test_invalid_heading_too_high(self):
        position = {
            "icao24": "a1b2c3",
            "latitude": 51.0,
            "longitude": -0.5,
            "heading": 361.0,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "heading" in reason.lower()

    def test_invalid_heading_negative(self):
        position = {
            "icao24": "a1b2c3",
            "latitude": 51.0,
            "longitude": -0.5,
            "heading": -1.0,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "heading" in reason.lower()

    def test_invalid_velocity_too_high(self):
        position = {
            "icao24": "a1b2c3",
            "latitude": 51.0,
            "longitude": -0.5,
            "velocity_knots": 2001.0,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "velocity" in reason.lower()

    def test_invalid_velocity_negative(self):
        position = {
            "icao24": "a1b2c3",
            "latitude": 51.0,
            "longitude": -0.5,
            "velocity_knots": -1.0,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "velocity" in reason.lower()

    def test_boundary_values_valid(self):
        """Test all boundary values are accepted."""
        position = {
            "icao24": "a1b2c3",
            "latitude": -90.0,
            "longitude": -180.0,
            "altitude_feet": 0,
            "heading": 0.0,
            "velocity_knots": 0.0,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is True

        position2 = {
            "icao24": "a1b2c3",
            "latitude": 90.0,
            "longitude": 180.0,
            "altitude_feet": 60000,
            "heading": 360.0,
            "velocity_knots": 2000.0,
        }
        is_valid, reason = validate_position(position2)
        assert is_valid is True

    def test_missing_latitude(self):
        position = {"icao24": "a1b2c3", "longitude": 0.0}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "latitude" in reason.lower()

    def test_missing_longitude(self):
        position = {"icao24": "a1b2c3", "latitude": 0.0}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "longitude" in reason.lower()


# --- Test FlightTracker initialization ---


class TestFlightTrackerInit:
    """Tests for FlightTracker __init__ validation."""

    def test_valid_defaults(self):
        tracker = FlightTracker(
            aircraft_ids=["a1b2c3"],
            bounding_boxes=[],
        )
        assert tracker.aircraft_ids == ["a1b2c3"]
        assert tracker.bounding_boxes == []
        assert tracker.poll_interval_seconds == 30

    def test_valid_custom_params(self):
        tracker = FlightTracker(
            aircraft_ids=["a1b2c3", "d4e5f6"],
            bounding_boxes=[
                {"min_lat": 40.0, "max_lat": 50.0, "min_lon": -5.0, "max_lon": 5.0}
            ],
            poll_interval_seconds=15,
        )
        assert len(tracker.aircraft_ids) == 2
        assert len(tracker.bounding_boxes) == 1
        assert tracker.poll_interval_seconds == 15

    def test_aircraft_ids_normalized_to_lowercase(self):
        tracker = FlightTracker(
            aircraft_ids=["A1B2C3", "D4E5F6"],
            bounding_boxes=[],
        )
        assert tracker.aircraft_ids == ["a1b2c3", "d4e5f6"]

    def test_too_many_aircraft_ids(self):
        ids = [f"{i:06x}" for i in range(501)]
        with pytest.raises(ValueError, match="Maximum 500"):
            FlightTracker(aircraft_ids=ids, bounding_boxes=[])

    def test_max_aircraft_ids_allowed(self):
        ids = [f"{i:06x}" for i in range(500)]
        tracker = FlightTracker(aircraft_ids=ids, bounding_boxes=[])
        assert len(tracker.aircraft_ids) == 500

    def test_too_many_bounding_boxes(self):
        boxes = [
            {"min_lat": 0.0, "max_lat": 1.0, "min_lon": 0.0, "max_lon": 1.0}
            for _ in range(21)
        ]
        with pytest.raises(ValueError, match="Maximum 20"):
            FlightTracker(aircraft_ids=[], bounding_boxes=boxes)

    def test_max_bounding_boxes_allowed(self):
        boxes = [
            {"min_lat": 0.0, "max_lat": 1.0, "min_lon": 0.0, "max_lon": 1.0}
            for _ in range(20)
        ]
        tracker = FlightTracker(aircraft_ids=[], bounding_boxes=boxes)
        assert len(tracker.bounding_boxes) == 20

    def test_invalid_aircraft_id(self):
        with pytest.raises(ValueError, match="Invalid ICAO24"):
            FlightTracker(aircraft_ids=["zzzzzz"], bounding_boxes=[])

    def test_invalid_bounding_box(self):
        with pytest.raises(ValueError, match="Invalid bounding box"):
            FlightTracker(
                aircraft_ids=[],
                bounding_boxes=[{"min_lat": 40.0}],  # Missing keys
            )

    def test_poll_interval_too_high(self):
        with pytest.raises(ValueError, match="poll_interval_seconds must be <= 30"):
            FlightTracker(
                aircraft_ids=["a1b2c3"],
                bounding_boxes=[],
                poll_interval_seconds=31,
            )

    def test_poll_interval_too_low(self):
        with pytest.raises(ValueError, match="poll_interval_seconds must be >= 1"):
            FlightTracker(
                aircraft_ids=["a1b2c3"],
                bounding_boxes=[],
                poll_interval_seconds=0,
            )

    def test_poll_interval_non_integer(self):
        with pytest.raises(ValueError, match="poll_interval_seconds must be an integer"):
            FlightTracker(
                aircraft_ids=["a1b2c3"],
                bounding_boxes=[],
                poll_interval_seconds=15.5,  # type: ignore
            )

    def test_empty_aircraft_ids_and_boxes(self):
        """Empty lists are valid (no tracking configured)."""
        tracker = FlightTracker(aircraft_ids=[], bounding_boxes=[])
        assert tracker.aircraft_ids == []
        assert tracker.bounding_boxes == []


# --- Test FlightTracker.collect ---


class TestFlightTrackerCollect:
    """Tests for the collect method."""

    @pytest.mark.asyncio
    async def test_collect_valid_positions(self):
        tracker = FlightTracker(
            aircraft_ids=["a1b2c3"],
            bounding_boxes=[],
        )

        mock_positions = [
            {
                "icao24": "a1b2c3",
                "callsign": "BAW123",
                "latitude": 51.4775,
                "longitude": -0.4614,
                "altitude_feet": 35000,
                "heading": 270.5,
                "velocity_knots": 450.0,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
            {
                "icao24": "d4e5f6",
                "callsign": "AFR456",
                "latitude": 48.8566,
                "longitude": 2.3522,
                "altitude_feet": 28000,
                "heading": 180.0,
                "velocity_knots": 380.0,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
        ]

        tracker.fetch_positions = AsyncMock(return_value=mock_positions)
        positions = await tracker.collect()

        assert len(positions) == 2
        assert positions[0]["icao24"] == "a1b2c3"
        assert positions[1]["icao24"] == "d4e5f6"

    @pytest.mark.asyncio
    async def test_collect_filters_invalid_positions(self):
        tracker = FlightTracker(
            aircraft_ids=["a1b2c3"],
            bounding_boxes=[],
        )

        mock_positions = [
            {
                "icao24": "a1b2c3",
                "latitude": 51.4775,
                "longitude": -0.4614,
                "altitude_feet": 35000,
                "heading": 270.5,
                "velocity_knots": 450.0,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
            {
                "icao24": "a1b2c3",
                "latitude": 91.0,  # Invalid latitude
                "longitude": -0.4614,
                "altitude_feet": 35000,
                "heading": 270.5,
                "velocity_knots": 450.0,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
            {
                "icao24": "zzzzzz",  # Invalid icao24
                "latitude": 51.0,
                "longitude": -0.5,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
        ]

        tracker.fetch_positions = AsyncMock(return_value=mock_positions)
        positions = await tracker.collect()

        # Only the first position should pass validation
        assert len(positions) == 1
        assert positions[0]["icao24"] == "a1b2c3"
        assert positions[0]["latitude"] == 51.4775

    @pytest.mark.asyncio
    async def test_collect_empty_response(self):
        tracker = FlightTracker(
            aircraft_ids=["a1b2c3"],
            bounding_boxes=[],
        )
        tracker.fetch_positions = AsyncMock(return_value=[])
        positions = await tracker.collect()
        assert positions == []

    @pytest.mark.asyncio
    async def test_collect_all_invalid(self):
        tracker = FlightTracker(
            aircraft_ids=["a1b2c3"],
            bounding_boxes=[],
        )

        mock_positions = [
            {"icao24": "a1b2c3", "latitude": 100.0, "longitude": 0.0},
            {"icao24": "a1b2c3", "latitude": 0.0, "longitude": 200.0},
        ]

        tracker.fetch_positions = AsyncMock(return_value=mock_positions)
        positions = await tracker.collect()
        assert positions == []


# --- Test FlightTracker.store ---


class TestFlightTrackerStore:
    """Tests for the store method."""

    @pytest.mark.asyncio
    async def test_store_returns_position_ids(self):
        tracker = FlightTracker(
            aircraft_ids=["a1b2c3"],
            bounding_boxes=[],
        )

        positions = [
            {
                "icao24": "a1b2c3",
                "callsign": "BAW123",
                "latitude": 51.4775,
                "longitude": -0.4614,
                "altitude_feet": 35000,
                "heading": 270.5,
                "velocity_knots": 450.0,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
        ]

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        stored_ids = await tracker.store(positions, mock_db)

        assert len(stored_ids) == 1
        # Verify returned IDs are valid UUIDs
        for sid in stored_ids:
            uuid.UUID(sid)
        # Verify db.add was called (batch record + position)
        assert mock_db.add.call_count == 2

    @pytest.mark.asyncio
    async def test_store_empty_list(self):
        tracker = FlightTracker(
            aircraft_ids=["a1b2c3"],
            bounding_boxes=[],
        )
        mock_db = AsyncMock()
        stored_ids = await tracker.store([], mock_db)
        assert stored_ids == []

    @pytest.mark.asyncio
    async def test_store_multiple_positions(self):
        tracker = FlightTracker(
            aircraft_ids=["a1b2c3", "d4e5f6"],
            bounding_boxes=[],
        )

        positions = [
            {
                "icao24": "a1b2c3",
                "latitude": 51.4775,
                "longitude": -0.4614,
                "altitude_feet": 35000,
                "heading": 270.5,
                "velocity_knots": 450.0,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
            {
                "icao24": "d4e5f6",
                "latitude": 48.8566,
                "longitude": 2.3522,
                "altitude_feet": 28000,
                "heading": 180.0,
                "velocity_knots": 380.0,
                "recorded_at": "2024-01-15T10:30:05+00:00",
            },
        ]

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        stored_ids = await tracker.store(positions, mock_db)

        assert len(stored_ids) == 2
        # 1 batch record + 2 positions = 3 add calls
        assert mock_db.add.call_count == 3

    @pytest.mark.asyncio
    async def test_store_handles_datetime_object(self):
        """Test store handles datetime objects in recorded_at."""
        tracker = FlightTracker(
            aircraft_ids=["a1b2c3"],
            bounding_boxes=[],
        )

        positions = [
            {
                "icao24": "a1b2c3",
                "latitude": 51.0,
                "longitude": -0.5,
                "recorded_at": datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
            },
        ]

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        stored_ids = await tracker.store(positions, mock_db)
        assert len(stored_ids) == 1

    @pytest.mark.asyncio
    async def test_store_handles_optional_fields_none(self):
        """Test store handles positions with None optional fields."""
        tracker = FlightTracker(
            aircraft_ids=["a1b2c3"],
            bounding_boxes=[],
        )

        positions = [
            {
                "icao24": "a1b2c3",
                "latitude": 51.0,
                "longitude": -0.5,
                "altitude_feet": None,
                "heading": None,
                "velocity_knots": None,
                "callsign": None,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
        ]

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        stored_ids = await tracker.store(positions, mock_db)
        assert len(stored_ids) == 1
