"""Unit tests for the maritime tracking collector.

Tests MaritimeTracker initialization, MMSI validation, position validation,
collect workflow, and store workflow.
"""

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.ingestion.maritime_tracker import (
    MaritimeTracker,
    validate_bounding_box,
    validate_mmsi,
    validate_position,
)

# --- Test validate_mmsi ---


class TestValidateMmsi:
    """Tests for MMSI number validation."""

    def test_valid_9_digits(self):
        assert validate_mmsi("123456789") is True

    def test_valid_1_digit(self):
        assert validate_mmsi("1") is True

    def test_valid_5_digits(self):
        assert validate_mmsi("12345") is True

    def test_invalid_empty(self):
        assert validate_mmsi("") is False

    def test_invalid_non_numeric(self):
        assert validate_mmsi("12345678a") is False

    def test_invalid_too_long(self):
        assert validate_mmsi("1234567890") is False

    def test_invalid_special_chars(self):
        assert validate_mmsi("123-456") is False

    def test_invalid_spaces(self):
        assert validate_mmsi("123 456") is False

    def test_invalid_non_string(self):
        assert validate_mmsi(123456789) is False  # type: ignore

    def test_valid_leading_zeros(self):
        assert validate_mmsi("001234567") is True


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
    """Tests for vessel position data validation."""

    def test_valid_full_position(self):
        position = {
            "mmsi": "123456789",
            "imo_number": "9876543",
            "vessel_name": "MV Test Vessel",
            "latitude": 51.4775,
            "longitude": -0.4614,
            "speed_over_ground": 12.5,
            "course_over_ground": 180.0,
            "heading": 179,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is True
        assert reason is None

    def test_valid_minimal_position(self):
        """Position with only required fields (mmsi, lat, lon)."""
        position = {
            "mmsi": "123456789",
            "latitude": 0.0,
            "longitude": 0.0,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is True
        assert reason is None

    def test_valid_missing_optional_fields(self):
        """Missing optional fields should not cause rejection (Requirement 4.3)."""
        position = {
            "mmsi": "123456789",
            "latitude": 51.4775,
            "longitude": -0.4614,
            # imo_number, vessel_name, speed, course, heading all missing
        }
        is_valid, reason = validate_position(position)
        assert is_valid is True
        assert reason is None

    def test_valid_optional_fields_none(self):
        """None optional fields should not cause rejection."""
        position = {
            "mmsi": "123456789",
            "latitude": 51.4775,
            "longitude": -0.4614,
            "imo_number": None,
            "vessel_name": None,
            "speed_over_ground": None,
            "course_over_ground": None,
            "heading": None,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is True
        assert reason is None

    def test_invalid_mmsi_missing(self):
        position = {"latitude": 51.0, "longitude": -0.5}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "mmsi" in reason.lower()

    def test_invalid_mmsi_non_numeric(self):
        position = {"mmsi": "12345678a", "latitude": 51.0, "longitude": -0.5}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "mmsi" in reason.lower()

    def test_invalid_mmsi_too_long(self):
        position = {"mmsi": "1234567890", "latitude": 51.0, "longitude": -0.5}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "mmsi" in reason.lower()

    def test_invalid_latitude_too_high(self):
        position = {"mmsi": "123456789", "latitude": 91.0, "longitude": 0.0}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "latitude" in reason.lower()

    def test_invalid_latitude_too_low(self):
        position = {"mmsi": "123456789", "latitude": -91.0, "longitude": 0.0}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "latitude" in reason.lower()

    def test_invalid_longitude_too_high(self):
        position = {"mmsi": "123456789", "latitude": 0.0, "longitude": 181.0}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "longitude" in reason.lower()

    def test_invalid_longitude_too_low(self):
        position = {"mmsi": "123456789", "latitude": 0.0, "longitude": -181.0}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "longitude" in reason.lower()

    def test_invalid_speed_too_high(self):
        position = {
            "mmsi": "123456789",
            "latitude": 51.0,
            "longitude": -0.5,
            "speed_over_ground": 102.3,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "speed" in reason.lower()

    def test_invalid_speed_negative(self):
        position = {
            "mmsi": "123456789",
            "latitude": 51.0,
            "longitude": -0.5,
            "speed_over_ground": -0.1,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "speed" in reason.lower()

    def test_invalid_course_too_high(self):
        position = {
            "mmsi": "123456789",
            "latitude": 51.0,
            "longitude": -0.5,
            "course_over_ground": 360.0,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "course" in reason.lower()

    def test_invalid_course_negative(self):
        position = {
            "mmsi": "123456789",
            "latitude": 51.0,
            "longitude": -0.5,
            "course_over_ground": -0.1,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "course" in reason.lower()

    def test_invalid_heading_too_high(self):
        position = {
            "mmsi": "123456789",
            "latitude": 51.0,
            "longitude": -0.5,
            "heading": 360,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "heading" in reason.lower()

    def test_invalid_heading_negative(self):
        position = {
            "mmsi": "123456789",
            "latitude": 51.0,
            "longitude": -0.5,
            "heading": -1,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "heading" in reason.lower()

    def test_boundary_values_valid(self):
        """Test all boundary values are accepted."""
        position = {
            "mmsi": "123456789",
            "latitude": -90.0,
            "longitude": -180.0,
            "speed_over_ground": 0.0,
            "course_over_ground": 0.0,
            "heading": 0,
        }
        is_valid, reason = validate_position(position)
        assert is_valid is True

        position2 = {
            "mmsi": "123456789",
            "latitude": 90.0,
            "longitude": 180.0,
            "speed_over_ground": 102.2,
            "course_over_ground": 359.9,
            "heading": 359,
        }
        is_valid, reason = validate_position(position2)
        assert is_valid is True

    def test_missing_latitude(self):
        position = {"mmsi": "123456789", "longitude": 0.0}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "latitude" in reason.lower()

    def test_missing_longitude(self):
        position = {"mmsi": "123456789", "latitude": 0.0}
        is_valid, reason = validate_position(position)
        assert is_valid is False
        assert "longitude" in reason.lower()


# --- Test MaritimeTracker initialization ---


class TestMaritimeTrackerInit:
    """Tests for MaritimeTracker __init__ validation."""

    def test_valid_defaults(self):
        tracker = MaritimeTracker(
            vessel_mmsis=["123456789"],
            bounding_boxes=[],
        )
        assert tracker.vessel_mmsis == ["123456789"]
        assert tracker.bounding_boxes == []
        assert tracker.poll_interval_seconds == 60

    def test_valid_custom_params(self):
        tracker = MaritimeTracker(
            vessel_mmsis=["123456789", "987654321"],
            bounding_boxes=[
                {"min_lat": 40.0, "max_lat": 50.0, "min_lon": -5.0, "max_lon": 5.0}
            ],
            poll_interval_seconds=30,
        )
        assert len(tracker.vessel_mmsis) == 2
        assert len(tracker.bounding_boxes) == 1
        assert tracker.poll_interval_seconds == 30

    def test_too_many_mmsis(self):
        mmsis = [str(i).zfill(9) for i in range(10001)]
        with pytest.raises(ValueError, match="Maximum 10000"):
            MaritimeTracker(vessel_mmsis=mmsis, bounding_boxes=[])

    def test_max_mmsis_allowed(self):
        mmsis = [str(i).zfill(9) for i in range(10000)]
        tracker = MaritimeTracker(vessel_mmsis=mmsis, bounding_boxes=[])
        assert len(tracker.vessel_mmsis) == 10000

    def test_too_many_bounding_boxes(self):
        boxes = [
            {"min_lat": 0.0, "max_lat": 1.0, "min_lon": 0.0, "max_lon": 1.0}
            for _ in range(101)
        ]
        with pytest.raises(ValueError, match="Maximum 100"):
            MaritimeTracker(vessel_mmsis=[], bounding_boxes=boxes)

    def test_max_bounding_boxes_allowed(self):
        boxes = [
            {"min_lat": 0.0, "max_lat": 1.0, "min_lon": 0.0, "max_lon": 1.0}
            for _ in range(100)
        ]
        tracker = MaritimeTracker(vessel_mmsis=[], bounding_boxes=boxes)
        assert len(tracker.bounding_boxes) == 100

    def test_invalid_mmsi_number(self):
        with pytest.raises(ValueError, match="Invalid MMSI"):
            MaritimeTracker(vessel_mmsis=["12345678a"], bounding_boxes=[])

    def test_invalid_mmsi_too_long(self):
        with pytest.raises(ValueError, match="Invalid MMSI"):
            MaritimeTracker(vessel_mmsis=["1234567890"], bounding_boxes=[])

    def test_invalid_bounding_box(self):
        with pytest.raises(ValueError, match="Invalid bounding box"):
            MaritimeTracker(
                vessel_mmsis=[],
                bounding_boxes=[{"min_lat": 40.0}],  # Missing keys
            )

    def test_poll_interval_too_high(self):
        with pytest.raises(ValueError, match="poll_interval_seconds must be <= 60"):
            MaritimeTracker(
                vessel_mmsis=["123456789"],
                bounding_boxes=[],
                poll_interval_seconds=61,
            )

    def test_poll_interval_too_low(self):
        with pytest.raises(ValueError, match="poll_interval_seconds must be >= 1"):
            MaritimeTracker(
                vessel_mmsis=["123456789"],
                bounding_boxes=[],
                poll_interval_seconds=0,
            )

    def test_poll_interval_non_integer(self):
        with pytest.raises(ValueError, match="poll_interval_seconds must be an integer"):
            MaritimeTracker(
                vessel_mmsis=["123456789"],
                bounding_boxes=[],
                poll_interval_seconds=30.5,  # type: ignore
            )

    def test_empty_mmsis_and_boxes(self):
        """Empty lists are valid (no tracking configured)."""
        tracker = MaritimeTracker(vessel_mmsis=[], bounding_boxes=[])
        assert tracker.vessel_mmsis == []
        assert tracker.bounding_boxes == []


# --- Test MaritimeTracker.collect ---


class TestMaritimeTrackerCollect:
    """Tests for the collect method."""

    @pytest.mark.asyncio
    async def test_collect_valid_positions(self):
        tracker = MaritimeTracker(
            vessel_mmsis=["123456789"],
            bounding_boxes=[],
        )

        mock_positions = [
            {
                "mmsi": "123456789",
                "imo_number": "9876543",
                "vessel_name": "MV Test",
                "latitude": 51.4775,
                "longitude": -0.4614,
                "speed_over_ground": 12.5,
                "course_over_ground": 180.0,
                "heading": 179,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
            {
                "mmsi": "987654321",
                "imo_number": "1234567",
                "vessel_name": "SS Pacific",
                "latitude": 48.8566,
                "longitude": 2.3522,
                "speed_over_ground": 8.3,
                "course_over_ground": 90.0,
                "heading": 88,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
        ]

        tracker.fetch_positions = AsyncMock(return_value=mock_positions)
        positions = await tracker.collect()

        assert len(positions) == 2
        assert positions[0]["mmsi"] == "123456789"
        assert positions[1]["mmsi"] == "987654321"

    @pytest.mark.asyncio
    async def test_collect_filters_invalid_positions(self):
        tracker = MaritimeTracker(
            vessel_mmsis=["123456789"],
            bounding_boxes=[],
        )

        mock_positions = [
            {
                "mmsi": "123456789",
                "latitude": 51.4775,
                "longitude": -0.4614,
                "speed_over_ground": 12.5,
                "course_over_ground": 180.0,
                "heading": 179,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
            {
                "mmsi": "123456789",
                "latitude": 91.0,  # Invalid latitude
                "longitude": -0.4614,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
            {
                "mmsi": "12345678a",  # Invalid MMSI
                "latitude": 51.0,
                "longitude": -0.5,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
        ]

        tracker.fetch_positions = AsyncMock(return_value=mock_positions)
        positions = await tracker.collect()

        # Only the first position should pass validation
        assert len(positions) == 1
        assert positions[0]["mmsi"] == "123456789"
        assert positions[0]["latitude"] == 51.4775

    @pytest.mark.asyncio
    async def test_collect_empty_response(self):
        tracker = MaritimeTracker(
            vessel_mmsis=["123456789"],
            bounding_boxes=[],
        )
        tracker.fetch_positions = AsyncMock(return_value=[])
        positions = await tracker.collect()
        assert positions == []

    @pytest.mark.asyncio
    async def test_collect_all_invalid(self):
        tracker = MaritimeTracker(
            vessel_mmsis=["123456789"],
            bounding_boxes=[],
        )

        mock_positions = [
            {"mmsi": "123456789", "latitude": 100.0, "longitude": 0.0},
            {"mmsi": "123456789", "latitude": 0.0, "longitude": 200.0},
        ]

        tracker.fetch_positions = AsyncMock(return_value=mock_positions)
        positions = await tracker.collect()
        assert positions == []

    @pytest.mark.asyncio
    async def test_collect_preserves_null_optional_fields(self):
        """Requirement 4.3: missing optional fields stored as null."""
        tracker = MaritimeTracker(
            vessel_mmsis=["123456789"],
            bounding_boxes=[],
        )

        mock_positions = [
            {
                "mmsi": "123456789",
                "latitude": 51.0,
                "longitude": -0.5,
                "imo_number": None,
                "vessel_name": None,
                "speed_over_ground": None,
                "course_over_ground": None,
                "heading": None,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
        ]

        tracker.fetch_positions = AsyncMock(return_value=mock_positions)
        positions = await tracker.collect()

        assert len(positions) == 1
        assert positions[0]["imo_number"] is None
        assert positions[0]["vessel_name"] is None
        assert positions[0]["speed_over_ground"] is None
        assert positions[0]["course_over_ground"] is None
        assert positions[0]["heading"] is None


# --- Test MaritimeTracker.store ---


class TestMaritimeTrackerStore:
    """Tests for the store method."""

    @pytest.mark.asyncio
    async def test_store_returns_position_ids(self):
        tracker = MaritimeTracker(
            vessel_mmsis=["123456789"],
            bounding_boxes=[],
        )

        positions = [
            {
                "mmsi": "123456789",
                "imo_number": "9876543",
                "vessel_name": "MV Test",
                "latitude": 51.4775,
                "longitude": -0.4614,
                "speed_over_ground": 12.5,
                "course_over_ground": 180.0,
                "heading": 179,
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
        tracker = MaritimeTracker(
            vessel_mmsis=["123456789"],
            bounding_boxes=[],
        )
        mock_db = AsyncMock()
        stored_ids = await tracker.store([], mock_db)
        assert stored_ids == []

    @pytest.mark.asyncio
    async def test_store_multiple_positions(self):
        tracker = MaritimeTracker(
            vessel_mmsis=["123456789", "987654321"],
            bounding_boxes=[],
        )

        positions = [
            {
                "mmsi": "123456789",
                "latitude": 51.4775,
                "longitude": -0.4614,
                "speed_over_ground": 12.5,
                "course_over_ground": 180.0,
                "heading": 179,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
            {
                "mmsi": "987654321",
                "latitude": 48.8566,
                "longitude": 2.3522,
                "speed_over_ground": 8.3,
                "course_over_ground": 90.0,
                "heading": 88,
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
        tracker = MaritimeTracker(
            vessel_mmsis=["123456789"],
            bounding_boxes=[],
        )

        positions = [
            {
                "mmsi": "123456789",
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
        """Test store handles positions with None optional fields (Req 4.3)."""
        tracker = MaritimeTracker(
            vessel_mmsis=["123456789"],
            bounding_boxes=[],
        )

        positions = [
            {
                "mmsi": "123456789",
                "latitude": 51.0,
                "longitude": -0.5,
                "imo_number": None,
                "vessel_name": None,
                "speed_over_ground": None,
                "course_over_ground": None,
                "heading": None,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
        ]

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        stored_ids = await tracker.store(positions, mock_db)
        assert len(stored_ids) == 1

    @pytest.mark.asyncio
    async def test_store_sets_vessel_status_active(self):
        """Test that store sets vessel_status='active' by default."""
        tracker = MaritimeTracker(
            vessel_mmsis=["123456789"],
            bounding_boxes=[],
        )

        positions = [
            {
                "mmsi": "123456789",
                "latitude": 51.0,
                "longitude": -0.5,
                "recorded_at": "2024-01-15T10:30:00+00:00",
            },
        ]

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        await tracker.store(positions, mock_db)

        # Check the VesselPosition object that was added
        # The second add call should be the VesselPosition
        vessel_pos = mock_db.add.call_args_list[1][0][0]
        assert vessel_pos.vessel_status == "active"
