"""Unit tests for the maritime event detection module.

Tests detect_vessel_boundary_crossings, detect_vessel_signal_loss,
classify_dark_vessel, compute_vessel_voyage, and determine_vessel_status.

Requirements traced: 4.4, 4.5, 4.6, 4.7
"""

import importlib.util
import os
from datetime import datetime, timedelta, timezone

import pytest

try:
    from app.services.ingestion.maritime_event_detector import (
        DEFAULT_DARK_VESSEL_THRESHOLD_HOURS,
        DEFAULT_SIGNAL_LOSS_THRESHOLD_MINUTES,
        MIN_DURATION_MINUTES_FOR_VOYAGE,
        MIN_POSITIONS_FOR_VOYAGE,
        STATUS_ACTIVE,
        STATUS_DARK_VESSEL,
        STATUS_SIGNAL_LOST,
        classify_dark_vessel,
        compute_vessel_voyage,
        detect_vessel_boundary_crossings,
        detect_vessel_signal_loss,
        determine_vessel_status,
        haversine_distance_nm,
    )
except ImportError:
    # Fallback: direct file import when project dependencies aren't installed
    _MODULE_PATH = os.path.join(
        os.path.dirname(__file__),
        "..",
        "services",
        "ingestion",
        "maritime_event_detector.py",
    )
    _spec = importlib.util.spec_from_file_location(
        "app.services.ingestion.maritime_event_detector", _MODULE_PATH
    )
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)

    DEFAULT_DARK_VESSEL_THRESHOLD_HOURS = _module.DEFAULT_DARK_VESSEL_THRESHOLD_HOURS
    DEFAULT_SIGNAL_LOSS_THRESHOLD_MINUTES = _module.DEFAULT_SIGNAL_LOSS_THRESHOLD_MINUTES
    MIN_DURATION_MINUTES_FOR_VOYAGE = _module.MIN_DURATION_MINUTES_FOR_VOYAGE
    MIN_POSITIONS_FOR_VOYAGE = _module.MIN_POSITIONS_FOR_VOYAGE
    STATUS_ACTIVE = _module.STATUS_ACTIVE
    STATUS_DARK_VESSEL = _module.STATUS_DARK_VESSEL
    STATUS_SIGNAL_LOST = _module.STATUS_SIGNAL_LOST
    classify_dark_vessel = _module.classify_dark_vessel
    compute_vessel_voyage = _module.compute_vessel_voyage
    detect_vessel_boundary_crossings = _module.detect_vessel_boundary_crossings
    detect_vessel_signal_loss = _module.detect_vessel_signal_loss
    determine_vessel_status = _module.determine_vessel_status
    haversine_distance_nm = _module.haversine_distance_nm


# --- Test haversine_distance_nm ---


class TestHaversineDistanceNm:
    """Tests for the haversine distance calculation."""

    def test_same_point_zero_distance(self):
        """Distance from a point to itself should be 0."""
        dist = haversine_distance_nm(51.5, -0.1, 51.5, -0.1)
        assert dist == pytest.approx(0.0, abs=1e-10)

    def test_known_distance_london_paris(self):
        """London to Paris is approximately 190 NM."""
        dist = haversine_distance_nm(51.5074, -0.1278, 48.8566, 2.3522)
        assert 185.0 < dist < 200.0

    def test_symmetric(self):
        """Distance from A to B should equal distance from B to A."""
        d1 = haversine_distance_nm(40.0, -74.0, 51.5, -0.1)
        d2 = haversine_distance_nm(51.5, -0.1, 40.0, -74.0)
        assert d1 == pytest.approx(d2, rel=1e-10)


# --- Test detect_vessel_boundary_crossings ---


class TestDetectVesselBoundaryCrossings:
    """Tests for vessel bounding box entry/exit detection (Requirement 4.4)."""

    def setup_method(self):
        """Set up common test data."""
        self.bounding_boxes = [
            {
                "boundary_id": "strait_of_hormuz",
                "min_lat": 25.0,
                "max_lat": 27.0,
                "min_lon": 55.0,
                "max_lon": 57.0,
            },
            {
                "boundary_id": "english_channel",
                "min_lat": 50.0,
                "max_lat": 51.5,
                "min_lon": -2.0,
                "max_lon": 2.0,
            },
        ]

    def test_no_previous_position_returns_empty(self):
        """With no previous position, no crossings can be detected."""
        position = {
            "mmsi": "211234567",
            "latitude": 26.0,
            "longitude": 56.0,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_vessel_boundary_crossings(position, None, self.bounding_boxes)
        assert crossings == []

    def test_entry_detection(self):
        """Detect entry when vessel moves from outside to inside a box."""
        previous = {
            "mmsi": "211234567",
            "latitude": 24.5,  # Below strait_of_hormuz box
            "longitude": 56.0,
            "recorded_at": "2024-01-15T10:29:00+00:00",
        }
        current = {
            "mmsi": "211234567",
            "latitude": 26.0,  # Inside strait_of_hormuz box
            "longitude": 56.0,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_vessel_boundary_crossings(current, previous, self.bounding_boxes)
        assert len(crossings) == 1
        assert crossings[0]["mmsi"] == "211234567"
        assert crossings[0]["direction"] == "entry"
        assert crossings[0]["boundary_id"] == "strait_of_hormuz"
        assert crossings[0]["crossing_timestamp"] == "2024-01-15T10:30:00+00:00"
        assert crossings[0]["position"]["latitude"] == 26.0
        assert crossings[0]["position"]["longitude"] == 56.0

    def test_exit_detection(self):
        """Detect exit when vessel moves from inside to outside a box."""
        previous = {
            "mmsi": "211234567",
            "latitude": 26.0,  # Inside strait_of_hormuz box
            "longitude": 56.0,
            "recorded_at": "2024-01-15T10:29:00+00:00",
        }
        current = {
            "mmsi": "211234567",
            "latitude": 28.0,  # Above strait_of_hormuz box
            "longitude": 56.0,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_vessel_boundary_crossings(current, previous, self.bounding_boxes)
        assert len(crossings) == 1
        assert crossings[0]["direction"] == "exit"
        assert crossings[0]["boundary_id"] == "strait_of_hormuz"

    def test_no_crossing_both_inside(self):
        """No crossing when both positions are inside the same box."""
        previous = {
            "mmsi": "211234567",
            "latitude": 25.5,
            "longitude": 55.5,
            "recorded_at": "2024-01-15T10:29:00+00:00",
        }
        current = {
            "mmsi": "211234567",
            "latitude": 26.5,
            "longitude": 56.5,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_vessel_boundary_crossings(current, previous, self.bounding_boxes)
        assert crossings == []

    def test_no_crossing_both_outside(self):
        """No crossing when both positions are outside all boxes."""
        previous = {
            "mmsi": "211234567",
            "latitude": 30.0,
            "longitude": 40.0,
            "recorded_at": "2024-01-15T10:29:00+00:00",
        }
        current = {
            "mmsi": "211234567",
            "latitude": 31.0,
            "longitude": 41.0,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_vessel_boundary_crossings(current, previous, self.bounding_boxes)
        assert crossings == []

    def test_multiple_box_crossings(self):
        """Detect crossings across multiple bounding boxes simultaneously."""
        boxes = [
            {
                "boundary_id": "zone_a",
                "min_lat": 49.0,
                "max_lat": 50.0,
                "min_lon": -1.0,
                "max_lon": 1.0,
            },
            {
                "boundary_id": "zone_b",
                "min_lat": 50.0,
                "max_lat": 51.0,
                "min_lon": -1.0,
                "max_lon": 1.0,
            },
        ]
        previous = {
            "mmsi": "211234567",
            "latitude": 49.5,  # Inside zone_a
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:29:00+00:00",
        }
        current = {
            "mmsi": "211234567",
            "latitude": 50.5,  # Inside zone_b, outside zone_a
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_vessel_boundary_crossings(current, previous, boxes)
        assert len(crossings) == 2
        directions = {c["boundary_id"]: c["direction"] for c in crossings}
        assert directions["zone_a"] == "exit"
        assert directions["zone_b"] == "entry"

    def test_empty_bounding_boxes(self):
        """No crossings with empty bounding box list."""
        previous = {
            "mmsi": "211234567",
            "latitude": 50.0,
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:29:00+00:00",
        }
        current = {
            "mmsi": "211234567",
            "latitude": 51.0,
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_vessel_boundary_crossings(current, previous, [])
        assert crossings == []

    def test_crossing_with_datetime_timestamp(self):
        """Crossing detection works with datetime objects in recorded_at."""
        previous = {
            "mmsi": "211234567",
            "latitude": 24.5,
            "longitude": 56.0,
            "recorded_at": datetime(2024, 1, 15, 10, 29, 0, tzinfo=timezone.utc),
        }
        current = {
            "mmsi": "211234567",
            "latitude": 26.0,
            "longitude": 56.0,
            "recorded_at": datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
        }
        crossings = detect_vessel_boundary_crossings(current, previous, self.bounding_boxes)
        assert len(crossings) == 1
        assert crossings[0]["direction"] == "entry"

    def test_boundary_edge_entry(self):
        """Vessel at exact boundary edge is considered inside."""
        previous = {
            "mmsi": "211234567",
            "latitude": 24.9,
            "longitude": 56.0,
            "recorded_at": "2024-01-15T10:29:00+00:00",
        }
        current = {
            "mmsi": "211234567",
            "latitude": 25.0,  # Exactly on min_lat boundary
            "longitude": 55.0,  # Exactly on min_lon boundary
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_vessel_boundary_crossings(current, previous, self.bounding_boxes)
        assert len(crossings) == 1
        assert crossings[0]["direction"] == "entry"


# --- Test detect_vessel_signal_loss ---


class TestDetectVesselSignalLoss:
    """Tests for vessel signal loss detection (Requirement 4.5)."""

    def test_no_signal_loss_within_threshold(self):
        """No signal loss when within 15-minute threshold."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=10)  # 10 minutes, below 15 min threshold
        result = detect_vessel_signal_loss("211234567", last_pos, current_time=now)
        assert result is None

    def test_signal_loss_detected(self):
        """Signal loss detected when exceeding 15-minute threshold."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=20)  # 20 minutes, above 15 min threshold
        result = detect_vessel_signal_loss("211234567", last_pos, current_time=now)
        assert result is not None
        assert result["mmsi"] == "211234567"
        assert result["event_type"] == "signal_lost"
        assert result["silence_duration_seconds"] == pytest.approx(1200.0)
        assert result["new_status"] == STATUS_SIGNAL_LOST

    def test_signal_loss_exactly_at_threshold(self):
        """Exactly at 15-minute threshold should NOT trigger signal loss (> not >=)."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=15)  # Exactly 15 minutes
        result = detect_vessel_signal_loss("211234567", last_pos, current_time=now)
        assert result is None

    def test_signal_loss_just_over_threshold(self):
        """Just over 15-minute threshold should trigger signal loss."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=15, seconds=1)
        result = detect_vessel_signal_loss("211234567", last_pos, current_time=now)
        assert result is not None
        assert result["mmsi"] == "211234567"

    def test_custom_threshold(self):
        """Signal loss with custom threshold value."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=20)
        # With threshold = 25, 20 minutes should NOT trigger
        result = detect_vessel_signal_loss(
            "211234567", last_pos, threshold_minutes=25, current_time=now
        )
        assert result is None

        # With threshold = 18, 20 minutes SHOULD trigger
        result = detect_vessel_signal_loss(
            "211234567", last_pos, threshold_minutes=18, current_time=now
        )
        assert result is not None

    def test_signal_loss_naive_datetime(self):
        """Handles naive datetime (assumed UTC)."""
        now = datetime(2024, 1, 15, 10, 30, 0)  # naive
        last_pos = datetime(2024, 1, 15, 10, 10, 0)  # 20 min before, naive
        result = detect_vessel_signal_loss("211234567", last_pos, current_time=now)
        assert result is not None

    def test_signal_loss_contains_timestamps(self):
        """Result contains proper ISO format timestamps."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=30)
        result = detect_vessel_signal_loss("211234567", last_pos, current_time=now)
        assert result is not None
        assert "last_position_time" in result
        assert "detected_at" in result
        datetime.fromisoformat(result["last_position_time"])
        datetime.fromisoformat(result["detected_at"])

    def test_default_threshold_is_15_minutes(self):
        """Default signal loss threshold is 15 minutes."""
        assert DEFAULT_SIGNAL_LOSS_THRESHOLD_MINUTES == 15


# --- Test classify_dark_vessel ---


class TestClassifyDarkVessel:
    """Tests for dark vessel classification (Requirement 4.6)."""

    def test_no_dark_vessel_within_threshold(self):
        """No dark vessel when signal loss is less than 6 hours."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        signal_lost_since = now - timedelta(hours=5)  # 5 hours, below 6 hour threshold
        result = classify_dark_vessel("211234567", signal_lost_since, current_time=now)
        assert result is None

    def test_dark_vessel_at_threshold(self):
        """Dark vessel classified at exactly 6 hours (≥ threshold)."""
        now = datetime(2024, 1, 15, 16, 30, 0, tzinfo=timezone.utc)
        signal_lost_since = now - timedelta(hours=6)  # Exactly 6 hours
        result = classify_dark_vessel("211234567", signal_lost_since, current_time=now)
        assert result is not None
        assert result["mmsi"] == "211234567"
        assert result["event_type"] == "dark_vessel"
        assert result["priority"] == "high"
        assert result["new_status"] == STATUS_DARK_VESSEL

    def test_dark_vessel_beyond_threshold(self):
        """Dark vessel classified when signal loss exceeds 6 hours."""
        now = datetime(2024, 1, 15, 22, 0, 0, tzinfo=timezone.utc)
        signal_lost_since = now - timedelta(hours=10)
        result = classify_dark_vessel("211234567", signal_lost_since, current_time=now)
        assert result is not None
        assert result["duration_of_absence_hours"] == pytest.approx(10.0, abs=0.01)
        assert result["event_type"] == "dark_vessel"
        assert result["priority"] == "high"

    def test_dark_vessel_includes_last_known_position(self):
        """Dark vessel event includes last known position when provided."""
        now = datetime(2024, 1, 15, 16, 30, 0, tzinfo=timezone.utc)
        signal_lost_since = now - timedelta(hours=7)
        last_pos = {"latitude": 26.5, "longitude": 56.3}

        result = classify_dark_vessel(
            "211234567", signal_lost_since,
            current_time=now,
            last_known_position=last_pos,
        )
        assert result is not None
        assert result["last_known_position"] == last_pos

    def test_dark_vessel_without_last_known_position(self):
        """Dark vessel event works without last known position."""
        now = datetime(2024, 1, 15, 16, 30, 0, tzinfo=timezone.utc)
        signal_lost_since = now - timedelta(hours=8)

        result = classify_dark_vessel("211234567", signal_lost_since, current_time=now)
        assert result is not None
        assert result["last_known_position"] is None

    def test_dark_vessel_custom_threshold(self):
        """Dark vessel with custom threshold hours."""
        now = datetime(2024, 1, 15, 16, 30, 0, tzinfo=timezone.utc)
        signal_lost_since = now - timedelta(hours=4)

        # Default threshold 6 hours: 4 hours should NOT trigger
        result = classify_dark_vessel("211234567", signal_lost_since, current_time=now)
        assert result is None

        # Custom threshold 3 hours: 4 hours SHOULD trigger
        result = classify_dark_vessel(
            "211234567", signal_lost_since, threshold_hours=3, current_time=now
        )
        assert result is not None

    def test_dark_vessel_just_below_threshold(self):
        """Just below 6-hour threshold should NOT trigger dark vessel."""
        now = datetime(2024, 1, 15, 16, 30, 0, tzinfo=timezone.utc)
        signal_lost_since = now - timedelta(hours=5, minutes=59, seconds=59)
        result = classify_dark_vessel("211234567", signal_lost_since, current_time=now)
        assert result is None

    def test_dark_vessel_naive_datetime(self):
        """Handles naive datetime (assumed UTC)."""
        now = datetime(2024, 1, 15, 16, 30, 0)  # naive
        signal_lost_since = datetime(2024, 1, 15, 9, 0, 0)  # 7.5 hours before, naive
        result = classify_dark_vessel("211234567", signal_lost_since, current_time=now)
        assert result is not None

    def test_dark_vessel_contains_timestamps(self):
        """Result contains proper ISO format timestamps."""
        now = datetime(2024, 1, 15, 16, 30, 0, tzinfo=timezone.utc)
        signal_lost_since = now - timedelta(hours=8)
        result = classify_dark_vessel("211234567", signal_lost_since, current_time=now)
        assert result is not None
        assert "last_known_timestamp" in result
        assert "detected_at" in result
        datetime.fromisoformat(result["last_known_timestamp"])
        datetime.fromisoformat(result["detected_at"])

    def test_default_threshold_is_6_hours(self):
        """Default dark vessel threshold is 6 hours."""
        assert DEFAULT_DARK_VESSEL_THRESHOLD_HOURS == 6


# --- Test compute_vessel_voyage ---


class TestComputeVesselVoyage:
    """Tests for vessel voyage computation (Requirement 4.7)."""

    def _make_positions(
        self, start_lat: float, start_lon: float, n: int,
        duration_minutes: float = 60.0, lat_step: float = 0.05
    ) -> list[dict]:
        """Generate n positions along a north-south track spanning duration_minutes."""
        positions = []
        time_step = timedelta(minutes=duration_minutes / max(n - 1, 1))
        base_time = datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
        for i in range(n):
            positions.append({
                "mmsi": "211234567",
                "latitude": start_lat + i * lat_step,
                "longitude": start_lon,
                "recorded_at": base_time + time_step * i,
            })
        return positions

    def test_insufficient_positions(self):
        """Returns None when fewer than 10 positions."""
        positions = self._make_positions(50.0, 0.0, 9)
        result = compute_vessel_voyage(positions)
        assert result is None

    def test_insufficient_duration(self):
        """Returns None when 10 positions but duration < 30 minutes."""
        # 10 positions spanning only 20 minutes
        positions = self._make_positions(50.0, 0.0, 10, duration_minutes=20.0)
        result = compute_vessel_voyage(positions)
        assert result is None

    def test_successful_voyage_computation(self):
        """Computes voyage with sufficient positions and duration."""
        # 12 positions spanning 60 minutes
        positions = self._make_positions(50.0, 0.0, 12, duration_minutes=60.0)
        result = compute_vessel_voyage(positions)
        assert result is not None
        assert "departure_port" in result
        assert "destination_port" in result
        assert "estimated_time_of_arrival" in result
        assert "position_count" in result
        assert "track_duration_minutes" in result
        assert result["position_count"] == 12
        assert result["track_duration_minutes"] >= 30

    def test_departure_and_destination_positions(self):
        """Departure is first position, destination is last position."""
        positions = self._make_positions(50.0, -1.0, 15, duration_minutes=45.0)
        result = compute_vessel_voyage(positions)
        assert result is not None
        assert result["departure_position"]["latitude"] == pytest.approx(50.0)
        assert result["departure_position"]["longitude"] == pytest.approx(-1.0)
        # Destination should be further north
        assert result["destination_position"]["latitude"] > 50.0

    def test_voyage_port_description_format(self):
        """Port descriptions use coordinate format."""
        positions = self._make_positions(25.5, 56.0, 12, duration_minutes=45.0)
        result = compute_vessel_voyage(positions)
        assert result is not None
        assert "25.5000" in result["departure_port"]
        assert "56.0000" in result["departure_port"]

    def test_voyage_eta_is_valid_iso_timestamp(self):
        """ETA is a valid ISO format timestamp."""
        positions = self._make_positions(50.0, 0.0, 12, duration_minutes=60.0)
        result = compute_vessel_voyage(positions)
        assert result is not None
        eta = datetime.fromisoformat(result["estimated_time_of_arrival"])
        assert isinstance(eta, datetime)

    def test_exactly_10_positions_and_30_minutes(self):
        """Exactly 10 positions and 30 minutes duration works."""
        positions = self._make_positions(50.0, 0.0, 10, duration_minutes=30.5)
        result = compute_vessel_voyage(positions)
        assert result is not None
        assert result["position_count"] == 10

    def test_empty_positions(self):
        """Empty positions list returns None."""
        result = compute_vessel_voyage([])
        assert result is None

    def test_custom_min_positions_and_duration(self):
        """Custom min_positions and min_duration_minutes work."""
        # 5 positions over 20 minutes (below defaults, above custom)
        positions = self._make_positions(50.0, 0.0, 5, duration_minutes=20.0)

        # Default minimums (10 positions, 30 min) → None
        result = compute_vessel_voyage(positions)
        assert result is None

        # Custom minimums (3 positions, 15 min) → success
        result = compute_vessel_voyage(positions, min_positions=3, min_duration_minutes=15)
        assert result is not None

    def test_includes_distance_and_speed(self):
        """Result includes total distance and average speed."""
        positions = self._make_positions(50.0, 0.0, 12, duration_minutes=60.0)
        result = compute_vessel_voyage(positions)
        assert result is not None
        assert "total_distance_nm" in result
        assert "average_speed_knots" in result
        assert result["total_distance_nm"] > 0
        assert result["average_speed_knots"] > 0

    def test_default_thresholds(self):
        """Default thresholds are correct."""
        assert MIN_POSITIONS_FOR_VOYAGE == 10
        assert MIN_DURATION_MINUTES_FOR_VOYAGE == 30


# --- Test determine_vessel_status ---


class TestDetermineVesselStatus:
    """Tests for vessel state transition logic (Requirements 4.5, 4.6).

    State transitions:
        active → signal_lost (>15 min)
        signal_lost → dark_vessel (≥6 hours)
        NEVER: active → dark_vessel (must pass through signal_lost first)
    """

    def test_active_stays_active_within_threshold(self):
        """Active vessel stays active when within 15-minute threshold."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=10)
        status = determine_vessel_status(STATUS_ACTIVE, last_pos, current_time=now)
        assert status == STATUS_ACTIVE

    def test_active_to_signal_lost(self):
        """Active vessel transitions to signal_lost after >15 minutes."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=20)
        status = determine_vessel_status(STATUS_ACTIVE, last_pos, current_time=now)
        assert status == STATUS_SIGNAL_LOST

    def test_active_never_directly_to_dark_vessel(self):
        """Active vessel NEVER transitions directly to dark_vessel, even after 6+ hours."""
        now = datetime(2024, 1, 15, 20, 0, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(hours=8)  # 8 hours of silence
        # Should only go to signal_lost, NOT dark_vessel
        status = determine_vessel_status(STATUS_ACTIVE, last_pos, current_time=now)
        assert status == STATUS_SIGNAL_LOST
        assert status != STATUS_DARK_VESSEL

    def test_signal_lost_to_dark_vessel(self):
        """Signal-lost vessel transitions to dark_vessel after ≥6 hours."""
        now = datetime(2024, 1, 15, 20, 0, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(hours=7)
        status = determine_vessel_status(STATUS_SIGNAL_LOST, last_pos, current_time=now)
        assert status == STATUS_DARK_VESSEL

    def test_signal_lost_stays_signal_lost_below_dark_threshold(self):
        """Signal-lost vessel stays signal_lost when below dark vessel threshold."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(hours=3)  # 3 hours, above 15 min but below 6 hours
        status = determine_vessel_status(STATUS_SIGNAL_LOST, last_pos, current_time=now)
        assert status == STATUS_SIGNAL_LOST

    def test_signal_lost_reverts_to_active_on_new_data(self):
        """Signal-lost vessel reverts to active when new data arrives (within threshold)."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=5)  # Only 5 minutes, within threshold
        status = determine_vessel_status(STATUS_SIGNAL_LOST, last_pos, current_time=now)
        assert status == STATUS_ACTIVE

    def test_dark_vessel_stays_dark_vessel(self):
        """Dark vessel stays dark when silence continues."""
        now = datetime(2024, 1, 15, 20, 0, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(hours=12)
        status = determine_vessel_status(STATUS_DARK_VESSEL, last_pos, current_time=now)
        assert status == STATUS_DARK_VESSEL

    def test_dark_vessel_reverts_to_active_on_new_data(self):
        """Dark vessel reverts to active when new data arrives."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=2)  # Just received data
        status = determine_vessel_status(STATUS_DARK_VESSEL, last_pos, current_time=now)
        assert status == STATUS_ACTIVE

    def test_signal_lost_at_exactly_6_hours_becomes_dark(self):
        """Signal-lost at exactly 6 hours should become dark vessel (≥ 6 hours)."""
        now = datetime(2024, 1, 15, 16, 0, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(hours=6)  # Exactly 6 hours
        status = determine_vessel_status(STATUS_SIGNAL_LOST, last_pos, current_time=now)
        assert status == STATUS_DARK_VESSEL

    def test_active_at_exactly_15_minutes_stays_active(self):
        """Active at exactly 15 minutes stays active (> not >=)."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=15)
        status = determine_vessel_status(STATUS_ACTIVE, last_pos, current_time=now)
        assert status == STATUS_ACTIVE

    def test_naive_datetime_handled(self):
        """Handles naive datetime (assumed UTC)."""
        now = datetime(2024, 1, 15, 10, 30, 0)  # naive
        last_pos = datetime(2024, 1, 15, 10, 10, 0)  # 20 min before
        status = determine_vessel_status(STATUS_ACTIVE, last_pos, current_time=now)
        assert status == STATUS_SIGNAL_LOST

    def test_full_state_transition_sequence(self):
        """Test the full state transition: active → signal_lost → dark_vessel."""
        base_time = datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
        last_pos = base_time

        # At 10 minutes: still active
        t1 = base_time + timedelta(minutes=10)
        status = determine_vessel_status(STATUS_ACTIVE, last_pos, current_time=t1)
        assert status == STATUS_ACTIVE

        # At 20 minutes: becomes signal_lost
        t2 = base_time + timedelta(minutes=20)
        status = determine_vessel_status(STATUS_ACTIVE, last_pos, current_time=t2)
        assert status == STATUS_SIGNAL_LOST

        # At 3 hours: stays signal_lost
        t3 = base_time + timedelta(hours=3)
        status = determine_vessel_status(STATUS_SIGNAL_LOST, last_pos, current_time=t3)
        assert status == STATUS_SIGNAL_LOST

        # At 6 hours: becomes dark_vessel
        t4 = base_time + timedelta(hours=6)
        status = determine_vessel_status(STATUS_SIGNAL_LOST, last_pos, current_time=t4)
        assert status == STATUS_DARK_VESSEL

        # At 12 hours: stays dark_vessel
        t5 = base_time + timedelta(hours=12)
        status = determine_vessel_status(STATUS_DARK_VESSEL, last_pos, current_time=t5)
        assert status == STATUS_DARK_VESSEL
