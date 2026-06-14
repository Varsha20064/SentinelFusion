"""Unit tests for the flight event detection module.

Tests detect_boundary_crossings, detect_signal_loss, compute_flight_route,
detect_source_unavailability, and SourceUnavailabilityHandler.

Requirements traced: 3.4, 3.5, 3.6, 3.7
"""

import importlib.util
import os
from datetime import datetime, timedelta, timezone

import pytest

try:
    from app.services.ingestion.flight_event_detector import (
        DEFAULT_SIGNAL_LOSS_THRESHOLD_MINUTES,
        DEFAULT_SOURCE_UNAVAILABILITY_THRESHOLD_SECONDS,
        MAX_WAYPOINTS,
        MIN_DISTANCE_NM_FOR_ROUTE,
        MIN_POSITIONS_FOR_ROUTE,
        SourceUnavailabilityHandler,
        compute_flight_route,
        detect_boundary_crossings,
        detect_signal_loss,
        detect_source_unavailability,
        haversine_distance_nm,
    )
except ImportError:
    # Fallback: direct file import when project dependencies aren't installed
    _MODULE_PATH = os.path.join(
        os.path.dirname(__file__),
        "..",
        "services",
        "ingestion",
        "flight_event_detector.py",
    )
    _spec = importlib.util.spec_from_file_location(
        "app.services.ingestion.flight_event_detector", _MODULE_PATH
    )
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)

    DEFAULT_SIGNAL_LOSS_THRESHOLD_MINUTES = _module.DEFAULT_SIGNAL_LOSS_THRESHOLD_MINUTES
    DEFAULT_SOURCE_UNAVAILABILITY_THRESHOLD_SECONDS = _module.DEFAULT_SOURCE_UNAVAILABILITY_THRESHOLD_SECONDS
    MAX_WAYPOINTS = _module.MAX_WAYPOINTS
    MIN_DISTANCE_NM_FOR_ROUTE = _module.MIN_DISTANCE_NM_FOR_ROUTE
    MIN_POSITIONS_FOR_ROUTE = _module.MIN_POSITIONS_FOR_ROUTE
    SourceUnavailabilityHandler = _module.SourceUnavailabilityHandler
    compute_flight_route = _module.compute_flight_route
    detect_boundary_crossings = _module.detect_boundary_crossings
    detect_signal_loss = _module.detect_signal_loss
    detect_source_unavailability = _module.detect_source_unavailability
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
        # London: 51.5074, -0.1278; Paris: 48.8566, 2.3522
        dist = haversine_distance_nm(51.5074, -0.1278, 48.8566, 2.3522)
        assert 185.0 < dist < 200.0

    def test_equator_one_degree_longitude(self):
        """One degree of longitude at the equator is ~60 NM."""
        dist = haversine_distance_nm(0.0, 0.0, 0.0, 1.0)
        assert 59.0 < dist < 61.0

    def test_symmetric(self):
        """Distance from A to B should equal distance from B to A."""
        d1 = haversine_distance_nm(40.0, -74.0, 51.5, -0.1)
        d2 = haversine_distance_nm(51.5, -0.1, 40.0, -74.0)
        assert d1 == pytest.approx(d2, rel=1e-10)

    def test_antipodal_points(self):
        """Antipodal points should be ~10,800 NM apart (half earth circumference)."""
        dist = haversine_distance_nm(0.0, 0.0, 0.0, 180.0)
        assert 10790.0 < dist < 10810.0


# --- Test detect_boundary_crossings ---


class TestDetectBoundaryCrossings:
    """Tests for bounding box entry/exit detection."""

    def setup_method(self):
        """Set up common test data."""
        self.bounding_boxes = [
            {
                "box_id": "restricted_zone_1",
                "min_lat": 50.0,
                "max_lat": 52.0,
                "min_lon": -1.0,
                "max_lon": 1.0,
            },
            {
                "box_id": "area_of_interest_2",
                "min_lat": 48.0,
                "max_lat": 49.0,
                "min_lon": 2.0,
                "max_lon": 3.0,
            },
        ]

    def test_no_previous_position_returns_empty(self):
        """With no previous position, no crossings can be detected."""
        position = {
            "icao24": "a1b2c3",
            "latitude": 51.0,
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_boundary_crossings(position, None, self.bounding_boxes)
        assert crossings == []

    def test_entry_detection(self):
        """Detect entry when aircraft moves from outside to inside a box."""
        previous = {
            "icao24": "a1b2c3",
            "latitude": 49.5,  # Below box 1
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:29:30+00:00",
        }
        current = {
            "icao24": "a1b2c3",
            "latitude": 50.5,  # Inside box 1
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_boundary_crossings(current, previous, self.bounding_boxes)
        assert len(crossings) == 1
        assert crossings[0]["icao24"] == "a1b2c3"
        assert crossings[0]["direction"] == "entry"
        assert crossings[0]["box_id"] == "restricted_zone_1"
        assert crossings[0]["crossing_timestamp"] == "2024-01-15T10:30:00+00:00"

    def test_exit_detection(self):
        """Detect exit when aircraft moves from inside to outside a box."""
        previous = {
            "icao24": "a1b2c3",
            "latitude": 51.0,  # Inside box 1
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:29:30+00:00",
        }
        current = {
            "icao24": "a1b2c3",
            "latitude": 53.0,  # Above box 1
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_boundary_crossings(current, previous, self.bounding_boxes)
        assert len(crossings) == 1
        assert crossings[0]["direction"] == "exit"
        assert crossings[0]["box_id"] == "restricted_zone_1"

    def test_no_crossing_both_inside(self):
        """No crossing when both positions are inside the same box."""
        previous = {
            "icao24": "a1b2c3",
            "latitude": 50.5,
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:29:30+00:00",
        }
        current = {
            "icao24": "a1b2c3",
            "latitude": 51.5,
            "longitude": 0.5,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_boundary_crossings(current, previous, self.bounding_boxes)
        assert crossings == []

    def test_no_crossing_both_outside(self):
        """No crossing when both positions are outside all boxes."""
        previous = {
            "icao24": "a1b2c3",
            "latitude": 45.0,
            "longitude": 10.0,
            "recorded_at": "2024-01-15T10:29:30+00:00",
        }
        current = {
            "icao24": "a1b2c3",
            "latitude": 46.0,
            "longitude": 11.0,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_boundary_crossings(current, previous, self.bounding_boxes)
        assert crossings == []

    def test_multiple_box_crossings(self):
        """Detect crossings across multiple bounding boxes simultaneously."""
        # Create boxes that the aircraft exits one and enters another
        boxes = [
            {
                "box_id": "box_a",
                "min_lat": 49.0,
                "max_lat": 50.0,
                "min_lon": -1.0,
                "max_lon": 1.0,
            },
            {
                "box_id": "box_b",
                "min_lat": 50.0,
                "max_lat": 51.0,
                "min_lon": -1.0,
                "max_lon": 1.0,
            },
        ]
        previous = {
            "icao24": "a1b2c3",
            "latitude": 49.5,  # Inside box_a
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:29:30+00:00",
        }
        current = {
            "icao24": "a1b2c3",
            "latitude": 50.5,  # Inside box_b, outside box_a
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_boundary_crossings(current, previous, boxes)
        assert len(crossings) == 2
        directions = {c["box_id"]: c["direction"] for c in crossings}
        assert directions["box_a"] == "exit"
        assert directions["box_b"] == "entry"

    def test_empty_bounding_boxes(self):
        """No crossings with empty bounding box list."""
        previous = {
            "icao24": "a1b2c3",
            "latitude": 50.0,
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:29:30+00:00",
        }
        current = {
            "icao24": "a1b2c3",
            "latitude": 51.0,
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_boundary_crossings(current, previous, [])
        assert crossings == []

    def test_crossing_with_datetime_timestamp(self):
        """Crossing detection works with datetime objects in recorded_at."""
        previous = {
            "icao24": "a1b2c3",
            "latitude": 49.0,
            "longitude": 0.0,
            "recorded_at": datetime(2024, 1, 15, 10, 29, 30, tzinfo=timezone.utc),
        }
        current = {
            "icao24": "a1b2c3",
            "latitude": 51.0,
            "longitude": 0.0,
            "recorded_at": datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
        }
        crossings = detect_boundary_crossings(current, previous, self.bounding_boxes)
        assert len(crossings) == 1
        assert crossings[0]["direction"] == "entry"

    def test_boundary_edge_entry(self):
        """Aircraft at exact boundary edge is considered inside."""
        previous = {
            "icao24": "a1b2c3",
            "latitude": 49.9,
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:29:30+00:00",
        }
        current = {
            "icao24": "a1b2c3",
            "latitude": 50.0,  # Exactly on min_lat boundary
            "longitude": 0.0,
            "recorded_at": "2024-01-15T10:30:00+00:00",
        }
        crossings = detect_boundary_crossings(current, previous, self.bounding_boxes)
        assert len(crossings) == 1
        assert crossings[0]["direction"] == "entry"


# --- Test detect_signal_loss ---


class TestDetectSignalLoss:
    """Tests for signal loss detection."""

    def test_no_signal_loss_within_threshold(self):
        """No signal loss when within the threshold."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=3)  # 3 minutes ago, below 5 min threshold
        result = detect_signal_loss("a1b2c3", last_pos, current_time=now)
        assert result is None

    def test_signal_loss_detected(self):
        """Signal loss detected when exceeding threshold."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=6)  # 6 minutes ago, above 5 min threshold
        result = detect_signal_loss("a1b2c3", last_pos, current_time=now)
        assert result is not None
        assert result["icao24"] == "a1b2c3"
        assert result["event_type"] == "signal_lost"
        assert result["silence_duration_seconds"] == pytest.approx(360.0)

    def test_signal_loss_exactly_at_threshold(self):
        """Exactly at threshold should NOT trigger signal loss (> not >=)."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=5)  # Exactly 5 minutes
        result = detect_signal_loss("a1b2c3", last_pos, current_time=now)
        assert result is None

    def test_signal_loss_just_over_threshold(self):
        """Just over threshold should trigger signal loss."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=5, seconds=1)
        result = detect_signal_loss("a1b2c3", last_pos, current_time=now)
        assert result is not None
        assert result["icao24"] == "a1b2c3"

    def test_custom_threshold(self):
        """Signal loss with custom threshold."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=8)
        # With threshold = 10, 8 minutes should NOT trigger
        result = detect_signal_loss("a1b2c3", last_pos, threshold_minutes=10, current_time=now)
        assert result is None

        # With threshold = 7, 8 minutes SHOULD trigger
        result = detect_signal_loss("a1b2c3", last_pos, threshold_minutes=7, current_time=now)
        assert result is not None

    def test_signal_loss_naive_datetime(self):
        """Handles naive datetime (assumed UTC)."""
        now = datetime(2024, 1, 15, 10, 30, 0)  # naive
        last_pos = datetime(2024, 1, 15, 10, 24, 0)  # 6 min before, naive
        result = detect_signal_loss("a1b2c3", last_pos, current_time=now)
        assert result is not None

    def test_signal_loss_contains_timestamps(self):
        """Result contains proper ISO format timestamps."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_pos = now - timedelta(minutes=10)
        result = detect_signal_loss("a1b2c3", last_pos, current_time=now)
        assert result is not None
        assert "last_position_time" in result
        assert "detected_at" in result
        # Should be valid ISO format
        datetime.fromisoformat(result["last_position_time"])
        datetime.fromisoformat(result["detected_at"])


# --- Test compute_flight_route ---


class TestComputeFlightRoute:
    """Tests for flight route computation."""

    def _make_positions_along_track(
        self, start_lat: float, start_lon: float, n: int, step_nm: float = 10.0
    ) -> list[dict]:
        """Generate positions along a straight north-south track.

        Each step_nm is approximately step_nm / 60 degrees of latitude.
        """
        positions = []
        lat_step = step_nm / 60.0  # Approximately step_nm NM per degree at mid-latitudes
        for i in range(n):
            positions.append({
                "latitude": start_lat + i * lat_step,
                "longitude": start_lon,
                "altitude_feet": 35000,
                "recorded_at": datetime(
                    2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc
                ) + timedelta(seconds=30 * i),
            })
        return positions

    def test_insufficient_positions(self):
        """Returns None when fewer than 10 positions."""
        positions = self._make_positions_along_track(50.0, 0.0, 9, step_nm=10.0)
        result = compute_flight_route(positions)
        assert result is None

    def test_insufficient_distance(self):
        """Returns None when 10 positions but total distance < 50 NM."""
        # 10 positions with small steps (1 NM each = 9 NM total)
        positions = self._make_positions_along_track(50.0, 0.0, 10, step_nm=1.0)
        result = compute_flight_route(positions)
        assert result is None

    def test_successful_route_computation(self):
        """Computes route with sufficient positions and distance."""
        # 12 positions with 6 NM steps = 66 NM total (> 50 NM)
        positions = self._make_positions_along_track(50.0, 0.0, 12, step_nm=6.0)
        result = compute_flight_route(positions)
        assert result is not None
        assert "departure_point" in result
        assert "destination_point" in result
        assert "waypoints" in result
        assert "total_distance_nm" in result
        assert "position_count" in result
        assert result["position_count"] == 12
        assert result["total_distance_nm"] >= 50.0

    def test_departure_and_destination_points(self):
        """Departure is first position, destination is last position."""
        positions = self._make_positions_along_track(50.0, -1.0, 15, step_nm=5.0)
        result = compute_flight_route(positions)
        assert result is not None
        assert result["departure_point"]["lat"] == pytest.approx(50.0)
        assert result["departure_point"]["lon"] == pytest.approx(-1.0)
        # Destination should be further north
        assert result["destination_point"]["lat"] > 50.0

    def test_waypoints_count_limited_to_100(self):
        """Waypoints are limited to MAX_WAYPOINTS (100)."""
        # 150 positions with enough distance
        positions = self._make_positions_along_track(40.0, 0.0, 150, step_nm=1.0)
        result = compute_flight_route(positions)
        assert result is not None
        assert len(result["waypoints"]) <= MAX_WAYPOINTS

    def test_waypoints_include_altitude_and_timestamp(self):
        """Waypoints include altitude and timestamp when available."""
        positions = self._make_positions_along_track(50.0, 0.0, 12, step_nm=6.0)
        result = compute_flight_route(positions)
        assert result is not None
        for wp in result["waypoints"]:
            assert "lat" in wp
            assert "lon" in wp
            assert "alt" in wp
            assert "timestamp" in wp

    def test_ten_positions_exactly_at_50nm(self):
        """Exactly 10 positions spanning exactly 50+ NM works."""
        # 10 positions with ~5.6 NM steps = ~50.4 NM total
        positions = self._make_positions_along_track(50.0, 0.0, 10, step_nm=5.6)
        result = compute_flight_route(positions)
        assert result is not None

    def test_empty_positions(self):
        """Empty positions list returns None."""
        result = compute_flight_route([])
        assert result is None

    def test_waypoints_fewer_than_100_uses_all(self):
        """When positions < 100, all are used as waypoints."""
        positions = self._make_positions_along_track(50.0, 0.0, 15, step_nm=5.0)
        result = compute_flight_route(positions)
        assert result is not None
        assert len(result["waypoints"]) == 15


# --- Test detect_source_unavailability ---


class TestDetectSourceUnavailability:
    """Tests for ADS-B source unavailability detection."""

    def test_source_available_within_threshold(self):
        """Source is available when last data is within threshold."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_data = now - timedelta(seconds=30)
        result = detect_source_unavailability(last_data, current_time=now)
        assert result is False

    def test_source_unavailable_beyond_threshold(self):
        """Source is unavailable when last data exceeds threshold."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_data = now - timedelta(seconds=90)  # 90s > 60s threshold
        result = detect_source_unavailability(last_data, current_time=now)
        assert result is True

    def test_source_exactly_at_threshold(self):
        """Exactly at threshold should NOT be unavailable (> not >=)."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_data = now - timedelta(seconds=60)
        result = detect_source_unavailability(last_data, current_time=now)
        assert result is False

    def test_source_just_over_threshold(self):
        """Just over threshold should be unavailable."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_data = now - timedelta(seconds=61)
        result = detect_source_unavailability(last_data, current_time=now)
        assert result is True

    def test_custom_threshold(self):
        """Custom threshold works correctly."""
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_data = now - timedelta(seconds=45)
        # Default threshold 60s, 45s should be available
        assert detect_source_unavailability(last_data, current_time=now) is False
        # Custom threshold 30s, 45s should be unavailable
        assert detect_source_unavailability(
            last_data, threshold_seconds=30, current_time=now
        ) is True

    def test_naive_datetime_handled(self):
        """Handles naive datetime (assumed UTC)."""
        now = datetime(2024, 1, 15, 10, 30, 0)  # naive
        last_data = datetime(2024, 1, 15, 10, 28, 0)  # 2 min before, > 60s
        result = detect_source_unavailability(last_data, current_time=now)
        assert result is True


# --- Test SourceUnavailabilityHandler ---


class TestSourceUnavailabilityHandler:
    """Tests for the SourceUnavailabilityHandler class."""

    def test_initial_state_is_available(self):
        """Initially, with no data received, source reports as available."""
        handler = SourceUnavailabilityHandler()
        status = handler.check_availability()
        assert status["unavailable"] is False
        assert status["should_retry"] is False
        assert status["attempt_number"] == 0

    def test_record_data_resets_state(self):
        """Recording received data resets unavailability state."""
        handler = SourceUnavailabilityHandler()
        now = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        handler.record_data_received(now)
        assert handler.last_data_received == now
        assert handler.is_unavailable is False
        assert handler.current_attempt == 0

    def test_becomes_unavailable_after_threshold(self):
        """Source becomes unavailable after threshold elapsed."""
        handler = SourceUnavailabilityHandler(threshold_seconds=60)
        data_time = datetime(2024, 1, 15, 10, 28, 0, tzinfo=timezone.utc)
        check_time = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        # 120 seconds elapsed > 60s threshold

        handler.record_data_received(data_time)
        status = handler.check_availability(current_time=check_time)
        assert status["unavailable"] is True
        assert status["should_retry"] is True
        assert status["attempt_number"] == 1

    def test_retry_increments_attempt_counter(self):
        """Each check increments the retry attempt counter."""
        handler = SourceUnavailabilityHandler(threshold_seconds=60)
        data_time = datetime(2024, 1, 15, 10, 28, 0, tzinfo=timezone.utc)
        check_time = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)

        handler.record_data_received(data_time)

        # First check
        status = handler.check_availability(current_time=check_time)
        assert status["attempt_number"] == 1

        # Second check (30s later)
        check_time2 = check_time + timedelta(seconds=30)
        status = handler.check_availability(current_time=check_time2)
        assert status["attempt_number"] == 2

    def test_max_retries_reached(self):
        """After max retries, should_retry becomes False."""
        handler = SourceUnavailabilityHandler(
            threshold_seconds=60, max_retry_attempts=3
        )
        data_time = datetime(2024, 1, 15, 10, 28, 0, tzinfo=timezone.utc)
        base_time = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)

        handler.record_data_received(data_time)

        # Exhaust retries
        for i in range(3):
            check_time = base_time + timedelta(seconds=30 * i)
            status = handler.check_availability(current_time=check_time)
            assert status["should_retry"] is True
            assert status["attempt_number"] == i + 1

        # Next check: max reached
        check_time = base_time + timedelta(seconds=30 * 3)
        status = handler.check_availability(current_time=check_time)
        assert status["max_attempts_reached"] is True
        assert status["should_retry"] is False

    def test_data_received_resets_after_unavailable(self):
        """Receiving data after being unavailable resets the handler."""
        handler = SourceUnavailabilityHandler(threshold_seconds=60)
        data_time = datetime(2024, 1, 15, 10, 28, 0, tzinfo=timezone.utc)
        check_time = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)

        handler.record_data_received(data_time)

        # Trigger unavailability
        status = handler.check_availability(current_time=check_time)
        assert status["unavailable"] is True
        assert handler.current_attempt == 1

        # Source comes back
        new_data_time = datetime(2024, 1, 15, 10, 30, 30, tzinfo=timezone.utc)
        handler.record_data_received(new_data_time)

        # Check availability again - should be available
        check_time2 = datetime(2024, 1, 15, 10, 30, 45, tzinfo=timezone.utc)
        status = handler.check_availability(current_time=check_time2)
        assert status["unavailable"] is False
        assert handler.current_attempt == 0

    def test_default_max_retry_attempts_is_10(self):
        """Default max retry attempts is 10."""
        handler = SourceUnavailabilityHandler()
        assert handler.max_retry_attempts == 10

    def test_default_retry_interval_is_30s(self):
        """Default retry interval is 30 seconds."""
        handler = SourceUnavailabilityHandler()
        assert handler.retry_interval_seconds == 30

    def test_default_threshold_is_60s(self):
        """Default unavailability threshold is 60 seconds."""
        handler = SourceUnavailabilityHandler()
        assert handler.threshold_seconds == 60
