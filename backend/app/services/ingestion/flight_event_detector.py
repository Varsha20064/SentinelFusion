"""Flight event detection for ADS-B tracking data.

Implements event detection functions that run after flight positions are stored:
- Bounding box entry/exit detection with direction, box ID, and crossing timestamp
- Signal-lost flagging after configurable threshold of no data (default 5 minutes)
- Route computation when ≥10 positions span ≥50 nautical miles
- ADS-B source unavailability detection (>60s) with retry at 30s intervals (max 10)

Requirements traced: 3.4, 3.5, 3.6, 3.7
"""

import logging
import math
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# Constants
EARTH_RADIUS_NM = 3440.065  # Earth radius in nautical miles
DEFAULT_SIGNAL_LOSS_THRESHOLD_MINUTES = 5
DEFAULT_SOURCE_UNAVAILABILITY_THRESHOLD_SECONDS = 60
DEFAULT_RETRY_INTERVAL_SECONDS = 30
DEFAULT_MAX_RETRY_ATTEMPTS = 10
MIN_POSITIONS_FOR_ROUTE = 10
MIN_DISTANCE_NM_FOR_ROUTE = 50.0
MAX_WAYPOINTS = 100


def haversine_distance_nm(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """Calculate the haversine distance between two points in nautical miles.

    Uses the haversine formula to compute the great-circle distance between
    two points on the Earth's surface specified by latitude and longitude.

    Args:
        lat1: Latitude of point 1 in degrees.
        lon1: Longitude of point 1 in degrees.
        lat2: Latitude of point 2 in degrees.
        lon2: Longitude of point 2 in degrees.

    Returns:
        Distance in nautical miles.
    """
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return EARTH_RADIUS_NM * c


def _is_inside_bounding_box(lat: float, lon: float, bbox: dict) -> bool:
    """Check if a point (lat, lon) is inside a bounding box.

    Args:
        lat: Latitude of the point.
        lon: Longitude of the point.
        bbox: Bounding box dict with keys: min_lat, max_lat, min_lon, max_lon.

    Returns:
        True if the point is inside the bounding box, False otherwise.
    """
    return (
        bbox["min_lat"] <= lat <= bbox["max_lat"]
        and bbox["min_lon"] <= lon <= bbox["max_lon"]
    )


def detect_boundary_crossings(
    position: dict,
    previous_position: Optional[dict],
    bounding_boxes: list[dict],
) -> list[dict]:
    """Detect bounding box entry/exit events between consecutive positions.

    Compares the current position against the previous position to determine
    if the aircraft has crossed any configured bounding box boundary.

    Args:
        position: Current position dict with keys: icao24, latitude, longitude,
            recorded_at.
        previous_position: Previous position dict (same keys), or None if this
            is the first position for this aircraft.
        bounding_boxes: List of bounding box dicts, each with keys:
            box_id, min_lat, max_lat, min_lon, max_lon.

    Returns:
        List of crossing event dicts, each containing:
            - icao24: Aircraft identifier
            - direction: "entry" or "exit"
            - box_id: Identifier of the crossed bounding box
            - crossing_timestamp: ISO timestamp of the crossing
    """
    if previous_position is None:
        # Cannot determine crossings without a previous position
        return []

    crossings: list[dict] = []

    current_lat = float(position["latitude"])
    current_lon = float(position["longitude"])
    prev_lat = float(previous_position["latitude"])
    prev_lon = float(previous_position["longitude"])
    icao24 = position["icao24"]

    # Determine crossing timestamp from position
    crossing_timestamp = position.get("recorded_at")
    if isinstance(crossing_timestamp, datetime):
        crossing_timestamp = crossing_timestamp.isoformat()

    for bbox in bounding_boxes:
        box_id = bbox.get("box_id", "unknown")

        was_inside = _is_inside_bounding_box(prev_lat, prev_lon, bbox)
        is_inside = _is_inside_bounding_box(current_lat, current_lon, bbox)

        if not was_inside and is_inside:
            # Entry event
            crossings.append({
                "icao24": icao24,
                "direction": "entry",
                "box_id": box_id,
                "crossing_timestamp": crossing_timestamp,
            })
            logger.info(
                "Aircraft %s entered bounding box %s at %s",
                icao24, box_id, crossing_timestamp,
            )
        elif was_inside and not is_inside:
            # Exit event
            crossings.append({
                "icao24": icao24,
                "direction": "exit",
                "box_id": box_id,
                "crossing_timestamp": crossing_timestamp,
            })
            logger.info(
                "Aircraft %s exited bounding box %s at %s",
                icao24, box_id, crossing_timestamp,
            )

    return crossings


def detect_signal_loss(
    icao24: str,
    last_position_time: datetime,
    threshold_minutes: int = DEFAULT_SIGNAL_LOSS_THRESHOLD_MINUTES,
    current_time: Optional[datetime] = None,
) -> Optional[dict]:
    """Detect signal loss for a tracked aircraft.

    Returns a signal loss event if the time since the last received position
    exceeds the configured threshold.

    Args:
        icao24: ICAO24 aircraft identifier.
        last_position_time: Timestamp of the last received position.
        threshold_minutes: Number of minutes after which signal is considered
            lost. Defaults to 5.
        current_time: Current time for comparison. Defaults to now (UTC).

    Returns:
        Signal loss event dict with keys: icao24, event_type, last_position_time,
        detected_at, silence_duration_seconds. Returns None if no signal loss.
    """
    if current_time is None:
        current_time = datetime.now(timezone.utc)

    # Ensure both times are timezone-aware for comparison
    if last_position_time.tzinfo is None:
        last_position_time = last_position_time.replace(tzinfo=timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)

    elapsed = current_time - last_position_time
    elapsed_seconds = elapsed.total_seconds()
    threshold_seconds = threshold_minutes * 60

    if elapsed_seconds > threshold_seconds:
        event = {
            "icao24": icao24,
            "event_type": "signal_lost",
            "last_position_time": last_position_time.isoformat(),
            "detected_at": current_time.isoformat(),
            "silence_duration_seconds": elapsed_seconds,
        }
        logger.warning(
            "Signal lost for aircraft %s: no data for %.1f minutes "
            "(threshold: %d minutes)",
            icao24, elapsed_seconds / 60, threshold_minutes,
        )
        return event

    return None


def compute_flight_route(positions: list[dict]) -> Optional[dict]:
    """Compute a flight route from a sequence of positions.

    Requires at least 10 positions spanning at least 50 nautical miles
    total distance. Computes departure point, destination point, and up
    to 100 waypoints evenly sampled from the position sequence.

    Args:
        positions: List of position dicts, each with keys: latitude, longitude.
            Should be ordered chronologically. May also include: altitude_feet,
            recorded_at.

    Returns:
        Route dict with keys:
            - departure_point: dict with lat, lon of first position
            - destination_point: dict with lat, lon of last position
            - waypoints: list of up to 100 waypoint dicts (lat, lon, and
              optionally alt, timestamp)
            - total_distance_nm: total track distance in nautical miles
            - position_count: number of positions used
        Returns None if fewer than 10 positions or total distance < 50 NM.
    """
    if len(positions) < MIN_POSITIONS_FOR_ROUTE:
        logger.debug(
            "Insufficient positions for route computation: %d (need >= %d)",
            len(positions), MIN_POSITIONS_FOR_ROUTE,
        )
        return None

    # Calculate total track distance
    total_distance_nm = 0.0
    for i in range(1, len(positions)):
        lat1 = float(positions[i - 1]["latitude"])
        lon1 = float(positions[i - 1]["longitude"])
        lat2 = float(positions[i]["latitude"])
        lon2 = float(positions[i]["longitude"])
        total_distance_nm += haversine_distance_nm(lat1, lon1, lat2, lon2)

    if total_distance_nm < MIN_DISTANCE_NM_FOR_ROUTE:
        logger.debug(
            "Insufficient distance for route computation: %.2f NM (need >= %d NM)",
            total_distance_nm, MIN_DISTANCE_NM_FOR_ROUTE,
        )
        return None

    # Departure and destination points
    first_pos = positions[0]
    last_pos = positions[-1]

    departure_point = {
        "lat": float(first_pos["latitude"]),
        "lon": float(first_pos["longitude"]),
    }
    destination_point = {
        "lat": float(last_pos["latitude"]),
        "lon": float(last_pos["longitude"]),
    }

    # Compute waypoints: evenly sample up to MAX_WAYPOINTS from the positions
    num_positions = len(positions)
    if num_positions <= MAX_WAYPOINTS:
        # Use all positions as waypoints
        sampled_indices = list(range(num_positions))
    else:
        # Evenly sample MAX_WAYPOINTS indices
        step = (num_positions - 1) / (MAX_WAYPOINTS - 1)
        sampled_indices = [round(i * step) for i in range(MAX_WAYPOINTS)]

    waypoints: list[dict] = []
    for idx in sampled_indices:
        pos = positions[idx]
        wp: dict = {
            "lat": float(pos["latitude"]),
            "lon": float(pos["longitude"]),
        }
        if pos.get("altitude_feet") is not None:
            wp["alt"] = int(pos["altitude_feet"])
        if pos.get("recorded_at") is not None:
            recorded = pos["recorded_at"]
            if isinstance(recorded, datetime):
                wp["timestamp"] = recorded.isoformat()
            else:
                wp["timestamp"] = str(recorded)
        waypoints.append(wp)

    route = {
        "departure_point": departure_point,
        "destination_point": destination_point,
        "waypoints": waypoints,
        "total_distance_nm": round(total_distance_nm, 2),
        "position_count": num_positions,
    }

    logger.info(
        "Computed flight route: %d positions, %.2f NM, %d waypoints",
        num_positions, total_distance_nm, len(waypoints),
    )
    return route


def detect_source_unavailability(
    last_data_received: datetime,
    threshold_seconds: int = DEFAULT_SOURCE_UNAVAILABILITY_THRESHOLD_SECONDS,
    current_time: Optional[datetime] = None,
) -> bool:
    """Detect if the ADS-B data source has been unavailable.

    Returns True if the time since the last received data exceeds the
    configured threshold (default 60 seconds).

    Args:
        last_data_received: Timestamp of the last successfully received data.
        threshold_seconds: Number of seconds after which the source is
            considered unavailable. Defaults to 60.
        current_time: Current time for comparison. Defaults to now (UTC).

    Returns:
        True if the ADS-B source has been unavailable for longer than
        the threshold, False otherwise.
    """
    if current_time is None:
        current_time = datetime.now(timezone.utc)

    # Ensure both times are timezone-aware
    if last_data_received.tzinfo is None:
        last_data_received = last_data_received.replace(tzinfo=timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)

    elapsed = current_time - last_data_received
    elapsed_seconds = elapsed.total_seconds()

    if elapsed_seconds > threshold_seconds:
        logger.warning(
            "ADS-B source unavailable: no data for %.1f seconds "
            "(threshold: %d seconds)",
            elapsed_seconds, threshold_seconds,
        )
        return True

    return False


class SourceUnavailabilityHandler:
    """Manages ADS-B source unavailability detection with retry logic.

    When the ADS-B data source becomes unavailable (no data for > 60 seconds),
    this handler retries connection at 30-second intervals for up to 10 attempts.

    Attributes:
        retry_interval_seconds: Interval between retry attempts (default 30s).
        max_retry_attempts: Maximum number of retry attempts (default 10).
        current_attempt: Current retry attempt number (0 = no retries yet).
        is_unavailable: Whether the source is currently marked unavailable.
        last_data_received: Timestamp of last successfully received data.
    """

    def __init__(
        self,
        threshold_seconds: int = DEFAULT_SOURCE_UNAVAILABILITY_THRESHOLD_SECONDS,
        retry_interval_seconds: int = DEFAULT_RETRY_INTERVAL_SECONDS,
        max_retry_attempts: int = DEFAULT_MAX_RETRY_ATTEMPTS,
    ):
        """Initialize the SourceUnavailabilityHandler.

        Args:
            threshold_seconds: Seconds of no data before source is unavailable.
            retry_interval_seconds: Seconds between retry attempts.
            max_retry_attempts: Maximum number of retry attempts.
        """
        self.threshold_seconds = threshold_seconds
        self.retry_interval_seconds = retry_interval_seconds
        self.max_retry_attempts = max_retry_attempts
        self.current_attempt: int = 0
        self.is_unavailable: bool = False
        self.last_data_received: Optional[datetime] = None

    def record_data_received(self, timestamp: Optional[datetime] = None) -> None:
        """Record that data was successfully received, resetting state.

        Args:
            timestamp: Timestamp of received data. Defaults to now (UTC).
        """
        if timestamp is None:
            timestamp = datetime.now(timezone.utc)
        self.last_data_received = timestamp
        self.is_unavailable = False
        self.current_attempt = 0

    def check_availability(
        self, current_time: Optional[datetime] = None
    ) -> dict:
        """Check if the ADS-B source is unavailable and manage retry state.

        Args:
            current_time: Current time for comparison. Defaults to now (UTC).

        Returns:
            Status dict with keys:
                - unavailable: bool indicating if source is unavailable
                - should_retry: bool indicating if a retry should be attempted
                - attempt_number: current retry attempt number
                - max_attempts_reached: bool indicating all retries exhausted
                - elapsed_seconds: seconds since last data received
        """
        if current_time is None:
            current_time = datetime.now(timezone.utc)

        # If we've never received data, assume available (initial state)
        if self.last_data_received is None:
            return {
                "unavailable": False,
                "should_retry": False,
                "attempt_number": 0,
                "max_attempts_reached": False,
                "elapsed_seconds": 0,
            }

        unavailable = detect_source_unavailability(
            self.last_data_received, self.threshold_seconds, current_time
        )

        if not unavailable:
            # Source is available
            self.is_unavailable = False
            self.current_attempt = 0
            return {
                "unavailable": False,
                "should_retry": False,
                "attempt_number": 0,
                "max_attempts_reached": False,
                "elapsed_seconds": (
                    current_time - self.last_data_received
                ).total_seconds(),
            }

        # Source is unavailable
        self.is_unavailable = True
        max_reached = self.current_attempt >= self.max_retry_attempts
        should_retry = not max_reached

        if should_retry:
            self.current_attempt += 1
            logger.info(
                "ADS-B source unavailable, retry attempt %d/%d",
                self.current_attempt, self.max_retry_attempts,
            )

        elapsed = (current_time - self.last_data_received).total_seconds()

        return {
            "unavailable": True,
            "should_retry": should_retry,
            "attempt_number": self.current_attempt,
            "max_attempts_reached": max_reached,
            "elapsed_seconds": elapsed,
        }
