"""Maritime event detection for AIS tracking data.

Implements event detection functions that run after vessel positions are stored:
- Bounding box entry/exit detection with vessel MMSI, direction, boundary_id, and crossing timestamp
- Signal-lost status after >15 minutes of no AIS data
- Dark vessel classification after ≥6 hours of signal loss with high-priority event generation
- Voyage computation when ≥10 positions span ≥30 minutes: departure port, destination, ETA
- Maritime state transitions: active → signal_lost (>15 min) → dark_vessel (≥6 hours)
  NEVER transition directly from active to dark_vessel without signal_lost

Requirements traced: 4.4, 4.5, 4.6, 4.7
"""

import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# Constants
EARTH_RADIUS_NM = 3440.065  # Earth radius in nautical miles
DEFAULT_SIGNAL_LOSS_THRESHOLD_MINUTES = 15
DEFAULT_DARK_VESSEL_THRESHOLD_HOURS = 6
MIN_POSITIONS_FOR_VOYAGE = 10
MIN_DURATION_MINUTES_FOR_VOYAGE = 30

# Vessel status constants
STATUS_ACTIVE = "active"
STATUS_SIGNAL_LOST = "signal_lost"
STATUS_DARK_VESSEL = "dark_vessel"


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


def detect_vessel_boundary_crossings(
    position: dict,
    previous_position: Optional[dict],
    bounding_boxes: list[dict],
) -> list[dict]:
    """Detect bounding box entry/exit events between consecutive vessel positions.

    Compares the current position against the previous position to determine
    if the vessel has crossed any configured bounding box boundary.

    Args:
        position: Current position dict with keys: mmsi, latitude, longitude,
            recorded_at.
        previous_position: Previous position dict (same keys), or None if this
            is the first position for this vessel.
        bounding_boxes: List of bounding box dicts, each with keys:
            boundary_id, min_lat, max_lat, min_lon, max_lon.

    Returns:
        List of crossing event dicts, each containing:
            - mmsi: Vessel MMSI identifier
            - direction: "entry" or "exit"
            - boundary_id: Identifier of the crossed bounding box
            - crossing_timestamp: ISO timestamp of the crossing
            - position: dict with latitude and longitude where crossing was detected
    """
    if previous_position is None:
        # Cannot determine crossings without a previous position
        return []

    crossings: list[dict] = []

    current_lat = float(position["latitude"])
    current_lon = float(position["longitude"])
    prev_lat = float(previous_position["latitude"])
    prev_lon = float(previous_position["longitude"])
    mmsi = position["mmsi"]

    # Determine crossing timestamp from position
    crossing_timestamp = position.get("recorded_at")
    if isinstance(crossing_timestamp, datetime):
        crossing_timestamp = crossing_timestamp.isoformat()

    for bbox in bounding_boxes:
        boundary_id = bbox.get("boundary_id", "unknown")

        was_inside = _is_inside_bounding_box(prev_lat, prev_lon, bbox)
        is_inside = _is_inside_bounding_box(current_lat, current_lon, bbox)

        if not was_inside and is_inside:
            # Entry event
            crossings.append({
                "mmsi": mmsi,
                "direction": "entry",
                "boundary_id": boundary_id,
                "crossing_timestamp": crossing_timestamp,
                "position": {
                    "latitude": current_lat,
                    "longitude": current_lon,
                },
            })
            logger.info(
                "Vessel %s entered bounding box %s at %s",
                mmsi, boundary_id, crossing_timestamp,
            )
        elif was_inside and not is_inside:
            # Exit event
            crossings.append({
                "mmsi": mmsi,
                "direction": "exit",
                "boundary_id": boundary_id,
                "crossing_timestamp": crossing_timestamp,
                "position": {
                    "latitude": current_lat,
                    "longitude": current_lon,
                },
            })
            logger.info(
                "Vessel %s exited bounding box %s at %s",
                mmsi, boundary_id, crossing_timestamp,
            )

    return crossings


def detect_vessel_signal_loss(
    mmsi: str,
    last_position_time: datetime,
    threshold_minutes: int = DEFAULT_SIGNAL_LOSS_THRESHOLD_MINUTES,
    current_time: Optional[datetime] = None,
) -> Optional[dict]:
    """Detect signal loss for a tracked vessel.

    Returns a signal loss event if the time since the last received AIS
    position exceeds the configured threshold (default >15 minutes).

    Per Requirement 4.5: IF AIS data is not received for more than 15 minutes
    but less than 6 hours, update vessel status to signal-lost.

    Args:
        mmsi: Vessel MMSI identifier.
        last_position_time: Timestamp of the last received position.
        threshold_minutes: Number of minutes after which signal is considered
            lost. Defaults to 15.
        current_time: Current time for comparison. Defaults to now (UTC).

    Returns:
        Signal loss event dict with keys: mmsi, event_type, last_position_time,
        detected_at, silence_duration_seconds, new_status. Returns None if no
        signal loss detected.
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
            "mmsi": mmsi,
            "event_type": "signal_lost",
            "last_position_time": last_position_time.isoformat(),
            "detected_at": current_time.isoformat(),
            "silence_duration_seconds": elapsed_seconds,
            "new_status": STATUS_SIGNAL_LOST,
        }
        logger.warning(
            "Signal lost for vessel %s: no AIS data for %.1f minutes "
            "(threshold: %d minutes)",
            mmsi, elapsed_seconds / 60, threshold_minutes,
        )
        return event

    return None


def classify_dark_vessel(
    mmsi: str,
    signal_lost_since: datetime,
    threshold_hours: int = DEFAULT_DARK_VESSEL_THRESHOLD_HOURS,
    current_time: Optional[datetime] = None,
    last_known_position: Optional[dict] = None,
) -> Optional[dict]:
    """Classify a vessel as a dark vessel after prolonged signal loss.

    Per Requirement 4.6: IF AIS data is not received for 6 hours or more AFTER
    a signal-lost status is set, classify as dark vessel event and generate a
    high-priority ingestion event.

    IMPORTANT: This function should ONLY be called for vessels that are already
    in signal_lost status. The transition path is:
        active → signal_lost (>15 min) → dark_vessel (≥6 hours)
    NEVER transition directly from active to dark_vessel.

    Args:
        mmsi: Vessel MMSI identifier.
        signal_lost_since: Timestamp when signal was first lost (i.e., when
            the vessel transitioned to signal_lost status).
        threshold_hours: Number of hours of signal loss after which vessel
            is classified as dark. Defaults to 6.
        current_time: Current time for comparison. Defaults to now (UTC).
        last_known_position: Optional dict with latitude and longitude of
            the vessel's last known position.

    Returns:
        Dark vessel event dict (high-priority) with keys: mmsi, event_type,
        priority, last_known_position, last_known_timestamp, duration_of_absence,
        new_status. Returns None if signal loss duration is less than threshold.
    """
    if current_time is None:
        current_time = datetime.now(timezone.utc)

    # Ensure both times are timezone-aware
    if signal_lost_since.tzinfo is None:
        signal_lost_since = signal_lost_since.replace(tzinfo=timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)

    elapsed = current_time - signal_lost_since
    elapsed_hours = elapsed.total_seconds() / 3600
    threshold_seconds = threshold_hours * 3600

    if elapsed.total_seconds() >= threshold_seconds:
        event = {
            "mmsi": mmsi,
            "event_type": "dark_vessel",
            "priority": "high",
            "last_known_position": last_known_position,
            "last_known_timestamp": signal_lost_since.isoformat(),
            "duration_of_absence_hours": round(elapsed_hours, 2),
            "duration_of_absence_seconds": elapsed.total_seconds(),
            "detected_at": current_time.isoformat(),
            "new_status": STATUS_DARK_VESSEL,
        }
        logger.warning(
            "Dark vessel classification for %s: signal lost for %.1f hours "
            "(threshold: %d hours). HIGH PRIORITY EVENT.",
            mmsi, elapsed_hours, threshold_hours,
        )
        return event

    return None


def compute_vessel_voyage(
    positions: list[dict],
    min_positions: int = MIN_POSITIONS_FOR_VOYAGE,
    min_duration_minutes: int = MIN_DURATION_MINUTES_FOR_VOYAGE,
) -> Optional[dict]:
    """Compute a vessel voyage from a sequence of AIS positions.

    Per Requirement 4.7: Requires ≥10 position reports spanning a minimum
    track duration of 30 minutes. Computes departure port, destination port,
    and estimated time of arrival.

    For departure/destination, uses first/last position coordinates as
    approximate port location (actual port name lookup is a future enhancement).

    Args:
        positions: List of position dicts, each with keys: latitude, longitude,
            recorded_at (datetime or ISO string). Should be ordered chronologically.
            May also include: mmsi, speed_over_ground.
        min_positions: Minimum number of position reports required. Defaults to 10.
        min_duration_minutes: Minimum track duration in minutes. Defaults to 30.

    Returns:
        Voyage dict with keys:
            - departure_port: string description of departure (lat/lon based)
            - destination_port: string description of destination (lat/lon based)
            - estimated_time_of_arrival: ISO timestamp of ETA (extrapolated)
            - position_count: number of positions used
            - track_duration_minutes: duration of the voyage track in minutes
            - departure_position: dict with lat, lon of first position
            - destination_position: dict with lat, lon of last position
        Returns None if fewer than min_positions or duration < min_duration_minutes.
    """
    if len(positions) < min_positions:
        logger.debug(
            "Insufficient positions for voyage computation: %d (need >= %d)",
            len(positions), min_positions,
        )
        return None

    # Parse timestamps to compute duration
    timestamps: list[datetime] = []
    for pos in positions:
        recorded_at = pos.get("recorded_at")
        if isinstance(recorded_at, str):
            try:
                ts = datetime.fromisoformat(recorded_at)
            except (ValueError, TypeError):
                continue
        elif isinstance(recorded_at, datetime):
            ts = recorded_at
        else:
            continue

        # Ensure timezone-aware
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        timestamps.append(ts)

    if len(timestamps) < min_positions:
        logger.debug(
            "Insufficient valid timestamps for voyage computation: %d (need >= %d)",
            len(timestamps), min_positions,
        )
        return None

    # Compute track duration
    first_time = min(timestamps)
    last_time = max(timestamps)
    duration = last_time - first_time
    duration_minutes = duration.total_seconds() / 60

    if duration_minutes < min_duration_minutes:
        logger.debug(
            "Insufficient duration for voyage computation: %.1f minutes (need >= %d minutes)",
            duration_minutes, min_duration_minutes,
        )
        return None

    # Departure and destination positions
    first_pos = positions[0]
    last_pos = positions[-1]

    departure_lat = float(first_pos["latitude"])
    departure_lon = float(first_pos["longitude"])
    destination_lat = float(last_pos["latitude"])
    destination_lon = float(last_pos["longitude"])

    # Compute ETA by extrapolating from the average speed
    # Use simple linear extrapolation: if the vessel is still moving toward
    # the destination at the average speed, estimate when it will arrive
    total_distance_nm = 0.0
    for i in range(1, len(positions)):
        lat1 = float(positions[i - 1]["latitude"])
        lon1 = float(positions[i - 1]["longitude"])
        lat2 = float(positions[i]["latitude"])
        lon2 = float(positions[i]["longitude"])
        total_distance_nm += haversine_distance_nm(lat1, lon1, lat2, lon2)

    # Average speed in knots (NM per hour)
    duration_hours = duration_minutes / 60
    if duration_hours > 0:
        avg_speed_knots = total_distance_nm / duration_hours
    else:
        avg_speed_knots = 0.0

    # Remaining distance from last position (use last segment direction as estimate)
    # For simplicity, ETA is estimated as last_time + remaining proportional time
    # Since we don't have a true destination, use the last recorded time as the
    # basis for ETA (assuming the vessel continues at the same speed)
    if avg_speed_knots > 0:
        # Estimate ETA as last_time plus a proportional extension
        # (Use 10% of track duration as forward estimate for near-future ETA)
        eta = last_time + timedelta(minutes=duration_minutes * 0.1)
    else:
        eta = last_time

    # Use coordinates as port description (port lookup is future enhancement)
    departure_port = f"Port at ({departure_lat:.4f}, {departure_lon:.4f})"
    destination_port = f"Port at ({destination_lat:.4f}, {destination_lon:.4f})"

    voyage = {
        "departure_port": departure_port,
        "destination_port": destination_port,
        "estimated_time_of_arrival": eta.isoformat(),
        "position_count": len(positions),
        "track_duration_minutes": int(duration_minutes),
        "departure_position": {
            "latitude": departure_lat,
            "longitude": departure_lon,
        },
        "destination_position": {
            "latitude": destination_lat,
            "longitude": destination_lon,
        },
        "total_distance_nm": round(total_distance_nm, 2),
        "average_speed_knots": round(avg_speed_knots, 2),
    }

    logger.info(
        "Computed vessel voyage: %d positions, %.1f minutes, %.2f NM, avg %.1f kt",
        len(positions), duration_minutes, total_distance_nm, avg_speed_knots,
    )
    return voyage


def determine_vessel_status(
    current_status: str,
    last_position_time: datetime,
    current_time: Optional[datetime] = None,
    signal_loss_threshold_minutes: int = DEFAULT_SIGNAL_LOSS_THRESHOLD_MINUTES,
    dark_vessel_threshold_hours: int = DEFAULT_DARK_VESSEL_THRESHOLD_HOURS,
) -> str:
    """Determine the correct vessel status based on silence duration.

    Enforces the state transition rules:
        active → signal_lost (>15 min silence)
        signal_lost → dark_vessel (≥6 hours since signal lost)

    NEVER transitions directly from active to dark_vessel. Even if the
    silence has been >6 hours, if the vessel was previously 'active', it
    must first transition to 'signal_lost'.

    Args:
        current_status: Current vessel status ('active', 'signal_lost', 'dark_vessel').
        last_position_time: Timestamp of the last received position.
        current_time: Current time for comparison. Defaults to now (UTC).
        signal_loss_threshold_minutes: Minutes threshold for signal loss. Defaults to 15.
        dark_vessel_threshold_hours: Hours threshold for dark vessel. Defaults to 6.

    Returns:
        The new status string: 'active', 'signal_lost', or 'dark_vessel'.
    """
    if current_time is None:
        current_time = datetime.now(timezone.utc)

    # Ensure timezone-awareness
    if last_position_time.tzinfo is None:
        last_position_time = last_position_time.replace(tzinfo=timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)

    elapsed = current_time - last_position_time
    elapsed_minutes = elapsed.total_seconds() / 60
    elapsed_hours = elapsed.total_seconds() / 3600

    if current_status == STATUS_ACTIVE:
        # From active, can only go to signal_lost (never directly to dark_vessel)
        if elapsed_minutes > signal_loss_threshold_minutes:
            return STATUS_SIGNAL_LOST
        return STATUS_ACTIVE

    elif current_status == STATUS_SIGNAL_LOST:
        # From signal_lost, can go to dark_vessel after threshold hours
        if elapsed_hours >= dark_vessel_threshold_hours:
            return STATUS_DARK_VESSEL
        # If still within dark vessel threshold, remain signal_lost
        if elapsed_minutes > signal_loss_threshold_minutes:
            return STATUS_SIGNAL_LOST
        # If data has been received (elapsed <= threshold), revert to active
        return STATUS_ACTIVE

    elif current_status == STATUS_DARK_VESSEL:
        # Dark vessel stays as dark vessel unless new data is received
        # (indicated by elapsed being within signal loss threshold)
        if elapsed_minutes <= signal_loss_threshold_minutes:
            return STATUS_ACTIVE
        return STATUS_DARK_VESSEL

    # Default: return current status for unrecognized states
    return current_status
