"""Flight tracking collector for ADS-B position data ingestion.

Implements ADS-B data collection with configurable aircraft identifiers and
geographic bounding boxes, position validation, and PostgreSQL storage.
Uses httpx for async HTTP fetch of ADS-B position data.

Requirements traced: 3.1, 3.2, 3.3
"""

import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.flight_position import FlightPosition
from app.models.ingested_record import IngestedRecord

logger = logging.getLogger(__name__)

# Constants
MAX_AIRCRAFT_IDS = 500
MAX_BOUNDING_BOXES = 20
MAX_POLL_INTERVAL_SECONDS = 30
DEFAULT_POLL_INTERVAL_SECONDS = 30

# Validation ranges per Requirement 3.2
LAT_MIN = -90.0
LAT_MAX = 90.0
LON_MIN = -180.0
LON_MAX = 180.0
ALT_MIN = 0
ALT_MAX = 60000
HEADING_MIN = 0.0
HEADING_MAX = 360.0
VELOCITY_MIN = 0.0
VELOCITY_MAX = 2000.0

# ICAO24 identifier pattern: exactly 6 hexadecimal characters
_ICAO24_RE = re.compile(r"^[0-9a-fA-F]{6}$")

# ADS-B API base URL (configurable via environment in production)
ADSB_API_BASE_URL = "https://opensky-network.org/api"


def validate_icao24(icao24: str) -> bool:
    """Validate that an ICAO24 identifier is exactly 6 hex characters.

    Args:
        icao24: The ICAO24 identifier to validate.

    Returns:
        True if valid, False otherwise.
    """
    return bool(_ICAO24_RE.match(icao24))


def validate_bounding_box(bbox: dict) -> bool:
    """Validate a geographic bounding box dictionary.

    Expected keys: min_lat, max_lat, min_lon, max_lon
    All values must be numeric and within valid coordinate ranges.

    Args:
        bbox: Dictionary with bounding box coordinates.

    Returns:
        True if valid, False otherwise.
    """
    required_keys = {"min_lat", "max_lat", "min_lon", "max_lon"}
    if not required_keys.issubset(bbox.keys()):
        return False

    try:
        min_lat = float(bbox["min_lat"])
        max_lat = float(bbox["max_lat"])
        min_lon = float(bbox["min_lon"])
        max_lon = float(bbox["max_lon"])
    except (TypeError, ValueError):
        return False

    # Validate ranges
    if not (LAT_MIN <= min_lat <= LAT_MAX and LAT_MIN <= max_lat <= LAT_MAX):
        return False
    if not (LON_MIN <= min_lon <= LON_MAX and LON_MIN <= max_lon <= LON_MAX):
        return False
    # min must be <= max
    if min_lat > max_lat or min_lon > max_lon:
        return False

    return True


def validate_position(position: dict) -> tuple[bool, Optional[str]]:
    """Validate a position data dictionary against acceptable ranges.

    Validates:
    - icao24: exactly 6 hex characters
    - latitude: [-90, 90]
    - longitude: [-180, 180]
    - altitude_feet: [0, 60000] (if present)
    - heading: [0, 360] (if present)
    - velocity_knots: [0, 2000] (if present)

    Args:
        position: Dictionary with position data fields.

    Returns:
        Tuple of (is_valid, error_reason). error_reason is None if valid.
    """
    # Validate ICAO24 (required)
    icao24 = position.get("icao24")
    if not icao24 or not isinstance(icao24, str):
        return False, "Missing or invalid icao24"
    if not validate_icao24(icao24):
        return False, f"Invalid icao24 format: {icao24!r} (must be 6 hex chars)"

    # Validate latitude (required)
    lat = position.get("latitude")
    if lat is None:
        return False, "Missing latitude"
    try:
        lat = float(lat)
    except (TypeError, ValueError):
        return False, f"Invalid latitude value: {position.get('latitude')!r}"
    if not (LAT_MIN <= lat <= LAT_MAX):
        return False, f"Latitude {lat} out of range [{LAT_MIN}, {LAT_MAX}]"

    # Validate longitude (required)
    lon = position.get("longitude")
    if lon is None:
        return False, "Missing longitude"
    try:
        lon = float(lon)
    except (TypeError, ValueError):
        return False, f"Invalid longitude value: {position.get('longitude')!r}"
    if not (LON_MIN <= lon <= LON_MAX):
        return False, f"Longitude {lon} out of range [{LON_MIN}, {LON_MAX}]"

    # Validate altitude (optional)
    alt = position.get("altitude_feet")
    if alt is not None:
        try:
            alt = int(alt)
        except (TypeError, ValueError):
            return False, f"Invalid altitude_feet value: {position.get('altitude_feet')!r}"
        if not (ALT_MIN <= alt <= ALT_MAX):
            return False, f"Altitude {alt} out of range [{ALT_MIN}, {ALT_MAX}]"

    # Validate heading (optional)
    heading = position.get("heading")
    if heading is not None:
        try:
            heading = float(heading)
        except (TypeError, ValueError):
            return False, f"Invalid heading value: {position.get('heading')!r}"
        if not (HEADING_MIN <= heading <= HEADING_MAX):
            return False, f"Heading {heading} out of range [{HEADING_MIN}, {HEADING_MAX}]"

    # Validate velocity (optional)
    velocity = position.get("velocity_knots")
    if velocity is not None:
        try:
            velocity = float(velocity)
        except (TypeError, ValueError):
            return False, f"Invalid velocity_knots value: {position.get('velocity_knots')!r}"
        if not (VELOCITY_MIN <= velocity <= VELOCITY_MAX):
            return False, f"Velocity {velocity} out of range [{VELOCITY_MIN}, {VELOCITY_MAX}]"

    return True, None


class FlightTracker:
    """Collects ADS-B flight position data for configured aircraft and areas.

    Polls an ADS-B data source at configurable intervals (up to 30 seconds),
    validates received position data against allowed ranges, discards invalid
    positions with logging, and stores valid positions in PostgreSQL.

    Supports monitoring up to 500 aircraft identifiers (ICAO24 hex codes) and
    up to 20 geographic bounding boxes simultaneously.

    Attributes:
        aircraft_ids: List of ICAO24 aircraft identifiers to track.
        bounding_boxes: List of geographic bounding box dictionaries.
        poll_interval_seconds: Interval between polls in seconds (1–30, default 30).

    Example:
        tracker = FlightTracker(
            aircraft_ids=["a1b2c3", "d4e5f6"],
            bounding_boxes=[{"min_lat": 40.0, "max_lat": 50.0, "min_lon": -5.0, "max_lon": 5.0}],
            poll_interval_seconds=30,
        )
        positions = await tracker.collect()
        async with get_db() as db:
            record_ids = await tracker.store(positions, db)
    """

    def __init__(
        self,
        aircraft_ids: list[str],
        bounding_boxes: list[dict],
        poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
    ):
        """Initialize the FlightTracker.

        Args:
            aircraft_ids: List of ICAO24 aircraft identifiers (6 hex chars each).
                Maximum 500 identifiers per configuration.
            bounding_boxes: List of geographic bounding box dictionaries.
                Each must contain: min_lat, max_lat, min_lon, max_lon.
                Maximum 20 bounding boxes per configuration.
            poll_interval_seconds: Polling interval in seconds.
                Must be between 1 and 30 (inclusive). Defaults to 30.

        Raises:
            ValueError: If aircraft_ids exceeds 500, bounding_boxes exceeds 20,
                poll_interval_seconds is out of range, or any identifier/box is invalid.
        """
        # Validate aircraft_ids count
        if len(aircraft_ids) > MAX_AIRCRAFT_IDS:
            raise ValueError(
                f"Maximum {MAX_AIRCRAFT_IDS} aircraft identifiers allowed, "
                f"got {len(aircraft_ids)}"
            )

        # Validate each ICAO24 identifier
        invalid_ids = [aid for aid in aircraft_ids if not validate_icao24(aid)]
        if invalid_ids:
            raise ValueError(
                f"Invalid ICAO24 identifiers (must be 6 hex chars): {invalid_ids[:5]}"
                + (f" ... and {len(invalid_ids) - 5} more" if len(invalid_ids) > 5 else "")
            )
        self.aircraft_ids = [aid.lower() for aid in aircraft_ids]

        # Validate bounding_boxes count
        if len(bounding_boxes) > MAX_BOUNDING_BOXES:
            raise ValueError(
                f"Maximum {MAX_BOUNDING_BOXES} bounding boxes allowed, "
                f"got {len(bounding_boxes)}"
            )

        # Validate each bounding box
        for i, bbox in enumerate(bounding_boxes):
            if not validate_bounding_box(bbox):
                raise ValueError(
                    f"Invalid bounding box at index {i}: {bbox}. "
                    f"Must contain min_lat, max_lat, min_lon, max_lon with valid ranges."
                )
        self.bounding_boxes = bounding_boxes

        # Validate poll interval
        if not isinstance(poll_interval_seconds, int):
            raise ValueError(
                "poll_interval_seconds must be an integer, "
                f"got {type(poll_interval_seconds).__name__}"
            )
        if poll_interval_seconds < 1:
            raise ValueError(
                f"poll_interval_seconds must be >= 1, got {poll_interval_seconds}"
            )
        if poll_interval_seconds > MAX_POLL_INTERVAL_SECONDS:
            raise ValueError(
                f"poll_interval_seconds must be <= {MAX_POLL_INTERVAL_SECONDS}, "
                f"got {poll_interval_seconds}"
            )
        self.poll_interval_seconds = poll_interval_seconds

        logger.info(
            "FlightTracker initialized: %d aircraft IDs, %d bounding boxes, "
            "poll_interval=%ds",
            len(self.aircraft_ids),
            len(self.bounding_boxes),
            self.poll_interval_seconds,
        )

    async def fetch_positions(self) -> list[dict]:
        """Fetch raw ADS-B position data from the data source.

        Makes HTTP requests to the ADS-B API for each configured aircraft
        identifier and bounding box. This method is separated from collect()
        to allow easy mocking in tests.

        Returns:
            List of raw position dictionaries from the ADS-B source.

        Raises:
            httpx.HTTPStatusError: If the API returns a non-2xx response.
            httpx.TimeoutException: If the request times out.
            httpx.RequestError: If a connection error occurs.
        """
        positions: list[dict] = []

        async with httpx.AsyncClient(timeout=30.0) as client:
            # Fetch positions for tracked aircraft IDs
            if self.aircraft_ids:
                try:
                    # Batch request for aircraft identifiers
                    icao24_param = ",".join(self.aircraft_ids)
                    response = await client.get(
                        f"{ADSB_API_BASE_URL}/states/all",
                        params={"icao24": icao24_param},
                        headers={"User-Agent": "SentinelFusion/1.0 FlightTracker"},
                    )
                    response.raise_for_status()
                    data = response.json()
                    positions.extend(self._parse_api_response(data))
                except Exception as e:
                    logger.error(
                        "Error fetching positions for aircraft IDs: %s", str(e)
                    )
                    raise

            # Fetch positions for each bounding box
            for bbox in self.bounding_boxes:
                try:
                    response = await client.get(
                        f"{ADSB_API_BASE_URL}/states/all",
                        params={
                            "lamin": bbox["min_lat"],
                            "lamax": bbox["max_lat"],
                            "lomin": bbox["min_lon"],
                            "lomax": bbox["max_lon"],
                        },
                        headers={"User-Agent": "SentinelFusion/1.0 FlightTracker"},
                    )
                    response.raise_for_status()
                    data = response.json()
                    positions.extend(self._parse_api_response(data))
                except Exception as e:
                    logger.error(
                        "Error fetching positions for bounding box %s: %s",
                        bbox,
                        str(e),
                    )
                    raise

        return positions

    def _parse_api_response(self, data: dict[str, Any]) -> list[dict]:
        """Parse the ADS-B API response into position dictionaries.

        Converts the raw API response format into normalized position
        dictionaries with standard field names.

        Args:
            data: Raw JSON response from the ADS-B API.

        Returns:
            List of position dictionaries with standardized field names.
        """
        positions: list[dict] = []

        states = data.get("states", [])
        if not states:
            return positions

        time_val = data.get("time", int(datetime.now(timezone.utc).timestamp()))

        for state in states:
            if not state or len(state) < 8:
                continue

            position = {
                "icao24": state[0] if state[0] else None,
                "callsign": state[1].strip() if state[1] else None,
                "longitude": state[5],
                "latitude": state[6],
                "altitude_feet": (
                    int(state[7] * 3.28084) if state[7] is not None else None
                ),  # Convert meters to feet
                "heading": state[10] if len(state) > 10 else None,
                "velocity_knots": (
                    float(state[9] * 1.94384) if len(state) > 9 and state[9] is not None else None
                ),  # Convert m/s to knots
                "recorded_at": datetime.fromtimestamp(time_val, tz=timezone.utc).isoformat(),
            }
            positions.append(position)

        return positions

    async def collect(self) -> list[dict]:
        """Fetch ADS-B position data and return validated positions.

        Calls fetch_positions() to get raw data from the API, then validates
        each position. Valid positions are returned; invalid positions are
        discarded with detailed logging per Requirement 3.3.

        Returns:
            List of validated position dictionaries ready for storage.
        """
        logger.info(
            "Collecting flight positions: %d aircraft IDs, %d bounding boxes",
            len(self.aircraft_ids),
            len(self.bounding_boxes),
        )

        # Fetch raw positions from the data source
        raw_positions = await self.fetch_positions()

        # Validate and filter positions
        valid_positions: list[dict] = []
        invalid_count = 0

        for position in raw_positions:
            is_valid, error_reason = validate_position(position)
            if is_valid:
                valid_positions.append(position)
            else:
                invalid_count += 1
                logger.warning(
                    "Discarding invalid flight position: icao24=%s, reason=%s, data=%s",
                    position.get("icao24", "unknown"),
                    error_reason,
                    {k: v for k, v in position.items() if k != "raw_content"},
                )

        if invalid_count > 0:
            logger.info(
                "Position validation: %d valid, %d invalid (discarded)",
                len(valid_positions),
                invalid_count,
            )

        logger.info(
            "Collected %d valid flight positions", len(valid_positions)
        )
        return valid_positions

    async def store(
        self, positions: list[dict], db: AsyncSession
    ) -> list[str]:
        """Store validated flight positions in PostgreSQL.

        Creates an IngestedRecord as the parent record for the batch,
        then stores each valid position in the flight_positions table
        with a reference to the parent record.

        Args:
            positions: List of validated position dictionaries.
            db: Async SQLAlchemy database session.

        Returns:
            List of position_id strings for successfully stored positions.
        """
        if not positions:
            return []

        stored_ids: list[str] = []

        # Create a parent ingested record for this batch
        batch_record_id = uuid.uuid4()
        batch_record = IngestedRecord(
            record_id=batch_record_id,
            source_type="flight",
            source_identifier="adsb_tracker",
            title=f"ADS-B position batch ({len(positions)} positions)",
            raw_content={
                "aircraft_ids_count": len(self.aircraft_ids),
                "bounding_boxes_count": len(self.bounding_boxes),
                "position_count": len(positions),
            },
            ingested_at=datetime.now(timezone.utc),
            processing_status="completed",
        )
        db.add(batch_record)

        # Store each valid position
        for position in positions:
            try:
                # Parse recorded_at timestamp
                recorded_at_raw = position.get("recorded_at")
                if isinstance(recorded_at_raw, str):
                    recorded_at = datetime.fromisoformat(recorded_at_raw)
                elif isinstance(recorded_at_raw, datetime):
                    recorded_at = recorded_at_raw
                else:
                    recorded_at = datetime.now(timezone.utc)

                position_id = uuid.uuid4()
                flight_position = FlightPosition(
                    position_id=position_id,
                    record_id=batch_record_id,
                    callsign=position.get("callsign"),
                    icao24=position["icao24"].lower(),
                    latitude=float(position["latitude"]),
                    longitude=float(position["longitude"]),
                    altitude_feet=(
                        int(position["altitude_feet"])
                        if position.get("altitude_feet") is not None
                        else None
                    ),
                    heading=(
                        float(position["heading"])
                        if position.get("heading") is not None
                        else None
                    ),
                    velocity_knots=(
                        float(position["velocity_knots"])
                        if position.get("velocity_knots") is not None
                        else None
                    ),
                    signal_lost=False,
                    recorded_at=recorded_at,
                )
                db.add(flight_position)
                stored_ids.append(str(position_id))

            except Exception as e:
                logger.error(
                    "Failed to store flight position for icao24=%s: %s",
                    position.get("icao24", "unknown"),
                    str(e),
                )
                continue

        # Commit all positions in a single transaction
        if stored_ids:
            await db.commit()
            logger.info(
                "Stored %d flight positions in batch %s",
                len(stored_ids),
                batch_record_id,
            )

        return stored_ids
