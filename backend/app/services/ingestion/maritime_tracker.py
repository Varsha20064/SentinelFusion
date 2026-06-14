"""Maritime tracking collector for AIS position data ingestion.

Implements AIS data collection with configurable vessel MMSI numbers and
geographic bounding boxes, position validation, and PostgreSQL storage.
Uses httpx for async HTTP fetch of AIS position data.

Requirements traced: 4.1, 4.2, 4.3
"""

import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.ingested_record import IngestedRecord
from app.models.vessel_position import VesselPosition

logger = logging.getLogger(__name__)

# Constants
MAX_MMSI_NUMBERS = 10000
MAX_BOUNDING_BOXES = 100
MAX_POLL_INTERVAL_SECONDS = 60
DEFAULT_POLL_INTERVAL_SECONDS = 60

# Validation ranges per Requirement 4.2
LAT_MIN = -90.0
LAT_MAX = 90.0
LON_MIN = -180.0
LON_MAX = 180.0
SPEED_MIN = 0.0
SPEED_MAX = 102.2
COURSE_MIN = 0.0
COURSE_MAX = 359.9
HEADING_MIN = 0
HEADING_MAX = 359

# MMSI pattern: 1-9 digit numeric string
_MMSI_RE = re.compile(r"^\d{1,9}$")

# AIS API base URL (configurable via environment in production)
AIS_API_BASE_URL = "https://ais-api.example.com/api"


def validate_mmsi(mmsi: str) -> bool:
    """Validate that an MMSI number is a numeric string of 1-9 digits.

    Args:
        mmsi: The MMSI number to validate.

    Returns:
        True if valid, False otherwise.
    """
    if not isinstance(mmsi, str):
        return False
    return bool(_MMSI_RE.match(mmsi))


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
    """Validate a vessel position data dictionary against acceptable ranges.

    Validates:
    - mmsi: numeric string, 1-9 digits (required)
    - latitude: [-90, 90] (required)
    - longitude: [-180, 180] (required)
    - speed_over_ground: [0, 102.2] (optional)
    - course_over_ground: [0, 359.9] (optional)
    - heading: [0, 359] (optional)

    Missing optional fields (imo_number, vessel_name, speed_over_ground,
    course_over_ground, heading) are acceptable per Requirement 4.3.

    Args:
        position: Dictionary with position data fields.

    Returns:
        Tuple of (is_valid, error_reason). error_reason is None if valid.
    """
    # Validate MMSI (required)
    mmsi = position.get("mmsi")
    if not mmsi or not isinstance(mmsi, str):
        return False, "Missing or invalid mmsi"
    if not validate_mmsi(mmsi):
        return False, f"Invalid MMSI format: {mmsi!r} (must be 1-9 digit numeric string)"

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

    # Validate speed_over_ground (optional)
    speed = position.get("speed_over_ground")
    if speed is not None:
        try:
            speed = float(speed)
        except (TypeError, ValueError):
            return False, f"Invalid speed_over_ground value: {position.get('speed_over_ground')!r}"
        if not (SPEED_MIN <= speed <= SPEED_MAX):
            return False, f"Speed {speed} out of range [{SPEED_MIN}, {SPEED_MAX}]"

    # Validate course_over_ground (optional)
    course = position.get("course_over_ground")
    if course is not None:
        try:
            course = float(course)
        except (TypeError, ValueError):
            return (
                False,
                f"Invalid course_over_ground value: {position.get('course_over_ground')!r}",
            )
        if not (COURSE_MIN <= course <= COURSE_MAX):
            return False, f"Course {course} out of range [{COURSE_MIN}, {COURSE_MAX}]"

    # Validate heading (optional)
    heading = position.get("heading")
    if heading is not None:
        try:
            heading = int(heading)
        except (TypeError, ValueError):
            return False, f"Invalid heading value: {position.get('heading')!r}"
        if not (HEADING_MIN <= heading <= HEADING_MAX):
            return False, f"Heading {heading} out of range [{HEADING_MIN}, {HEADING_MAX}]"

    return True, None


class MaritimeTracker:
    """Collects AIS vessel position data for configured vessels and areas.

    Polls an AIS data source at configurable intervals (up to 60 seconds),
    validates received position data against allowed ranges, discards invalid
    positions with logging, and stores valid positions in PostgreSQL.

    Supports monitoring up to 10,000 vessel MMSI numbers and up to 100
    geographic bounding boxes simultaneously.

    Attributes:
        vessel_mmsis: List of MMSI numbers to track.
        bounding_boxes: List of geographic bounding box dictionaries.
        poll_interval_seconds: Interval between polls in seconds (1-60, default 60).

    Example:
        tracker = MaritimeTracker(
            vessel_mmsis=["123456789", "987654321"],
            bounding_boxes=[{"min_lat": 40.0, "max_lat": 50.0, "min_lon": -5.0, "max_lon": 5.0}],
            poll_interval_seconds=60,
        )
        positions = await tracker.collect()
        async with get_db() as db:
            record_ids = await tracker.store(positions, db)
    """

    def __init__(
        self,
        vessel_mmsis: list[str],
        bounding_boxes: list[dict],
        poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
    ):
        """Initialize the MaritimeTracker.

        Args:
            vessel_mmsis: List of MMSI numbers to track (numeric strings, 1-9 digits).
                Maximum 10,000 MMSI numbers per configuration.
            bounding_boxes: List of geographic bounding box dictionaries.
                Each must contain: min_lat, max_lat, min_lon, max_lon.
                Maximum 100 bounding boxes per configuration.
            poll_interval_seconds: Polling interval in seconds.
                Must be between 1 and 60 (inclusive). Defaults to 60.

        Raises:
            ValueError: If vessel_mmsis exceeds 10,000, bounding_boxes exceeds 100,
                poll_interval_seconds is out of range, or any MMSI/box is invalid.
        """
        # Validate vessel_mmsis count
        if len(vessel_mmsis) > MAX_MMSI_NUMBERS:
            raise ValueError(
                f"Maximum {MAX_MMSI_NUMBERS} MMSI numbers allowed, "
                f"got {len(vessel_mmsis)}"
            )

        # Validate each MMSI number
        invalid_mmsis = [m for m in vessel_mmsis if not validate_mmsi(m)]
        if invalid_mmsis:
            raise ValueError(
                f"Invalid MMSI numbers (must be 1-9 digit numeric strings): "
                f"{invalid_mmsis[:5]}"
                + (f" ... and {len(invalid_mmsis) - 5} more" if len(invalid_mmsis) > 5 else "")
            )
        self.vessel_mmsis = vessel_mmsis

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
            "MaritimeTracker initialized: %d MMSI numbers, %d bounding boxes, "
            "poll_interval=%ds",
            len(self.vessel_mmsis),
            len(self.bounding_boxes),
            self.poll_interval_seconds,
        )

    async def fetch_positions(self) -> list[dict]:
        """Fetch raw AIS position data from the data source.

        Makes HTTP requests to the AIS API for each configured vessel MMSI
        and bounding box. This method is separated from collect() to allow
        easy mocking in tests.

        Returns:
            List of raw position dictionaries from the AIS source.

        Raises:
            httpx.HTTPStatusError: If the API returns a non-2xx response.
            httpx.TimeoutException: If the request times out.
            httpx.RequestError: If a connection error occurs.
        """
        positions: list[dict] = []

        async with httpx.AsyncClient(timeout=30.0) as client:
            # Fetch positions for tracked vessel MMSIs
            if self.vessel_mmsis:
                try:
                    # Batch request for MMSI numbers
                    mmsi_param = ",".join(self.vessel_mmsis)
                    response = await client.get(
                        f"{AIS_API_BASE_URL}/positions",
                        params={"mmsi": mmsi_param},
                        headers={"User-Agent": "SentinelFusion/1.0 MaritimeTracker"},
                    )
                    response.raise_for_status()
                    data = response.json()
                    positions.extend(self._parse_api_response(data))
                except Exception as e:
                    logger.error(
                        "Error fetching positions for vessel MMSIs: %s", str(e)
                    )
                    raise

            # Fetch positions for each bounding box
            for bbox in self.bounding_boxes:
                try:
                    response = await client.get(
                        f"{AIS_API_BASE_URL}/positions",
                        params={
                            "min_lat": bbox["min_lat"],
                            "max_lat": bbox["max_lat"],
                            "min_lon": bbox["min_lon"],
                            "max_lon": bbox["max_lon"],
                        },
                        headers={"User-Agent": "SentinelFusion/1.0 MaritimeTracker"},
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
        """Parse the AIS API response into position dictionaries.

        Converts the raw API response format into normalized position
        dictionaries with standard field names.

        Args:
            data: Raw JSON response from the AIS API.

        Returns:
            List of position dictionaries with standardized field names.
        """
        positions: list[dict] = []

        vessels = data.get("vessels", [])
        if not vessels:
            return positions

        for vessel in vessels:
            if not vessel or not isinstance(vessel, dict):
                continue

            position = {
                "mmsi": str(vessel.get("mmsi", "")) if vessel.get("mmsi") is not None else None,
                "imo_number": str(vessel.get("imo")) if vessel.get("imo") is not None else None,
                "vessel_name": vessel.get("name") or None,
                "latitude": vessel.get("lat"),
                "longitude": vessel.get("lon"),
                "speed_over_ground": (
                    vessel.get("speed") if vessel.get("speed") is not None else None
                ),
                "course_over_ground": (
                    vessel.get("course") if vessel.get("course") is not None else None
                ),
                "heading": (
                    vessel.get("heading") if vessel.get("heading") is not None else None
                ),
                "recorded_at": vessel.get("timestamp") or datetime.now(timezone.utc).isoformat(),
            }
            positions.append(position)

        return positions

    async def collect(self) -> list[dict]:
        """Fetch AIS position data and return validated positions.

        Calls fetch_positions() to get raw data from the API, then validates
        each position. Valid positions are returned; invalid positions are
        discarded with detailed logging per Requirement 4.2/4.3.

        Missing optional fields (IMO, name, speed, course, heading) are
        preserved as None/null per Requirement 4.3.

        Returns:
            List of validated position dictionaries ready for storage.
        """
        logger.info(
            "Collecting vessel positions: %d MMSI numbers, %d bounding boxes",
            len(self.vessel_mmsis),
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
                    "Discarding invalid vessel position: mmsi=%s, reason=%s, data=%s",
                    position.get("mmsi", "unknown"),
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
            "Collected %d valid vessel positions", len(valid_positions)
        )
        return valid_positions

    async def store(
        self, positions: list[dict], db: AsyncSession
    ) -> list[str]:
        """Store validated vessel positions in PostgreSQL.

        Creates an IngestedRecord as the parent record for the batch,
        then stores each valid position in the vessel_positions table
        with a reference to the parent record.

        Stores vessel_status='active' by default. Missing optional fields
        (imo_number, vessel_name, speed_over_ground, course_over_ground,
        heading) are stored as null per Requirement 4.3.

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
            source_type="maritime",
            source_identifier="ais_tracker",
            title=f"AIS position batch ({len(positions)} positions)",
            raw_content={
                "vessel_mmsis_count": len(self.vessel_mmsis),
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
                vessel_position = VesselPosition(
                    position_id=position_id,
                    record_id=batch_record_id,
                    mmsi=position["mmsi"],
                    imo_number=position.get("imo_number"),
                    vessel_name=position.get("vessel_name"),
                    latitude=float(position["latitude"]),
                    longitude=float(position["longitude"]),
                    speed_over_ground=(
                        float(position["speed_over_ground"])
                        if position.get("speed_over_ground") is not None
                        else None
                    ),
                    course_over_ground=(
                        float(position["course_over_ground"])
                        if position.get("course_over_ground") is not None
                        else None
                    ),
                    heading=(
                        int(position["heading"])
                        if position.get("heading") is not None
                        else None
                    ),
                    vessel_status="active",
                    recorded_at=recorded_at,
                )
                db.add(vessel_position)
                stored_ids.append(str(position_id))

            except Exception as e:
                logger.error(
                    "Failed to store vessel position for mmsi=%s: %s",
                    position.get("mmsi", "unknown"),
                    str(e),
                )
                continue

        # Commit all positions in a single transaction
        if stored_ids:
            await db.commit()
            logger.info(
                "Stored %d vessel positions in batch %s",
                len(stored_ids),
                batch_record_id,
            )

        return stored_ids
