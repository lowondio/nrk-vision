"""Stage 1 Day/Twilight/Night controller driven by RTC/GPS wall_ts with brightness hook."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

from nrk_vision.core.config import IlluminationConfig
from nrk_vision.core.contracts import FrameArray
from nrk_vision.core.enums import DaylightPhase

logger = logging.getLogger(__name__)


@runtime_checkable
class IlluminationHookProtocol(Protocol):
    """Reserved hook for future frame-based brightness/noise illumination refinement."""

    def evaluate(
        self,
        wall_ts: float,
        rgb_frame: FrameArray | None = None,
        *,
        base_phase: DaylightPhase,
        metadata: Mapping[str, Any] | None = None,
    ) -> DaylightPhase | None:
        """Return a refined DaylightPhase or None to retain the RTC/GPS base phase."""
        ...


@dataclass(frozen=True, slots=True)
class DaylightDecision:
    """Result of evaluating the Stage 1 illumination controller for one frame."""

    phase: DaylightPhase
    rgb_should_sleep: bool
    solar_elevation_deg: float | None = None
    source: str = "rtc_schedule"


def compute_solar_elevation_deg(
    wall_ts: float,
    latitude_deg: float,
    longitude_deg: float,
) -> float:
    """Compute approximate solar elevation angle in degrees using NOAA/Spencer equations.

    Uses ``wall_ts`` (UTC POSIX timestamp from hardware RTC/GPS) deterministically
    without external dependencies.
    """
    dt = datetime.fromtimestamp(wall_ts, tz=timezone.utc)
    day_of_year = dt.timetuple().tm_yday
    utc_hour = dt.hour + dt.minute / 60.0 + (dt.second + dt.microsecond * 1e-6) / 3600.0

    # Fractional year in radians.
    gamma = (2.0 * math.pi / 365.0) * (day_of_year - 1 + (utc_hour - 12.0) / 24.0)

    # Equation of time (minutes) and solar declination (radians).
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.001480 * math.sin(3.0 * gamma)
    )

    # True solar time in minutes and hour angle in degrees.
    utc_minutes = utc_hour * 60.0
    true_solar_time = (utc_minutes + eqtime + 4.0 * longitude_deg) % 1440.0
    hour_angle_deg = true_solar_time / 4.0 - 180.0
    hour_angle_rad = math.radians(hour_angle_deg)
    lat_rad = math.radians(latitude_deg)

    cos_zenith = (
        math.sin(lat_rad) * math.sin(decl)
        + math.cos(lat_rad) * math.cos(decl) * math.cos(hour_angle_rad)
    )
    cos_zenith = max(-1.0, min(1.0, cos_zenith))
    zenith_deg = math.degrees(math.acos(cos_zenith))
    return 90.0 - zenith_deg


def _in_circular_interval(hour: float, start: float, end: float) -> bool:
    """Check whether ``hour`` in [0, 24) falls in circular interval [start, end] mod 24."""
    s = start % 24.0
    e = end % 24.0
    if s <= e:
        return s <= hour <= e
    return hour >= s or hour <= e


class DaylightController:
    """Controls Day/Twilight/Night phase and automatic night-time RGB sleep."""

    def __init__(
        self,
        config: IlluminationConfig | None = None,
        *,
        brightness_hook: IlluminationHookProtocol | None = None,
    ) -> None:
        self._config = config or IlluminationConfig()
        self._brightness_hook = brightness_hook
        self._last_phase: DaylightPhase | None = None

    @property
    def config(self) -> IlluminationConfig:
        """Bound IlluminationConfig."""
        return self._config

    @property
    def last_phase(self) -> DaylightPhase | None:
        """Most recently evaluated DaylightPhase."""
        return self._last_phase

    def _resolve_coordinates(
        self,
        metadata: Mapping[str, Any] | None,
    ) -> tuple[float, float] | None:
        lat: float | None = None
        lon: float | None = None
        if metadata is not None:
            raw_lat = metadata.get("gps_lat", metadata.get("latitude_deg"))
            raw_lon = metadata.get("gps_lon", metadata.get("longitude_deg"))
            if (
                isinstance(raw_lat, (int, float))
                and not isinstance(raw_lat, bool)
                and isinstance(raw_lon, (int, float))
                and not isinstance(raw_lon, bool)
            ):
                lat = float(raw_lat)
                lon = float(raw_lon)

        if lat is None or lon is None:
            lat = self._config.latitude_deg
            lon = self._config.longitude_deg

        if lat is None or lon is None:
            return None
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return None
        return lat, lon

    def _classify_rtc_schedule(self, wall_ts: float) -> DaylightPhase:
        cfg = self._config
        shifted_ts = wall_ts + cfg.utc_offset_hours * 3600.0
        dt = datetime.fromtimestamp(shifted_ts, tz=timezone.utc)
        hour = dt.hour + dt.minute / 60.0 + (dt.second + dt.microsecond * 1e-6) / 3600.0

        if cfg.day_start_hour <= hour <= cfg.day_end_hour:
            return DaylightPhase.DAY

        margin = cfg.twilight_margin_hours
        if margin > 0.0:
            dawn_start = cfg.day_start_hour - margin
            dusk_end = cfg.day_end_hour + margin
            if _in_circular_interval(hour, dawn_start, cfg.day_start_hour):
                return DaylightPhase.TWILIGHT
            if _in_circular_interval(hour, cfg.day_end_hour, dusk_end):
                return DaylightPhase.TWILIGHT

        return DaylightPhase.NIGHT

    def _classify_astronomical(
        self,
        wall_ts: float,
        latitude_deg: float,
        longitude_deg: float,
    ) -> tuple[DaylightPhase, float]:
        elev = compute_solar_elevation_deg(wall_ts, latitude_deg, longitude_deg)
        if elev >= self._config.day_sun_elevation_deg:
            return DaylightPhase.DAY, elev
        if elev >= self._config.twilight_sun_elevation_deg:
            return DaylightPhase.TWILIGHT, elev
        return DaylightPhase.NIGHT, elev

    def evaluate(
        self,
        wall_ts: float,
        *,
        metadata: Mapping[str, Any] | None = None,
        rgb_frame: FrameArray | None = None,
        frame_id: int | None = None,
    ) -> DaylightDecision:
        """Evaluate DaylightPhase and whether RGB stream should sleep."""
        if not self._config.enabled:
            self._last_phase = DaylightPhase.DAY
            return DaylightDecision(
                phase=DaylightPhase.DAY,
                rgb_should_sleep=False,
                solar_elevation_deg=None,
                source="disabled",
            )

        coords = self._resolve_coordinates(metadata)
        solar_elev: float | None = None
        use_astro = (
            self._config.mode in ("astronomical", "auto")
            and coords is not None
        )
        if use_astro and coords is not None:
            phase, solar_elev = self._classify_astronomical(wall_ts, coords[0], coords[1])
            source = "astronomical"
        else:
            phase = self._classify_rtc_schedule(wall_ts)
            source = "rtc_schedule"

        if self._config.brightness_hook_enabled and self._brightness_hook is not None:
            refined = self._brightness_hook.evaluate(
                wall_ts,
                rgb_frame,
                base_phase=phase,
                metadata=metadata,
            )
            if refined is not None:
                phase = refined
                source = f"{source}+brightness_hook"

        rgb_should_sleep = (
            phase == DaylightPhase.NIGHT and self._config.sleep_rgb_at_night
        )

        if self._last_phase is not None and phase != self._last_phase:
            logger.info(
                "Daylight phase transition %s -> %s (rgb_sleep=%s, source=%s)",
                self._last_phase.value,
                phase.value,
                rgb_should_sleep,
                source,
                extra={"frame_id": frame_id},
            )
        self._last_phase = phase

        return DaylightDecision(
            phase=phase,
            rgb_should_sleep=rgb_should_sleep,
            solar_elevation_deg=solar_elev,
            source=source,
        )
