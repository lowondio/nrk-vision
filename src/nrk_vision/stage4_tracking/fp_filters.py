"""False-positive filtering cascade for Stage 4 tracking and verification."""

from __future__ import annotations

import math
from dataclasses import dataclass

from nrk_vision.core.config import AppConfig
from nrk_vision.core.contracts import BBoxXYXY
from nrk_vision.core.enums import DistanceSector, WeatherMode
from nrk_vision.stage4_tracking.fusion import resolve_weather_profile


@dataclass(frozen=True, slots=True)
class FPFilterParams:
    """Tunable parameters for temporal stability and precipitation filters."""

    min_box_area_px: float = 24.0
    min_box_width_px: float = 3.0
    min_box_height_px: float = 6.0
    rain_max_width_px: float = 4.0
    rain_min_aspect_ratio: float = 0.12

    fast_close_speed_px_per_sec: float = 40.0
    fast_close_confirm_multiplier: float = 0.6

    artifact_score_penalty: float = 0.35


@dataclass(frozen=True, slots=True)
class FPAssessment:
    """Outcome of running the Stage 4 false-positive filtering cascade."""

    passed: bool
    score_multiplier: float
    required_confirm_frames: int
    flags: tuple[str, ...]


class FalsePositiveFilter:
    """Evaluates temporal stability and precipitation artifacts."""

    def __init__(
        self,
        config: AppConfig,
        params: FPFilterParams | None = None,
    ) -> None:
        self._config: AppConfig = config
        self._params: FPFilterParams = params or FPFilterParams()

    def required_confirm_frames(
        self,
        weather_mode: WeatherMode,
        distance_sector: DistanceSector,
        speed_px_per_sec: float,
    ) -> int:
        """Compute required stable frames N for CANDIDATE -> TRACKING transition.

        Extends confirmation window under adverse weather (PRECIPITATION, LOW_VISIBILITY,
        HIGH_WIND, DIRTY_LENS) and shortens it for fast close targets.
        """
        base_n = float(self._config.tracking.confirm_frames_n)
        profile = resolve_weather_profile(self._config, weather_mode)
        multiplier = profile.confirm_frames_multiplier

        if (
            distance_sector == DistanceSector.CLOSE
            and speed_px_per_sec >= self._params.fast_close_speed_px_per_sec
        ):
            multiplier *= self._params.fast_close_confirm_multiplier

        return max(1, int(math.ceil(base_n * multiplier)))

    def is_precipitation_artifact(
        self,
        bbox_xyxy: BBoxXYXY,
        weather_mode: WeatherMode,
    ) -> bool:
        """Detect tiny snow flecks or thin rain streaks."""
        x1, y1, x2, y2 = bbox_xyxy
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        area = width * height

        if (
            width < self._params.min_box_width_px
            or height < self._params.min_box_height_px
            or area < self._params.min_box_area_px
        ):
            return True

        aspect = width / max(height, 1e-6)
        if (
            width <= self._params.rain_max_width_px
            and aspect < self._params.rain_min_aspect_ratio
        ):
            return True

        return (
            weather_mode == WeatherMode.PRECIPITATION
            and area < self._params.min_box_area_px * 1.5
            and height < float(self._config.tracking.medium_height_px) * 0.5
        )

    def assess(
        self,
        bbox_xyxy: BBoxXYXY,
        weather_mode: WeatherMode,
        distance_sector: DistanceSector,
        speed_px_per_sec: float,
        *,
        required_confirm_override: int | None = None,
    ) -> FPAssessment:
        """Run full FP filtering cascade for a tracked target."""
        required_n = (
            max(1, required_confirm_override)
            if required_confirm_override is not None
            else self.required_confirm_frames(
                weather_mode=weather_mode,
                distance_sector=distance_sector,
                speed_px_per_sec=speed_px_per_sec,
            )
        )

        passed = True
        score_multiplier = 1.0
        flags: list[str] = []

        if self.is_precipitation_artifact(bbox_xyxy, weather_mode):
            passed = False
            score_multiplier *= self._params.artifact_score_penalty
            flags.append("precipitation_artifact")

        return FPAssessment(
            passed=passed,
            score_multiplier=score_multiplier,
            required_confirm_frames=required_n,
            flags=tuple(flags),
        )
