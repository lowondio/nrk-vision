"""False-positive filtering cascade for Stage 4 tracking and verification."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from nrk_vision.core.config import AppConfig
from nrk_vision.core.contracts import AnomalyMap, BBoxXYXY
from nrk_vision.core.enums import CoordSpace, DistanceSector, WeatherMode
from nrk_vision.stage4_tracking.fusion import resolve_weather_profile


@dataclass(frozen=True, slots=True)
class FPFilterParams:
    """Tunable parameters for temporal stability, artifact, and static-heat filters."""

    min_box_area_px: float = 24.0
    min_box_width_px: float = 3.0
    min_box_height_px: float = 6.0
    rain_max_width_px: float = 4.0
    rain_min_aspect_ratio: float = 0.12

    max_vehicle_aspect_ratio: float = 2.2
    vehicle_min_area_px: float = 1200.0
    extreme_aspect_ratio: float = 2.8

    diffuse_min_history: int = 4
    diffuse_area_cv_threshold: float = 0.45
    diffuse_aspect_ratio_threshold: float = 1.35

    oscillation_min_points: int = 6
    oscillation_min_path_px: float = 15.0
    oscillation_min_step_px: float = 2.0
    oscillation_max_net_ratio: float = 0.25
    oscillation_min_reversals: int = 3

    fast_close_speed_px_per_sec: float = 40.0
    fast_close_confirm_multiplier: float = 0.6

    bg_anomaly_threshold: float = 0.50
    bg_anomaly_score_penalty: float = 0.45
    artifact_score_penalty: float = 0.35


@dataclass(frozen=True, slots=True)
class FPAssessment:
    """Outcome of running the Stage 4 false-positive filtering cascade."""

    passed: bool
    score_multiplier: float
    required_confirm_frames: int
    flags: tuple[str, ...]


class FalsePositiveFilter:
    """Evaluates temporal stability, weather/scene artifacts, and static background heat."""

    def __init__(
        self,
        config: AppConfig,
        params: FPFilterParams | None = None,
    ) -> None:
        self._config: AppConfig = config
        self._params: FPFilterParams = params or FPFilterParams()
        self._thermal_width: float = float(config.capture.thermal_width)
        self._thermal_height: float = float(config.capture.thermal_height)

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

    def detect_shape_or_diffuse_artifact(
        self,
        bbox_xyxy: BBoxXYXY,
        area_history: Sequence[float],
        has_rgb_confirmation: bool,
    ) -> str | None:
        """Detect diffuse smoke/fire clouds or atypical wide vehicle silhouettes."""
        if has_rgb_confirmation:
            return None

        x1, y1, x2, y2 = bbox_xyxy
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        area = width * height
        aspect = width / max(height, 1e-6)

        if aspect >= self._params.extreme_aspect_ratio or (
            aspect >= self._params.max_vehicle_aspect_ratio
            and area >= self._params.vehicle_min_area_px
        ):
            return "atypical_aspect_ratio"

        if len(area_history) >= self._params.diffuse_min_history:
            areas = np.asarray(area_history, dtype=np.float64)
            mean_area = float(np.mean(areas))
            if mean_area > 0.0:
                area_cv = float(np.std(areas)) / mean_area
                if (
                    area_cv >= self._params.diffuse_area_cv_threshold
                    and aspect >= self._params.diffuse_aspect_ratio_threshold
                ):
                    return "diffuse_smoke_or_fire"

        return None

    def is_oscillatory_branch(
        self,
        center_history: Sequence[tuple[float, float]],
    ) -> bool:
        """Detect rhythmic wind-driven branch oscillation while preserving stationary targets.

        Compares net displacement against total path length and counts significant
        direction reversals. Truly stationary targets have negligible total path
        length and are never flagged.
        """
        if len(center_history) < self._params.oscillation_min_points:
            return False

        steps: list[tuple[float, float, float]] = []
        total_path = 0.0
        for idx in range(1, len(center_history)):
            dx = center_history[idx][0] - center_history[idx - 1][0]
            dy = center_history[idx][1] - center_history[idx - 1][1]
            length = math.hypot(dx, dy)
            total_path += length
            steps.append((dx, dy, length))

        if total_path < self._params.oscillation_min_path_px:
            return False

        avg_step = total_path / len(steps)
        if avg_step < self._params.oscillation_min_step_px:
            return False

        net_dx = center_history[-1][0] - center_history[0][0]
        net_dy = center_history[-1][1] - center_history[0][1]
        net_displacement = math.hypot(net_dx, net_dy)
        net_ratio = net_displacement / max(total_path, 1e-6)
        if net_ratio > self._params.oscillation_max_net_ratio:
            return False

        reversals = 0
        prev_sig: tuple[float, float] | None = None
        for dx, dy, length in steps:
            if length < self._params.oscillation_min_step_px:
                continue
            if prev_sig is not None:
                dot = prev_sig[0] * dx + prev_sig[1] * dy
                if dot < 0.0:
                    reversals += 1
            prev_sig = (dx, dy)

        return reversals >= self._params.oscillation_min_reversals

    def compute_bg_anomaly_score(
        self,
        bbox_xyxy: BBoxXYXY,
        bg_anomaly_map: AnomalyMap,
    ) -> float:
        """Sample mean static background thermal anomaly inside the target box."""
        if bg_anomaly_map.ndim != 2 or bg_anomaly_map.size == 0:
            return 0.0

        map_h, map_w = bg_anomaly_map.shape
        scale_x = map_w / max(self._thermal_width, 1.0)
        scale_y = map_h / max(self._thermal_height, 1.0)

        x1, y1, x2, y2 = bbox_xyxy
        ix1 = max(0, min(map_w - 1, int(math.floor(x1 * scale_x))))
        iy1 = max(0, min(map_h - 1, int(math.floor(y1 * scale_y))))
        ix2 = max(ix1 + 1, min(map_w, int(math.ceil(x2 * scale_x))))
        iy2 = max(iy1 + 1, min(map_h, int(math.ceil(y2 * scale_y))))

        roi = bg_anomaly_map[iy1:iy2, ix1:ix2]
        if roi.size == 0:
            return 0.0
        return float(np.mean(roi))

    def assess(
        self,
        bbox_xyxy: BBoxXYXY,
        weather_mode: WeatherMode,
        distance_sector: DistanceSector,
        speed_px_per_sec: float,
        center_history: Sequence[tuple[float, float]],
        area_history: Sequence[float],
        has_rgb_confirmation: bool,
        bg_anomaly_map: AnomalyMap | None = None,
        shape_confirmed: bool = False,
        *,
        coord_space: CoordSpace = CoordSpace.THERMAL,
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

        shape_artifact = self.detect_shape_or_diffuse_artifact(
            bbox_xyxy=bbox_xyxy,
            area_history=area_history,
            has_rgb_confirmation=has_rgb_confirmation,
        )
        if shape_artifact is not None:
            passed = False
            score_multiplier *= self._params.artifact_score_penalty
            flags.append(shape_artifact)

        if not has_rgb_confirmation and self.is_oscillatory_branch(center_history):
            passed = False
            score_multiplier *= self._params.artifact_score_penalty
            flags.append("oscillatory_motion")

        if coord_space is CoordSpace.THERMAL and bg_anomaly_map is not None:
            anomaly_val = self.compute_bg_anomaly_score(bbox_xyxy, bg_anomaly_map)
            if anomaly_val >= self._params.bg_anomaly_threshold:
                if has_rgb_confirmation:
                    flags.append("bg_anomaly_rgb_confirmed")
                elif shape_confirmed:
                    flags.append("bg_anomaly_shape_confirmed")
                else:
                    passed = False
                    score_multiplier *= self._params.bg_anomaly_score_penalty
                    flags.append("static_bg_heat")

        return FPAssessment(
            passed=passed,
            score_multiplier=score_multiplier,
            required_confirm_frames=required_n,
            flags=tuple(flags),
        )
