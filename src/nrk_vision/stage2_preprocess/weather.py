"""Automatic 6-mode weather & optics classifier with transition hysteresis."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nrk_vision.core.contracts import FrameArray
from nrk_vision.core.enums import WeatherMode
from nrk_vision.stage2_preprocess.params import Stage2Params

logger = logging.getLogger(__name__)


def _to_gray_u8(frame: FrameArray) -> FrameArray:
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3 and frame.shape[2] == 1:
        return frame[:, :, 0]
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported frame shape: {frame.shape}")


@dataclass(frozen=True, slots=True)
class WeatherMetrics:
    """Per-frame image and optional environmental sensor statistics."""

    thermal_contrast_std: float
    thermal_dynamic_range: float
    sharpness_laplacian: float
    small_moving_noise_ratio: float
    static_spot_ratio: float
    global_shift_px: float
    rgb_edge_density: float | None = None
    rgb_contrast_std: float | None = None
    ambient_temp_c: float | None = None
    humidity_pct: float | None = None


class WeatherClassifier:
    """Classifies the current scene into one of six WeatherMode states with hysteresis."""

    def __init__(
        self,
        params: Stage2Params | None = None,
        initial_mode: WeatherMode = WeatherMode.NORMAL,
    ) -> None:
        self._params = params or Stage2Params()
        self._enabled: bool = self._params.weather_classification_enabled
        self._forced_mode: WeatherMode | None = self._params.weather_forced_mode
        self._enabled_modes: set[WeatherMode] = {
            mode
            for mode in self._params.weather_enabled_modes
            if mode is not WeatherMode.NORMAL
        }
        if self._forced_mode is not None:
            self._current_mode: WeatherMode = self._forced_mode
        else:
            self._current_mode = (
                initial_mode if self.is_mode_enabled(initial_mode) else WeatherMode.NORMAL
            )
        self._candidate_mode: WeatherMode | None = None
        self._candidate_streak: int = 0

        self._prev_thermal: FrameArray | None = None
        self._static_spot_counts: NDArray[np.int32] | None = None
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    @property
    def current_mode(self) -> WeatherMode:
        """Return the currently active smoothed WeatherMode."""
        return self._current_mode

    @property
    def enabled(self) -> bool:
        """Return True when automatic weather classification is enabled."""
        return self._enabled

    @property
    def forced_mode(self) -> WeatherMode | None:
        """Return the active manual operator override WeatherMode, or None if automatic."""
        return self._forced_mode

    @property
    def enabled_modes(self) -> frozenset[WeatherMode]:
        """Return the set of currently enabled non-NORMAL weather modes."""
        return frozenset(self._enabled_modes)

    def is_mode_enabled(self, mode: WeatherMode) -> bool:
        """Return True if the given WeatherMode is currently allowed to activate."""
        if mode is WeatherMode.NORMAL:
            return True
        return self._enabled and mode in self._enabled_modes

    def set_forced_mode(self, mode: WeatherMode | None) -> None:
        """Force a specific WeatherMode manually (operator override), or None for auto."""
        self._forced_mode = mode
        if mode is not None:
            self._current_mode = mode
            self._candidate_mode = None
            self._candidate_streak = 0
            self._prev_thermal = None
            self._static_spot_counts = None
        else:
            self.reset(WeatherMode.NORMAL)

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable weather classification globally at runtime."""
        self._enabled = bool(enabled)
        if not self._enabled:
            self.reset(WeatherMode.NORMAL)

    def set_mode_enabled(self, mode: WeatherMode, enabled: bool) -> None:
        """Enable or disable classification for a single WeatherMode at runtime."""
        if mode is WeatherMode.NORMAL:
            if not enabled:
                raise ValueError("WeatherMode.NORMAL cannot be disabled.")
            return

        if enabled:
            self._enabled_modes.add(mode)
            return

        self._enabled_modes.discard(mode)
        if self._current_mode is mode:
            self._current_mode = WeatherMode.NORMAL
            self._candidate_mode = None
            self._candidate_streak = 0
        elif self._candidate_mode is mode:
            self._candidate_mode = None
            self._candidate_streak = 0

        if (
            WeatherMode.PRECIPITATION not in self._enabled_modes
            and WeatherMode.DIRTY_LENS not in self._enabled_modes
        ):
            self._prev_thermal = None
            self._static_spot_counts = None

    def reset(self, mode: WeatherMode = WeatherMode.NORMAL) -> None:
        """Reset temporal history and hysteresis counters."""
        if self._forced_mode is not None:
            self._current_mode = self._forced_mode
        else:
            self._current_mode = mode if self.is_mode_enabled(mode) else WeatherMode.NORMAL
        self._candidate_mode = None
        self._candidate_streak = 0
        self._prev_thermal = None
        self._static_spot_counts = None

    def _compute_rgb_stats(self, rgb_frame: FrameArray | None) -> tuple[float | None, float | None]:
        if rgb_frame is None:
            return None, None
        gray_rgb = _to_gray_u8(rgb_frame)
        # Downscale large 4K RGB frames for fast edge/contrast estimation.
        h, w = gray_rgb.shape
        if w > 640:
            scale = 640.0 / float(w)
            new_h = max(1, int(round(h * scale)))
            gray_rgb = cv2.resize(gray_rgb, (640, new_h), interpolation=cv2.INTER_AREA)

        rgb_std = float(np.std(gray_rgb))
        edges = cv2.Canny(gray_rgb, 50, 150)
        edge_density = float(np.count_nonzero(edges)) / float(max(1, edges.size))
        return edge_density, rgb_std

    def _compute_temporal_stats(
        self,
        gray: FrameArray,
        *,
        compute_precip: bool = True,
        compute_dirty: bool = True,
    ) -> tuple[float, float]:
        """Compute small high-frequency moving noise ratio and static lens-spot ratio."""
        p = self._params
        if self._prev_thermal is None or self._prev_thermal.shape != gray.shape:
            self._prev_thermal = gray.copy()
            self._static_spot_counts = (
                np.zeros(gray.shape, dtype=np.int32) if compute_dirty else None
            )
            return 0.0, 0.0

        diff = cv2.absdiff(gray, self._prev_thermal)
        self._prev_thermal = gray.copy()

        small_moving_noise_ratio = 0.0
        if compute_precip:
            # Isolate fine transient dots/streaks (rain/snow) that vanish under 3x3 opening.
            opened = cv2.morphologyEx(diff, cv2.MORPH_OPEN, self._morph_kernel)
            fine_motion = cv2.subtract(diff, opened)
            fine_noise_pixels = int(
                np.count_nonzero(fine_motion >= p.precip_high_freq_diff_threshold)
            )
            small_moving_noise_ratio = fine_noise_pixels / float(max(1, gray.size))

        static_spot_ratio = 0.0
        if compute_dirty:
            # Track persistent dark static spots on the optics across frames.
            if (
                self._static_spot_counts is None
                or self._static_spot_counts.shape != gray.shape
            ):
                self._static_spot_counts = np.zeros(gray.shape, dtype=np.int32)
            is_static_dark = (gray <= p.dirty_lens_spot_dark_threshold) & (
                diff <= p.dirty_lens_spot_diff_max
            )
            self._static_spot_counts = np.where(is_static_dark, self._static_spot_counts + 1, 0)
            persistent_spots = int(
                np.count_nonzero(self._static_spot_counts >= p.dirty_lens_static_spot_frames)
            )
            static_spot_ratio = persistent_spots / float(max(1, gray.size))

        return small_moving_noise_ratio, static_spot_ratio

    @staticmethod
    def _extract_optional_float(
        metadata: dict[str, Any] | None,
        keys: tuple[str, ...],
    ) -> float | None:
        if not metadata:
            return None
        for key in keys:
            val = metadata.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
        return None

    def _select_raw_mode(self, metrics: WeatherMetrics) -> WeatherMode:
        p = self._params

        # 1. Strong wind / camera shake takes priority so stabilization/safety triggers first.
        if (
            self.is_mode_enabled(WeatherMode.HIGH_WIND)
            and metrics.global_shift_px >= p.high_wind_shift_px_min
        ):
            return WeatherMode.HIGH_WIND

        # 2. Dirty / obstructed / smeared lens (persistent static spots or defocused high-contrast).
        if self.is_mode_enabled(WeatherMode.DIRTY_LENS):
            if metrics.static_spot_ratio >= p.dirty_lens_static_spot_ratio_min:
                return WeatherMode.DIRTY_LENS
            if (
                metrics.thermal_contrast_std > p.heat_thermal_std_max
                and metrics.sharpness_laplacian <= p.dirty_lens_laplacian_max
            ):
                return WeatherMode.DIRTY_LENS

        # 3. Precipitation (fine moving noise speckles/streaks across frames).
        if (
            self.is_mode_enabled(WeatherMode.PRECIPITATION)
            and metrics.small_moving_noise_ratio >= p.precip_noise_ratio_min
        ):
            return WeatherMode.PRECIPITATION

        # 4. Low visibility (fog, smoke, haze): poor RGB edges/contrast or high humidity + haze.
        if self.is_mode_enabled(WeatherMode.LOW_VISIBILITY):
            rgb_low_vis = (
                metrics.rgb_edge_density is not None
                and metrics.rgb_contrast_std is not None
                and metrics.rgb_edge_density <= p.low_vis_rgb_edge_density_max
                and metrics.rgb_contrast_std <= p.low_vis_contrast_max
            )
            humid_low_vis = (
                metrics.humidity_pct is not None
                and metrics.humidity_pct >= p.low_vis_humidity_pct_min
                and metrics.thermal_contrast_std <= p.low_vis_contrast_max
                and (
                    metrics.rgb_edge_density is None
                    or metrics.rgb_edge_density <= p.low_vis_rgb_edge_density_max
                )
            )
            if rgb_low_vis or humid_low_vis:
                return WeatherMode.LOW_VISIBILITY

        # 5. Heat (narrow thermal dynamic range / low thermal contrast, or high ambient temp).
        if self.is_mode_enabled(WeatherMode.HEAT):
            narrow_thermal = (
                metrics.thermal_contrast_std <= p.heat_thermal_std_max
                and metrics.thermal_dynamic_range <= p.heat_thermal_range_max
            )
            hot_ambient = (
                metrics.ambient_temp_c is not None
                and metrics.ambient_temp_c >= p.heat_ambient_temp_c_min
                and metrics.thermal_contrast_std <= p.low_vis_contrast_max
            )
            if narrow_thermal or hot_ambient:
                return WeatherMode.HEAT

        return WeatherMode.NORMAL

    def _apply_hysteresis(self, raw_mode: WeatherMode, frame_id: int) -> WeatherMode:
        required = max(1, self._params.weather_hysteresis_frames)
        if raw_mode == self._current_mode:
            self._candidate_mode = None
            self._candidate_streak = 0
            return self._current_mode

        if raw_mode == self._candidate_mode:
            self._candidate_streak += 1
        else:
            self._candidate_mode = raw_mode
            self._candidate_streak = 1

        if self._candidate_streak >= required:
            prev_mode = self._current_mode
            self._current_mode = raw_mode
            self._candidate_mode = None
            self._candidate_streak = 0
            logger.info(
                "WeatherMode transitioned: %s -> %s",
                prev_mode.value,
                self._current_mode.value,
                extra={"frame_id": frame_id},
            )

        return self._current_mode

    def classify(
        self,
        thermal_frame: FrameArray,
        *,
        rgb_frame: FrameArray | None = None,
        global_shift_px: float = 0.0,
        metadata: dict[str, Any] | None = None,
        frame_id: int = -1,
    ) -> tuple[WeatherMode, WeatherMetrics]:
        """Extract frame/sensor statistics, classify WeatherMode, and apply hysteresis."""
        if self._forced_mode is not None:
            self._current_mode = self._forced_mode
            self._candidate_mode = None
            self._candidate_streak = 0
            empty_metrics = WeatherMetrics(
                thermal_contrast_std=0.0,
                thermal_dynamic_range=0.0,
                sharpness_laplacian=0.0,
                small_moving_noise_ratio=0.0,
                static_spot_ratio=0.0,
                global_shift_px=float(global_shift_px),
            )
            return self._forced_mode, empty_metrics

        if not self._enabled or not self._enabled_modes:
            self._current_mode = WeatherMode.NORMAL
            self._candidate_mode = None
            self._candidate_streak = 0
            empty_metrics = WeatherMetrics(
                thermal_contrast_std=0.0,
                thermal_dynamic_range=0.0,
                sharpness_laplacian=0.0,
                small_moving_noise_ratio=0.0,
                static_spot_ratio=0.0,
                global_shift_px=float(global_shift_px),
            )
            return WeatherMode.NORMAL, empty_metrics

        need_dirty = WeatherMode.DIRTY_LENS in self._enabled_modes
        need_precip = WeatherMode.PRECIPITATION in self._enabled_modes
        need_low_vis = WeatherMode.LOW_VISIBILITY in self._enabled_modes
        need_heat = WeatherMode.HEAT in self._enabled_modes
        need_thermal_std = need_dirty or need_low_vis or need_heat
        need_temporal = need_precip or need_dirty

        thermal_std = 0.0
        thermal_range = 0.0
        laplacian_var = 0.0
        small_noise_ratio = 0.0
        static_spot_ratio = 0.0

        if need_thermal_std or need_temporal:
            gray = _to_gray_u8(thermal_frame)
            if need_thermal_std:
                thermal_std = float(np.std(gray))
            if need_heat:
                p2, p98 = np.percentile(gray, [2.0, 98.0])
                thermal_range = float(p98 - p2)
            if need_dirty:
                laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if need_temporal:
                small_noise_ratio, static_spot_ratio = self._compute_temporal_stats(
                    gray,
                    compute_precip=need_precip,
                    compute_dirty=need_dirty,
                )

        rgb_edge_density: float | None = None
        rgb_contrast_std: float | None = None
        if need_low_vis:
            rgb_edge_density, rgb_contrast_std = self._compute_rgb_stats(rgb_frame)

        ambient_temp_c = (
            self._extract_optional_float(metadata, ("ambient_temp_c", "temperature_c", "temp_c"))
            if need_heat
            else None
        )
        humidity_pct = (
            self._extract_optional_float(metadata, ("humidity_pct", "humidity"))
            if need_low_vis
            else None
        )

        metrics = WeatherMetrics(
            thermal_contrast_std=thermal_std,
            thermal_dynamic_range=thermal_range,
            sharpness_laplacian=laplacian_var,
            small_moving_noise_ratio=small_noise_ratio,
            static_spot_ratio=static_spot_ratio,
            global_shift_px=float(global_shift_px),
            rgb_edge_density=rgb_edge_density,
            rgb_contrast_std=rgb_contrast_std,
            ambient_temp_c=ambient_temp_c,
            humidity_pct=humidity_pct,
        )

        raw_mode = self._select_raw_mode(metrics)
        smoothed_mode = self._apply_hysteresis(raw_mode, frame_id=frame_id)
        return smoothed_mode, metrics
