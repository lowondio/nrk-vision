"""Thermal AGC fire-glare clamping and software frame-shake stabilization."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from nrk_vision.core.contracts import FrameArray
from nrk_vision.stage2_preprocess.params import Stage2Params

logger = logging.getLogger(__name__)


def _to_gray_u8(frame: FrameArray) -> FrameArray:
    """Convert an input thermal frame to a 2D uint8 grayscale array."""
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3 and frame.shape[2] == 1:
        return frame[:, :, 0]
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported thermal frame shape: {frame.shape}")


@dataclass(frozen=True, slots=True)
class AGCStabilizeResult:
    """Output of fire-glare AGC clamping and inter-frame shake stabilization."""

    frame: FrameArray
    fire_detected: bool
    agc_clamped: bool
    hot_pixel_ratio: float
    shift_dx: float
    shift_dy: float
    shift_magnitude: float
    stabilized: bool
    record_only: bool


class AGCStabilizer:
    """Protects thermal contrast from open-fire glare and stabilizes wind-induced jitter."""

    def __init__(self, params: Stage2Params | None = None) -> None:
        self._params = params or Stage2Params()
        self._prev_gray_f32: NDArray[np.float32] | None = None
        self._hann_window: NDArray[np.float32] | None = None
        self._hann_shape: tuple[int, int] | None = None

    def reset(self) -> None:
        """Clear previous-frame stabilization state."""
        self._prev_gray_f32 = None

    def _get_hann_window(self, height: int, width: int) -> NDArray[np.float32]:
        shape = (height, width)
        if self._hann_window is None or self._hann_shape != shape:
            self._hann_window = cv2.createHanningWindow((width, height), cv2.CV_32F)
            self._hann_shape = shape
        return self._hann_window

    def _detect_fire_and_clamp(self, gray: FrameArray) -> tuple[FrameArray, bool, bool, float]:
        """Detect saturated open-fire glare and clamp AGC into a fixed contrast range."""
        p = self._params
        total_pixels = max(1, gray.size)
        hot_count = int(np.count_nonzero(gray >= p.fire_pixel_threshold))
        hot_ratio = hot_count / float(total_pixels)
        fire_detected = hot_ratio >= p.fire_area_ratio_threshold

        if not fire_detected:
            return gray, False, False, hot_ratio

        low = float(p.agc_clamp_min)
        high = float(p.agc_clamp_max)
        span = max(1.0, high - low)
        clamped_f = np.clip(gray.astype(np.float32), low, high)
        normalized = np.clip(((clamped_f - low) / span) * 255.0, 0.0, 255.0).astype(np.uint8)
        return normalized, True, True, hot_ratio

    def _estimate_global_shift(self, gray: FrameArray) -> tuple[float, float, float]:
        """Estimate inter-frame global translation ``(dx, dy, magnitude)`` via phaseCorrelate."""
        curr_f32 = gray.astype(np.float32)

        if self._prev_gray_f32 is None or self._prev_gray_f32.shape != curr_f32.shape:
            self._prev_gray_f32 = curr_f32
            return 0.0, 0.0, 0.0

        prev_f32 = self._prev_gray_f32
        self._prev_gray_f32 = curr_f32

        # Flat/degenerate frames carry no texture for reliable phase correlation.
        if float(np.std(prev_f32)) < 1e-3 or float(np.std(curr_f32)) < 1e-3:
            return 0.0, 0.0, 0.0

        h, w = curr_f32.shape
        hann = self._get_hann_window(h, w)
        (dx, dy), response = cv2.phaseCorrelate(prev_f32, curr_f32, window=hann)

        if not (math.isfinite(dx) and math.isfinite(dy)):
            return 0.0, 0.0, 0.0

        magnitude = math.hypot(dx, dy)
        if response < self._params.phase_corr_min_response:
            return 0.0, 0.0, 0.0

        return float(dx), float(dy), float(magnitude)

    def process(
        self,
        thermal_frame: FrameArray,
        *,
        frame_id: int = -1,
        enable_stabilization: bool = True,
    ) -> AGCStabilizeResult:
        """Run fire-glare AGC clamping and inter-frame shake stabilization on a thermal frame."""
        gray = _to_gray_u8(thermal_frame)
        clamped_frame, fire_detected, agc_clamped, hot_ratio = self._detect_fire_and_clamp(gray)
        dx, dy, shift_mag = self._estimate_global_shift(clamped_frame)

        p = self._params
        record_only = shift_mag >= p.critical_shake_px_threshold
        stabilized = False
        output_frame = clamped_frame

        if record_only:
            logger.warning(
                "Critical camera shake detected (%.2f px >= %.2f px): entering record_only mode",
                shift_mag,
                p.critical_shake_px_threshold,
                extra={"frame_id": frame_id},
            )
        elif (
            enable_stabilization
            and shift_mag >= p.stabilization_shift_px_threshold
            and shift_mag <= p.max_stabilization_shift_px
        ):
            warp_matrix = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
            h, w = clamped_frame.shape
            output_frame = cv2.warpAffine(
                clamped_frame,
                warp_matrix,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            stabilized = True

        if fire_detected:
            logger.info(
                "Open-fire glare detected (hot_ratio=%.4f); AGC clamped to [%d, %d]",
                hot_ratio,
                p.agc_clamp_min,
                p.agc_clamp_max,
                extra={"frame_id": frame_id},
            )

        return AGCStabilizeResult(
            frame=output_frame,
            fire_detected=fire_detected,
            agc_clamped=agc_clamped,
            hot_pixel_ratio=hot_ratio,
            shift_dx=dx,
            shift_dy=dy,
            shift_magnitude=shift_mag,
            stabilized=stabilized,
            record_only=record_only,
        )
