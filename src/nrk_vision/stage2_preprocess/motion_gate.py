"""MOG2 energy-saving motion gate with selective freeze, hull masking, and forced wakeup."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from nrk_vision.core.config import PreprocessConfig
from nrk_vision.core.contracts import AnomalyMap, FrameArray, TrackFeedback
from nrk_vision.stage2_preprocess.params import Stage2Params

logger = logging.getLogger(__name__)


def _to_gray_u8(frame: FrameArray) -> FrameArray:
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3 and frame.shape[2] == 1:
        return frame[:, :, 0]
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported thermal frame shape: {frame.shape}")


@dataclass(frozen=True, slots=True)
class MotionGateResult:
    """Decision and diagnostic outputs of the Stage 2 MOG2 energy-saving gate."""

    motion_triggered: bool
    forced_wakeup: bool
    motion_area_px: int
    fg_mask: FrameArray
    bg_anomaly_map: AnomalyMap
    masked_frame: FrameArray
    active_track_hold: bool = False


class MotionGate:
    """Energy-saving MOG2 gate with NRK hull masking, selective freeze, and mono_ts wakeup."""

    def __init__(
        self,
        config: PreprocessConfig,
        params: Stage2Params | None = None,
        static_mask: NDArray[np.bool_] | FrameArray | None = None,
    ) -> None:
        self._config = config
        self._params = params or Stage2Params()
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=config.mog2_history,
            varThreshold=config.mog2_var_threshold,
            detectShadows=self._params.mog2_detect_shadows,
        )
        self._explicit_static_mask: NDArray[np.bool_] | None = (
            np.asarray(static_mask, dtype=bool) if static_mask is not None else None
        )
        self._cached_mask_shape: tuple[int, int] | None = None
        self._cached_bool_mask: NDArray[np.bool_] | None = None
        self._cached_soft_mask: NDArray[np.float32] | None = None

        self._initialized = False
        self._last_wakeup_ts: float | None = None
        self._bg_anomaly_map: AnomalyMap | None = None

    @property
    def bg_anomaly_map(self) -> AnomalyMap | None:
        """Latest persistent background heat anomaly map (float32 in [0, 1])."""
        return self._bg_anomaly_map.copy() if self._bg_anomaly_map is not None else None

    def set_static_mask(self, static_mask: NDArray[np.bool_] | FrameArray | None) -> None:
        """Replace the NRK hull/static exclusion mask (True/nonzero = masked region)."""
        self._explicit_static_mask = (
            np.asarray(static_mask, dtype=bool) if static_mask is not None else None
        )
        self._cached_mask_shape = None
        self._cached_bool_mask = None
        self._cached_soft_mask = None

    def reset(self) -> None:
        """Reset MOG2 background model, anomaly map, and wakeup timer."""
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=self._config.mog2_history,
            varThreshold=self._config.mog2_var_threshold,
            detectShadows=self._params.mog2_detect_shadows,
        )
        self._initialized = False
        self._last_wakeup_ts = None
        self._bg_anomaly_map = None

    def _get_static_masks(
        self, height: int, width: int
    ) -> tuple[NDArray[np.bool_] | None, NDArray[np.float32] | None]:
        shape = (height, width)
        if self._cached_mask_shape == shape:
            return self._cached_bool_mask, self._cached_soft_mask

        mask_bool = np.zeros(shape, dtype=bool)
        has_mask = False

        if self._explicit_static_mask is not None:
            if self._explicit_static_mask.shape != shape:
                resized = cv2.resize(
                    self._explicit_static_mask.astype(np.uint8),
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )
                mask_bool |= resized > 0
            else:
                mask_bool |= self._explicit_static_mask
            has_mask = True

        if self._params.static_mask_polygons:
            poly_canvas = np.zeros(shape, dtype=np.uint8)
            for polygon in self._params.static_mask_polygons:
                pts = np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)
                if len(pts) >= 3:
                    cv2.fillPoly(poly_canvas, [pts], 255)
            mask_bool |= poly_canvas > 0
            has_mask = True

        self._cached_mask_shape = shape
        if not has_mask:
            self._cached_bool_mask = None
            self._cached_soft_mask = None
            return None, None

        # Feathered mask prevents creating artificial high-contrast borders around the NRK hull.
        soft = cv2.GaussianBlur(mask_bool.astype(np.float32), (9, 9), 2.0)
        soft = np.maximum(soft, mask_bool.astype(np.float32))
        self._cached_bool_mask = mask_bool
        self._cached_soft_mask = np.clip(soft, 0.0, 1.0)
        return self._cached_bool_mask, self._cached_soft_mask

    def _apply_static_mask(self, gray: FrameArray) -> tuple[FrameArray, NDArray[np.bool_] | None]:
        h, w = gray.shape
        bool_mask, soft_mask = self._get_static_masks(h, w)
        if bool_mask is None or soft_mask is None:
            return gray, None

        unmasked = gray[~bool_mask]
        neutral_val = float(np.median(unmasked)) if unmasked.size > 0 else 128.0
        blended = gray.astype(np.float32) * (1.0 - soft_mask) + neutral_val * soft_mask
        return np.clip(blended, 0.0, 255.0).astype(np.uint8), bool_mask

    def _build_freeze_mask(
        self,
        shape: tuple[int, int],
        feedback: TrackFeedback | None,
    ) -> NDArray[np.bool_] | None:
        if feedback is None or not feedback.active_boxes_xyxy:
            return None

        h, w = shape
        dilate = self._params.mog2_freeze_dilate_px
        freeze_mask = np.zeros((h, w), dtype=bool)
        for x1, y1, x2, y2 in feedback.active_boxes_xyxy:
            ix1 = max(0, min(w, int(np.floor(x1)) - dilate))
            iy1 = max(0, min(h, int(np.floor(y1)) - dilate))
            ix2 = max(0, min(w, int(np.ceil(x2)) + dilate))
            iy2 = max(0, min(h, int(np.ceil(y2)) + dilate))
            if ix2 > ix1 and iy2 > iy1:
                freeze_mask[iy1:iy2, ix1:ix2] = True

        return freeze_mask if np.any(freeze_mask) else None

    def _update_bg_anomaly_map(
        self,
        frame: FrameArray,
        bg_image: FrameArray | None,
        freeze_mask: NDArray[np.bool_] | None,
        static_bool_mask: NDArray[np.bool_] | None,
    ) -> AnomalyMap:
        p = self._params
        source = bg_image if bg_image is not None and bg_image.shape == frame.shape else frame
        hot_thresh = float(p.bg_anomaly_hot_threshold)
        denom = max(1.0, 255.0 - hot_thresh)
        hot_now = np.clip((source.astype(np.float32) - hot_thresh) / denom, 0.0, 1.0)

        if static_bool_mask is not None:
            hot_now[static_bool_mask] = 0.0

        if self._bg_anomaly_map is None or self._bg_anomaly_map.shape != frame.shape:
            self._bg_anomaly_map = hot_now.astype(np.float32)
            return self._bg_anomaly_map.copy()

        alpha = float(p.bg_anomaly_alpha)
        updated = (1.0 - alpha) * self._bg_anomaly_map + alpha * hot_now
        if freeze_mask is not None:
            # Never bake active tracked targets into the persistent background heat map.
            updated = np.where(freeze_mask, self._bg_anomaly_map, updated)
        if static_bool_mask is not None:
            updated[static_bool_mask] = 0.0

        self._bg_anomaly_map = updated.astype(np.float32)
        return self._bg_anomaly_map.copy()

    def update(
        self,
        thermal_frame: FrameArray,
        mono_ts: float,
        feedback: TrackFeedback | None = None,
        *,
        frame_id: int = -1,
    ) -> MotionGateResult:
        """Evaluate MOG2 motion gate with selective freeze and mono_ts forced wakeup."""
        gray = _to_gray_u8(thermal_frame)
        masked_frame, static_bool_mask = self._apply_static_mask(gray)
        freeze_mask = self._build_freeze_mask(masked_frame.shape, feedback)
        lr = self._params.mog2_learning_rate

        if not self._initialized:
            # First frame seeds the MOG2 background model without false full-frame motion.
            self._mog2.apply(masked_frame, learningRate=1.0)
            self._initialized = True
            self._last_wakeup_ts = mono_ts
            fg_mask = np.zeros(masked_frame.shape, dtype=np.uint8)
            bg_img = self._mog2.getBackgroundImage()
            anomaly_map = self._update_bg_anomaly_map(
                masked_frame, bg_img, freeze_mask, static_bool_mask
            )
            return MotionGateResult(
                motion_triggered=False,
                forced_wakeup=False,
                motion_area_px=0,
                fg_mask=fg_mask,
                bg_anomaly_map=anomaly_map,
                masked_frame=masked_frame,
            )

        # Pass 1: evaluate foreground mask with learningRate=0 (no background corruption).
        raw_fg = self._mog2.apply(masked_frame, learningRate=0.0)
        fg_mask = np.where(raw_fg >= 200, np.uint8(255), np.uint8(0))
        if static_bool_mask is not None:
            fg_mask[static_bool_mask] = 0

        # Pass 2: update MOG2 background everywhere EXCEPT inside selective-freeze boxes.
        bg_img = self._mog2.getBackgroundImage()
        if freeze_mask is not None and bg_img is not None and bg_img.shape == masked_frame.shape:
            update_frame = np.where(freeze_mask, bg_img, masked_frame)
            self._mog2.apply(update_frame, learningRate=lr)
        elif freeze_mask is None:
            self._mog2.apply(masked_frame, learningRate=lr)
        # If freeze_mask is set but bg_img is somehow unavailable, skip updating entirely.

        bg_img_after = self._mog2.getBackgroundImage()
        anomaly_map = self._update_bg_anomaly_map(
            masked_frame, bg_img_after, freeze_mask, static_bool_mask
        )

        motion_area_px = int(np.count_nonzero(fg_mask))
        motion_detected = motion_area_px >= self._config.mog2_min_motion_area_px
        has_active_tracks = bool(feedback is not None and feedback.active_boxes_xyxy)
        active_track_hold = (not motion_detected) and has_active_tracks

        if self._last_wakeup_ts is None:
            self._last_wakeup_ts = mono_ts

        elapsed_sec = mono_ts - self._last_wakeup_ts
        forced_wakeup = (
            (not motion_detected)
            and (not active_track_hold)
            and (elapsed_sec >= self._config.forced_wakeup_sec - 1e-9)
        )
        motion_triggered = motion_detected or active_track_hold or forced_wakeup

        if motion_triggered:
            self._last_wakeup_ts = mono_ts
            if forced_wakeup:
                logger.debug(
                    "Forced wakeup triggered after %.3f s (threshold=%.3f s)",
                    elapsed_sec,
                    self._config.forced_wakeup_sec,
                    extra={"frame_id": frame_id},
                )
            elif active_track_hold:
                logger.debug(
                    "Gate held open by active thermal track(s) without MOG2 motion (tracks=%d)",
                    len(feedback.active_boxes_xyxy) if feedback is not None else 0,
                    extra={"frame_id": frame_id},
                )

        return MotionGateResult(
            motion_triggered=motion_triggered,
            forced_wakeup=forced_wakeup,
            motion_area_px=motion_area_px,
            fg_mask=fg_mask,
            bg_anomaly_map=anomaly_map,
            masked_frame=masked_frame,
            active_track_hold=active_track_hold,
        )
