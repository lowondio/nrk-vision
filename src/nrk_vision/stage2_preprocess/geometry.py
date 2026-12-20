"""Thermal-to-RGB calibration, inverse projection, static FOV zone mask, and ROI cropping."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray

from nrk_vision.core.config import CaptureConfig, PreprocessConfig, RgbPipelineConfig
from nrk_vision.core.contracts import BBoxXYXY, FrameArray
from nrk_vision.core.enums import DetectionZone
from nrk_vision.stage2_preprocess.params import Stage2Params
from nrk_vision.stage2_preprocess.rgb_tiler import RgbTile, crop_native_square_window

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CameraCalibration:
    """Intrinsic, distortion, homography, and inter-sensor offset parameters."""

    k_th: NDArray[np.float64]
    d_th: NDArray[np.float64]
    k_rgb: NDArray[np.float64]
    d_rgb: NDArray[np.float64]
    homography: NDArray[np.float64]
    rgb_width: int = 3840
    rgb_height: int = 2160
    delta_offset_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.k_th.shape != (3, 3):
            raise ValueError(f"k_th must have shape (3, 3), got {self.k_th.shape}.")
        if self.k_rgb.shape != (3, 3):
            raise ValueError(f"k_rgb must have shape (3, 3), got {self.k_rgb.shape}.")
        if self.homography.shape != (3, 3):
            raise ValueError(f"homography must have shape (3, 3), got {self.homography.shape}.")
        if self.rgb_width <= 0 or self.rgb_height <= 0:
            raise ValueError(
                f"RGB dimensions must be positive, got ({self.rgb_width}, {self.rgb_height})."
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraCalibration:
        """Construct calibration parameters from a parsed dictionary."""
        k_th = np.asarray(data["K_th"], dtype=np.float64).reshape(3, 3)
        d_th = np.asarray(data.get("D_th", [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float64).ravel()
        k_rgb = np.asarray(data["K_rgb"], dtype=np.float64).reshape(3, 3)
        d_rgb = np.asarray(data.get("D_rgb", [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float64).ravel()
        homography = np.asarray(data["H"], dtype=np.float64).reshape(3, 3)
        return cls(
            k_th=k_th,
            d_th=d_th,
            k_rgb=k_rgb,
            d_rgb=d_rgb,
            homography=homography,
            rgb_width=int(data.get("rgb_width", 3840)),
            rgb_height=int(data.get("rgb_height", 2160)),
            delta_offset_ms=float(data.get("delta_offset_ms", 0.0)),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> CameraCalibration:
        """Load calibration matrices and offset from a YAML file."""
        cal_path = Path(path)
        if not cal_path.is_file():
            raise FileNotFoundError(f"Calibration file not found: {cal_path}")
        with cal_path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        if not isinstance(raw, dict):
            raise ValueError(f"Calibration YAML must be a mapping: {cal_path}")
        return cls.from_dict(raw)


@dataclass(frozen=True, slots=True)
class ROIProjectionResult:
    """Outcome of projecting a thermal bounding box into 4K RGB coordinates."""

    bbox_xyxy: BBoxXYXY
    was_clipped: bool
    is_valid: bool


class GeometryProjector:
    """Projects boxes between thermal (640x512) and 4K RGB and classifies FOV zones."""

    def __init__(
        self,
        config: PreprocessConfig,
        calibration: CameraCalibration | None = None,
        params: Stage2Params | None = None,
        *,
        capture_config: CaptureConfig | None = None,
        rgb_config: RgbPipelineConfig | None = None,
    ) -> None:
        self._config = config
        self._params = params or Stage2Params()
        self._capture_config = capture_config or CaptureConfig()
        self._rgb_config = rgb_config or RgbPipelineConfig()
        self._calibration = calibration
        self._k_rgb_inv: NDArray[np.float64] | None = None
        self._k_th_inv: NDArray[np.float64] | None = None
        self._h_inv: NDArray[np.float64] | None = None
        self._zone_mask_cache: dict[tuple[int, int], NDArray[np.uint8]] = {}

        if self._calibration is None and self._params.calibration_path is not None:
            self._calibration = CameraCalibration.from_yaml(self._params.calibration_path)

        if self._calibration is not None:
            self._k_rgb_inv = np.linalg.inv(self._calibration.k_rgb)
            self._k_th_inv = np.linalg.inv(self._calibration.k_th)
            self._h_inv = np.linalg.inv(self._calibration.homography)

    @property
    def is_ready(self) -> bool:
        """Return True when calibration matrices are loaded and ready for exact projection."""
        return (
            self._calibration is not None
            and self._k_rgb_inv is not None
            and self._h_inv is not None
        )

    @property
    def calibration(self) -> CameraCalibration | None:
        """Return the loaded calibration bundle, if any."""
        return self._calibration

    @property
    def effective_offset_ms(self) -> float:
        """Combined inter-sensor offset in milliseconds (config + calibration)."""
        cal_offset = self._calibration.delta_offset_ms if self._calibration is not None else 0.0
        return self._config.sensor_offset_ms + cal_offset

    def _pinhole_scales(
        self,
        rgb_shape: tuple[int, int],
        thermal_shape: tuple[int, int] | None = None,
    ) -> tuple[float, float, float, float, float, float]:
        """Compute pinhole optical centers and focal ratios for uncalibrated FOV fallback."""
        rgb_h, rgb_w = rgb_shape
        if thermal_shape is not None:
            th_h, th_w = thermal_shape
        else:
            th_w = self._capture_config.thermal_width
            th_h = self._capture_config.thermal_height

        th_fov_h = math.radians(self._capture_config.thermal_fov_h_deg * 0.5)
        th_fov_v = math.radians(self._capture_config.thermal_fov_v_deg * 0.5)
        rgb_fov_h = math.radians(self._capture_config.rgb_fov_h_deg * 0.5)

        f_th_x = (0.5 * th_w) / max(math.tan(th_fov_h), 1e-6)
        f_th_y = (0.5 * th_h) / max(math.tan(th_fov_v), 1e-6)
        f_rgb_x = (0.5 * rgb_w) / max(math.tan(rgb_fov_h), 1e-6)
        f_rgb_y = f_rgb_x

        scale_x = f_rgb_x / max(f_th_x, 1e-6)
        scale_y = f_rgb_y / max(f_th_y, 1e-6)
        return (
            0.5 * th_w,
            0.5 * th_h,
            0.5 * rgb_w,
            0.5 * rgb_h,
            scale_x,
            scale_y,
        )

    def _pinhole_forward_points(
        self,
        points_th_xy: NDArray[np.float64],
        rgb_shape: tuple[int, int],
        thermal_shape: tuple[int, int] | None = None,
    ) -> NDArray[np.float64]:
        cx_th, cy_th, cx_rgb, cy_rgb, sx, sy = self._pinhole_scales(rgb_shape, thermal_shape)
        out = np.empty_like(points_th_xy, dtype=np.float64)
        out[:, 0] = cx_rgb + (points_th_xy[:, 0] - cx_th) * sx
        out[:, 1] = cy_rgb + (points_th_xy[:, 1] - cy_th) * sy
        return out

    def _pinhole_inverse_points(
        self,
        points_rgb_xy: NDArray[np.float64],
        rgb_shape: tuple[int, int],
        thermal_shape: tuple[int, int] | None = None,
    ) -> NDArray[np.float64]:
        cx_th, cy_th, cx_rgb, cy_rgb, sx, sy = self._pinhole_scales(rgb_shape, thermal_shape)
        out = np.empty_like(points_rgb_xy, dtype=np.float64)
        out[:, 0] = cx_th + (points_rgb_xy[:, 0] - cx_rgb) / max(sx, 1e-9)
        out[:, 1] = cy_th + (points_rgb_xy[:, 1] - cy_rgb) / max(sy, 1e-9)
        return out

    def check_time_sync(
        self,
        thermal_mono_ts: float,
        rgb_mono_ts: float,
        tolerance_ms: float | None = None,
    ) -> tuple[bool, float]:
        """Verify inter-sensor time sync within tolerance accounting for delta_offset.

        Returns ``(is_synced, adjusted_delta_ms)``.
        """
        tol_ms = self._config.rgb_sync_tolerance_ms if tolerance_ms is None else tolerance_ms
        raw_delta_ms = (rgb_mono_ts - thermal_mono_ts) * 1000.0
        adjusted_delta_ms = raw_delta_ms - self.effective_offset_ms
        return abs(adjusted_delta_ms) <= tol_ms, adjusted_delta_ms

    def _transform_points(self, points_xy: NDArray[np.float64]) -> NDArray[np.float64]:
        """Project 2D thermal pixel points into distorted 4K RGB pixel coordinates.

        Pipeline: ``cv2.undistortPoints`` -> ``H`` -> ``K_rgb^-1`` -> ``cv2.projectPoints``.
        """
        if self._calibration is None or self._k_rgb_inv is None:
            raise RuntimeError("GeometryProjector is not calibrated.")

        cal = self._calibration
        pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 1, 2)

        # 1. Undistort thermal corners back into ideal thermal pixel coordinates.
        undistorted_th = cv2.undistortPoints(pts, cal.k_th, cal.d_th, P=cal.k_th)

        # 2. Apply planar homography H into ideal (undistorted) RGB pixel coordinates.
        undistorted_rgb = cv2.perspectiveTransform(undistorted_th, cal.homography).reshape(-1, 2)

        # 3. Re-project through RGB intrinsics & lens distortion directly onto raw 4K image.
        ones = np.ones((undistorted_rgb.shape[0], 1), dtype=np.float64)
        homog_rgb = np.hstack([undistorted_rgb, ones])
        rays = (self._k_rgb_inv @ homog_rgb.T).T  # shape (N, 3)

        rvec = np.zeros((3, 1), dtype=np.float64)
        tvec = np.zeros((3, 1), dtype=np.float64)
        projected, _ = cv2.projectPoints(
            rays.reshape(-1, 1, 3),
            rvec,
            tvec,
            cal.k_rgb,
            cal.d_rgb,
        )
        return projected.reshape(-1, 2)

    def _inverse_transform_points(self, points_rgb_xy: NDArray[np.float64]) -> NDArray[np.float64]:
        """Project 2D 4K RGB pixel points back into thermal pixel coordinates via H_inf^-1.

        Pipeline: ``undistortPoints(RGB)`` -> ``H^-1`` -> ``K_th^-1`` -> ``projectPoints(TH)``.
        """
        if self._calibration is None or self._h_inv is None or self._k_th_inv is None:
            raise RuntimeError("GeometryProjector is not calibrated.")

        cal = self._calibration
        pts = np.asarray(points_rgb_xy, dtype=np.float64).reshape(-1, 1, 2)

        undistorted_rgb = cv2.undistortPoints(pts, cal.k_rgb, cal.d_rgb, P=cal.k_rgb)
        undistorted_th = cv2.perspectiveTransform(undistorted_rgb, self._h_inv).reshape(-1, 2)

        ones = np.ones((undistorted_th.shape[0], 1), dtype=np.float64)
        homog_th = np.hstack([undistorted_th, ones])
        rays = (self._k_th_inv @ homog_th.T).T

        rvec = np.zeros((3, 1), dtype=np.float64)
        tvec = np.zeros((3, 1), dtype=np.float64)
        projected, _ = cv2.projectPoints(
            rays.reshape(-1, 1, 3),
            rvec,
            tvec,
            cal.k_th,
            cal.d_th,
        )
        return projected.reshape(-1, 2)

    def project_rgb_box_to_thermal(
        self,
        rgb_bbox_xyxy: BBoxXYXY,
        *,
        rgb_shape: tuple[int, int] | None = None,
        thermal_shape: tuple[int, int] | None = None,
        allow_pinhole_fallback: bool = True,
    ) -> ROIProjectionResult:
        """Project a 4K RGB bbox into thermal (640x512) coordinates via H_inf^-1 or pinhole FOV."""
        x1, y1, x2, y2 = rgb_bbox_xyxy
        if x2 <= x1 or y2 <= y1:
            return ROIProjectionResult(
                bbox_xyxy=(0.0, 0.0, 0.0, 0.0),
                was_clipped=True,
                is_valid=False,
            )

        if thermal_shape is not None:
            th_h, th_w = thermal_shape
        else:
            th_w = self._capture_config.thermal_width
            th_h = self._capture_config.thermal_height

        if rgb_shape is not None:
            eff_rgb_shape = rgb_shape
        elif self._calibration is not None:
            eff_rgb_shape = (self._calibration.rgb_height, self._calibration.rgb_width)
        else:
            eff_rgb_shape = (self._rgb_config.rgb_height, self._rgb_config.rgb_width)

        corners_rgb = np.array(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            dtype=np.float64,
        )
        if self.is_ready:
            corners_th = self._inverse_transform_points(corners_rgb)
        elif allow_pinhole_fallback:
            corners_th = self._pinhole_inverse_points(
                corners_rgb,
                rgb_shape=eff_rgb_shape,
                thermal_shape=(th_h, th_w),
            )
        else:
            raise RuntimeError("GeometryProjector requires calibration for inverse projection.")

        raw_x1 = float(np.min(corners_th[:, 0]))
        raw_y1 = float(np.min(corners_th[:, 1]))
        raw_x2 = float(np.max(corners_th[:, 0]))
        raw_y2 = float(np.max(corners_th[:, 1]))

        clipped_x1 = float(np.clip(raw_x1, 0.0, float(th_w)))
        clipped_y1 = float(np.clip(raw_y1, 0.0, float(th_h)))
        clipped_x2 = float(np.clip(raw_x2, 0.0, float(th_w)))
        clipped_y2 = float(np.clip(raw_y2, 0.0, float(th_h)))

        was_clipped = (
            clipped_x1 != raw_x1
            or clipped_y1 != raw_y1
            or clipped_x2 != raw_x2
            or clipped_y2 != raw_y2
        )
        is_valid = (clipped_x2 - clipped_x1) >= 1.0 and (clipped_y2 - clipped_y1) >= 1.0
        return ROIProjectionResult(
            bbox_xyxy=(clipped_x1, clipped_y1, clipped_x2, clipped_y2),
            was_clipped=was_clipped,
            is_valid=is_valid,
        )

    def build_zone_mask(self, rgb_shape: tuple[int, int]) -> NDArray[np.uint8]:
        """Build or return cached static binary mask (255=CENTER thermal overlap, 0=FLANK)."""
        rgb_h, rgb_w = rgb_shape
        cached = self._zone_mask_cache.get((rgb_h, rgb_w))
        if cached is not None:
            return cached

        mask = np.zeros((rgb_h, rgb_w), dtype=np.uint8)
        rgb_cfg = self._rgb_config

        if rgb_cfg.center_zone_polygon_norm:
            pts = np.array(
                [
                    [int(round(px * rgb_w)), int(round(py * rgb_h))]
                    for px, py in rgb_cfg.center_zone_polygon_norm
                ],
                dtype=np.int32,
            )
            if pts.shape[0] >= 3:
                cv2.fillPoly(mask, [pts], 255)
        elif rgb_cfg.center_zone_x_bounds_norm is not None:
            nx0, nx1 = rgb_cfg.center_zone_x_bounds_norm
            ix0 = max(0, min(rgb_w, int(round(nx0 * rgb_w))))
            ix1 = max(0, min(rgb_w, int(round(nx1 * rgb_w))))
            if ix1 > ix0:
                mask[:, ix0:ix1] = 255
        else:
            th_w = float(self._capture_config.thermal_width)
            th_h = float(self._capture_config.thermal_height)
            # Sample thermal boundary edges densely to capture radial distortion if calibrated.
            edge_n = 12
            top = np.column_stack([np.linspace(0.0, th_w, edge_n), np.zeros(edge_n)])
            right = np.column_stack([np.full(edge_n, th_w), np.linspace(0.0, th_h, edge_n)])
            bottom = np.column_stack([np.linspace(th_w, 0.0, edge_n), np.full(edge_n, th_h)])
            left = np.column_stack([np.zeros(edge_n), np.linspace(th_h, 0.0, edge_n)])
            border_th = np.vstack([top, right, bottom, left])

            if self.is_ready:
                border_rgb = self._transform_points(border_th)
            else:
                border_rgb = self._pinhole_forward_points(
                    border_th,
                    rgb_shape=(rgb_h, rgb_w),
                )
            pts = np.round(border_rgb).astype(np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, rgb_w - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, rgb_h - 1)
            cv2.fillPoly(mask, [pts], 255)

        self._zone_mask_cache[(rgb_h, rgb_w)] = mask
        return mask

    def classify_rgb_zone(
        self,
        rgb_bbox_xyxy: BBoxXYXY,
        rgb_shape: tuple[int, int] | None = None,
    ) -> DetectionZone:
        """Classify a 4K RGB box as CENTER (thermal FOV overlap) or FLANK (periphery)."""
        if rgb_shape is not None:
            eff_shape = rgb_shape
        elif self._calibration is not None:
            eff_shape = (self._calibration.rgb_height, self._calibration.rgb_width)
        else:
            eff_shape = (self._rgb_config.rgb_height, self._rgb_config.rgb_width)

        rgb_h, rgb_w = eff_shape
        mask = self.build_zone_mask((rgb_h, rgb_w))

        x1, y1, x2, y2 = rgb_bbox_xyxy
        ix1 = max(0, min(rgb_w - 1, int(math.floor(x1))))
        iy1 = max(0, min(rgb_h - 1, int(math.floor(y1))))
        ix2 = max(ix1 + 1, min(rgb_w, int(math.ceil(x2))))
        iy2 = max(iy1 + 1, min(rgb_h, int(math.ceil(y2))))

        roi = mask[iy1:iy2, ix1:ix2]
        if roi.size == 0:
            return DetectionZone.FLANK

        center_ratio = float(np.count_nonzero(roi)) / float(roi.size)
        if center_ratio >= self._rgb_config.center_overlap_threshold:
            return DetectionZone.CENTER
        return DetectionZone.FLANK

    def project_box(
        self,
        thermal_bbox_xyxy: BBoxXYXY,
        rgb_shape: tuple[int, int] | None = None,
        padding_ratio: float | None = None,
        velocity_xy: tuple[float, float] | None = None,
        lead_time_sec: float | None = None,
        *,
        allow_pinhole_fallback: bool = False,
    ) -> ROIProjectionResult:
        """Project a thermal bbox onto 4K RGB using only its 4 corners plus adaptive padding.

        Args:
            thermal_bbox_xyxy: Bounding box ``(x1, y1, x2, y2)`` in thermal pixels.
            rgb_shape: Optional ``(height, width)`` of the target RGB frame.
            padding_ratio: Fractional total size expansion (default from PreprocessConfig,
                typically 0.25..0.35).
            velocity_xy: Optional target velocity ``(vx, vy)`` in thermal pixels/second.
            lead_time_sec: Optional lead time in seconds for velocity shift compensation.
            allow_pinhole_fallback: Use angular pinhole FOV approximation if uncalibrated.
        """
        if not self.is_ready and not allow_pinhole_fallback:
            raise RuntimeError("GeometryProjector requires calibration before projecting boxes.")

        x1, y1, x2, y2 = thermal_bbox_xyxy
        if x2 <= x1 or y2 <= y1:
            return ROIProjectionResult(
                bbox_xyxy=(0.0, 0.0, 0.0, 0.0),
                was_clipped=True,
                is_valid=False,
            )

        if rgb_shape is not None:
            rgb_h, rgb_w = rgb_shape
        elif self._calibration is not None:
            rgb_h = self._calibration.rgb_height
            rgb_w = self._calibration.rgb_width
        else:
            rgb_h = self._rgb_config.rgb_height
            rgb_w = self._rgb_config.rgb_width

        shift_x = 0.0
        shift_y = 0.0
        if velocity_xy is not None:
            dt = self._params.roi_velocity_lead_sec if lead_time_sec is None else lead_time_sec
            shift_x = float(velocity_xy[0]) * dt
            shift_y = float(velocity_xy[1]) * dt

        corners_th = np.array(
            [
                [x1 + shift_x, y1 + shift_y],
                [x2 + shift_x, y1 + shift_y],
                [x2 + shift_x, y2 + shift_y],
                [x1 + shift_x, y2 + shift_y],
            ],
            dtype=np.float64,
        )

        if self.is_ready:
            corners_rgb = self._transform_points(corners_th)
        else:
            corners_rgb = self._pinhole_forward_points(corners_th, rgb_shape=(rgb_h, rgb_w))
        min_x = float(np.min(corners_rgb[:, 0]))
        min_y = float(np.min(corners_rgb[:, 1]))
        max_x = float(np.max(corners_rgb[:, 0]))
        max_y = float(np.max(corners_rgb[:, 1]))

        pad = self._config.roi_padding_ratio if padding_ratio is None else padding_ratio
        width = max(1.0, max_x - min_x)
        height = max(1.0, max_y - min_y)
        half_pad_x = 0.5 * width * pad
        half_pad_y = 0.5 * height * pad

        raw_x1 = min_x - half_pad_x
        raw_y1 = min_y - half_pad_y
        raw_x2 = max_x + half_pad_x
        raw_y2 = max_y + half_pad_y

        clipped_x1 = float(np.clip(raw_x1, 0.0, float(rgb_w)))
        clipped_y1 = float(np.clip(raw_y1, 0.0, float(rgb_h)))
        clipped_x2 = float(np.clip(raw_x2, 0.0, float(rgb_w)))
        clipped_y2 = float(np.clip(raw_y2, 0.0, float(rgb_h)))

        was_clipped = (
            clipped_x1 != raw_x1
            or clipped_y1 != raw_y1
            or clipped_x2 != raw_x2
            or clipped_y2 != raw_y2
        )
        is_valid = (clipped_x2 - clipped_x1) >= 1.0 and (clipped_y2 - clipped_y1) >= 1.0

        return ROIProjectionResult(
            bbox_xyxy=(clipped_x1, clipped_y1, clipped_x2, clipped_y2),
            was_clipped=was_clipped,
            is_valid=is_valid,
        )

    def crop_native_rgb_roi(
        self,
        rgb_frame: FrameArray,
        thermal_bbox_xyxy: BBoxXYXY,
        *,
        window_size: int | None = None,
        padding_ratio: float | None = None,
        velocity_xy: tuple[float, float] | None = None,
        lead_time_sec: float | None = None,
        allow_pinhole_fallback: bool = True,
    ) -> tuple[RgbTile | None, ROIProjectionResult]:
        """Project a thermal bbox into 4K RGB and cut a native square model-input window.

        Preserves 1:1 native 4K resolution for small/distant targets (no upscaling) and
        downscales only when the padded projected bbox exceeds ``window_size``.
        """
        rgb_h, rgb_w = rgb_frame.shape[:2]
        result = self.project_box(
            thermal_bbox_xyxy=thermal_bbox_xyxy,
            rgb_shape=(rgb_h, rgb_w),
            padding_ratio=padding_ratio,
            velocity_xy=velocity_xy,
            lead_time_sec=lead_time_sec,
            allow_pinhole_fallback=allow_pinhole_fallback,
        )
        if not result.is_valid:
            return None, result

        eff_window = (
            self._rgb_config.mode1_roi_window_px if window_size is None else window_size
        )
        tile = crop_native_square_window(
            rgb_frame=rgb_frame,
            target_box_xyxy=result.bbox_xyxy,
            window_size=eff_window,
            padding_ratio=0.0,  # padding already applied in project_box
        )
        if tile is None:
            return None, ROIProjectionResult(
                bbox_xyxy=result.bbox_xyxy,
                was_clipped=True,
                is_valid=False,
            )
        return tile, ROIProjectionResult(
            bbox_xyxy=tile.src_box_xyxy,
            was_clipped=result.was_clipped,
            is_valid=True,
        )

    def crop_rgb_roi(
        self,
        rgb_frame: FrameArray,
        thermal_bbox_xyxy: BBoxXYXY,
        padding_ratio: float | None = None,
        velocity_xy: tuple[float, float] | None = None,
        lead_time_sec: float | None = None,
    ) -> tuple[FrameArray | None, ROIProjectionResult]:
        """Extract a localized 4K RGB crop for a thermal bbox without warping the full frame."""
        rgb_h, rgb_w = rgb_frame.shape[:2]
        result = self.project_box(
            thermal_bbox_xyxy=thermal_bbox_xyxy,
            rgb_shape=(rgb_h, rgb_w),
            padding_ratio=padding_ratio,
            velocity_xy=velocity_xy,
            lead_time_sec=lead_time_sec,
        )
        if not result.is_valid:
            return None, result

        eps = 1e-6
        ix1 = int(np.floor(result.bbox_xyxy[0] + eps))
        iy1 = int(np.floor(result.bbox_xyxy[1] + eps))
        ix2 = int(np.ceil(result.bbox_xyxy[2] - eps))
        iy2 = int(np.ceil(result.bbox_xyxy[3] - eps))

        ix1 = max(0, min(ix1, rgb_w))
        iy1 = max(0, min(iy1, rgb_h))
        ix2 = max(0, min(ix2, rgb_w))
        iy2 = max(0, min(iy2, rgb_h))

        if ix2 <= ix1 or iy2 <= iy1:
            return None, ROIProjectionResult(
                bbox_xyxy=result.bbox_xyxy,
                was_clipped=True,
                is_valid=False,
            )

        return rgb_frame[iy1:iy2, ix1:ix2].copy(), result
