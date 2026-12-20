"""Spatial geometry calculations for Stage 4: azimuth, distance sector, and grouping."""

from __future__ import annotations

import math
from dataclasses import dataclass

from nrk_vision.core.config import AppConfig
from nrk_vision.core.contracts import BBoxXYXY
from nrk_vision.core.enums import CoordSpace, DistanceSector


@dataclass(frozen=True, slots=True)
class SpatialParams:
    """Internal clustering parameters for group-size estimation."""

    group_proximity_scale: float = 2.5
    group_min_distance_px: float = 40.0


class SpatialAnalyzer:
    """Computes target azimuth, distance sector, and spatial group sizes across thermal & 4K RGB."""

    def __init__(
        self,
        config: AppConfig,
        params: SpatialParams | None = None,
    ) -> None:
        self._image_width: float = float(config.capture.thermal_width)
        self._fov_h_deg: float = float(config.capture.thermal_fov_h_deg)
        self._half_fov_tan: float = math.tan(math.radians(self._fov_h_deg * 0.5))
        self._close_height_px: float = float(config.tracking.close_height_px)
        self._medium_height_px: float = float(config.tracking.medium_height_px)

        self._rgb_width: float = float(config.rgb_pipeline.rgb_width)
        self._rgb_fov_h_deg: float = float(config.capture.rgb_fov_h_deg)
        self._rgb_half_fov_tan: float = math.tan(math.radians(self._rgb_fov_h_deg * 0.5))

        # Angular resolution ratio (pixels/rad in 4K RGB vs thermal) so distant flank
        # targets (~46 px in 4K at 100 m) are never misclassified as CLOSE (thermal 48 px).
        f_th = (0.5 * self._image_width) / max(self._half_fov_tan, 1e-6)
        f_rgb = (0.5 * self._rgb_width) / max(self._rgb_half_fov_tan, 1e-6)
        self._rgb_scale_ratio: float = max(1.0, f_rgb / max(f_th, 1e-6))

        self._rgb_close_height_px: float = (
            float(config.rgb_pipeline.flank_close_height_px)
            if config.rgb_pipeline.flank_close_height_px is not None
            else self._close_height_px * self._rgb_scale_ratio
        )
        self._rgb_medium_height_px: float = (
            float(config.rgb_pipeline.flank_medium_height_px)
            if config.rgb_pipeline.flank_medium_height_px is not None
            else self._medium_height_px * self._rgb_scale_ratio
        )
        self._params: SpatialParams = params or SpatialParams()

    @property
    def rgb_scale_ratio(self) -> float:
        """Angular pixel-density ratio of 4K RGB relative to thermal."""
        return self._rgb_scale_ratio

    @property
    def rgb_close_height_px(self) -> float:
        """Effective CLOSE height threshold in 4K RGB pixels."""
        return self._rgb_close_height_px

    @property
    def rgb_medium_height_px(self) -> float:
        """Effective MEDIUM height threshold in 4K RGB pixels."""
        return self._rgb_medium_height_px

    def compute_azimuth_deg(
        self,
        bbox_xyxy: BBoxXYXY,
        *,
        coord_space: CoordSpace = CoordSpace.THERMAL,
        image_width: float | None = None,
    ) -> float:
        """Compute horizontal azimuth in degrees relative to the optical axis.

        Negative values indicate targets to the left of center; positive values
        indicate targets to the right of center. Uses rectilinear pinhole
        projection so center = 0.0 deg, left edge = -FOV_H/2, right edge = +FOV_H/2.
        """
        x1, _, x2, _ = bbox_xyxy
        cx = 0.5 * (x1 + x2)
        if coord_space is CoordSpace.RGB_4K:
            width = self._rgb_width if image_width is None else float(image_width)
            half_tan = self._rgb_half_fov_tan
        else:
            width = self._image_width if image_width is None else float(image_width)
            half_tan = self._half_fov_tan

        half_width = max(0.5 * width, 1e-6)
        norm_x = (cx - half_width) / half_width
        azimuth_rad = math.atan(norm_x * half_tan)
        return math.degrees(azimuth_rad)

    def estimate_distance_sector(
        self,
        bbox_xyxy: BBoxXYXY,
        *,
        coord_space: CoordSpace = CoordSpace.THERMAL,
    ) -> DistanceSector:
        """Estimate target distance sector from bounding-box pixel height."""
        _, y1, _, y2 = bbox_xyxy
        height = max(0.0, y2 - y1)
        if coord_space is CoordSpace.RGB_4K:
            close_h = self._rgb_close_height_px
            med_h = self._rgb_medium_height_px
        else:
            close_h = self._close_height_px
            med_h = self._medium_height_px

        if height >= close_h:
            return DistanceSector.CLOSE
        if height >= med_h:
            return DistanceSector.MEDIUM
        return DistanceSector.FAR

    def compute_group_sizes(
        self,
        track_boxes: dict[int, BBoxXYXY],
        *,
        coord_space: CoordSpace = CoordSpace.THERMAL,
    ) -> dict[int, int]:
        """Cluster spatially close active tracks and return each track's group size."""
        track_ids = list(track_boxes.keys())
        count = len(track_ids)
        if count == 0:
            return {}
        if count == 1:
            return {track_ids[0]: 1}

        parent = list(range(count))

        def find(idx: int) -> int:
            while parent[idx] != idx:
                parent[idx] = parent[parent[idx]]
                idx = parent[idx]
            return idx

        def union(a: int, b: int) -> None:
            ra = find(a)
            rb = find(b)
            if ra != rb:
                parent[rb] = ra

        centers_and_scales: list[tuple[float, float, float]] = []
        for tid in track_ids:
            x1, y1, x2, y2 = track_boxes[tid]
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            scale = max(abs(x2 - x1), abs(y2 - y1))
            centers_and_scales.append((cx, cy, scale))

        prox_scale = self._params.group_proximity_scale
        min_dist = self._params.group_min_distance_px
        if coord_space is CoordSpace.RGB_4K:
            min_dist *= self._rgb_scale_ratio

        for i in range(count):
            cx_i, cy_i, scale_i = centers_and_scales[i]
            for j in range(i + 1, count):
                cx_j, cy_j, scale_j = centers_and_scales[j]
                dist = math.hypot(cx_i - cx_j, cy_i - cy_j)
                threshold = max(min_dist, prox_scale * max(scale_i, scale_j))
                if dist <= threshold:
                    union(i, j)

        cluster_counts: dict[int, int] = {}
        for idx in range(count):
            root = find(idx)
            cluster_counts[root] = cluster_counts.get(root, 0) + 1

        return {track_ids[idx]: cluster_counts[find(idx)] for idx in range(count)}
