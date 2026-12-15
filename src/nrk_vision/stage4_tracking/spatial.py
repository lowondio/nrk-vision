"""Spatial geometry calculations for Stage 4: azimuth, distance sector, and grouping."""

from __future__ import annotations

import math
from dataclasses import dataclass

from nrk_vision.core.config import AppConfig
from nrk_vision.core.contracts import BBoxXYXY
from nrk_vision.core.enums import DistanceSector


@dataclass(frozen=True, slots=True)
class SpatialParams:
    """Internal clustering parameters for group-size estimation."""

    group_proximity_scale: float = 2.5
    group_min_distance_px: float = 40.0


class SpatialAnalyzer:
    """Computes target azimuth, distance sector, and spatial group sizes."""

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
        self._params: SpatialParams = params or SpatialParams()

    def compute_azimuth_deg(self, bbox_xyxy: BBoxXYXY) -> float:
        """Compute horizontal azimuth in degrees relative to the optical axis.

        Negative values indicate targets to the left of center; positive values
        indicate targets to the right of center. Uses rectilinear pinhole
        projection so center = 0.0 deg, left edge = -FOV_H/2, right edge = +FOV_H/2.
        """
        x1, _, x2, _ = bbox_xyxy
        cx = 0.5 * (x1 + x2)
        half_width = 0.5 * self._image_width
        norm_x = (cx - half_width) / half_width
        azimuth_rad = math.atan(norm_x * self._half_fov_tan)
        return math.degrees(azimuth_rad)

    def estimate_distance_sector(self, bbox_xyxy: BBoxXYXY) -> DistanceSector:
        """Estimate target distance sector from bounding-box pixel height."""
        _, y1, _, y2 = bbox_xyxy
        height = max(0.0, y2 - y1)
        if height >= self._close_height_px:
            return DistanceSector.CLOSE
        if height >= self._medium_height_px:
            return DistanceSector.MEDIUM
        return DistanceSector.FAR

    def compute_group_sizes(
        self,
        track_boxes: dict[int, BBoxXYXY],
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
