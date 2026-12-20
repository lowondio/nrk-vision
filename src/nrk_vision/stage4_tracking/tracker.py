"""BoT-SORT tracker without Re-ID for Stage 4 (Kalman [cx, cy, w, h] + Byte association)."""

from __future__ import annotations

import logging
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from nrk_vision.core.config import AppConfig
from nrk_vision.core.contracts import BBoxXYXY, Detection, DetectionBatch
from nrk_vision.core.enums import DetectionSource, SensorStatus, TrackState

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrackerParams:
    """Internal geometric and association parameters for BoT-SORT (no Re-ID)."""

    high_conf_threshold: float | None = None
    low_conf_threshold: float = 0.15
    match_iou_threshold: float = 0.25
    low_match_iou_threshold: float = 0.40
    candidate_iou_threshold: float = 0.20
    cross_channel_iou_threshold: float = 0.25
    matching_method: Literal["hungarian", "greedy"] = "hungarian"
    candidate_max_lost_sec: float = 0.5
    lost_hold_sec_override: float | None = None
    max_predict_dt_sec: float = 0.5
    history_length: int = 30
    std_weight_position: float = 1.0 / 20.0
    std_weight_velocity: float = 1.0 / 160.0


@dataclass(frozen=True, slots=True)
class MergedDetection:
    """Single physical-object detection after optional thermal+RGB same-frame pairing."""

    bbox_xyxy: BBoxXYXY
    thermal_conf: float | None
    rgb_conf: float | None
    class_name: str
    assoc_conf: float


def bbox_xyxy_to_cxcywh(bbox_xyxy: BBoxXYXY) -> NDArray[np.float64]:
    """Convert (x1, y1, x2, y2) bounding box to [cx, cy, w, h]."""
    x1, y1, x2, y2 = bbox_xyxy
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return np.array([cx, cy, w, h], dtype=np.float64)


def cxcywh_to_bbox_xyxy(state: NDArray[np.float64]) -> BBoxXYXY:
    """Convert [cx, cy, w, h, ...] state vector to (x1, y1, x2, y2)."""
    cx = float(state[0])
    cy = float(state[1])
    w = max(1.0, float(state[2]))
    h = max(1.0, float(state[3]))
    half_w = 0.5 * w
    half_h = 0.5 * h
    return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)


def compute_iou_matrix(
    boxes_a: list[BBoxXYXY],
    boxes_b: list[BBoxXYXY],
) -> NDArray[np.float64]:
    """Compute pairwise IoU matrix of shape (len(boxes_a), len(boxes_b))."""
    n_a = len(boxes_a)
    n_b = len(boxes_b)
    if n_a == 0 or n_b == 0:
        return np.zeros((n_a, n_b), dtype=np.float64)

    arr_a = np.asarray(boxes_a, dtype=np.float64)
    arr_b = np.asarray(boxes_b, dtype=np.float64)

    inter_x1 = np.maximum(arr_a[:, None, 0], arr_b[None, :, 0])
    inter_y1 = np.maximum(arr_a[:, None, 1], arr_b[None, :, 1])
    inter_x2 = np.minimum(arr_a[:, None, 2], arr_b[None, :, 2])
    inter_y2 = np.minimum(arr_a[:, None, 3], arr_b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, arr_a[:, 2] - arr_a[:, 0]) * np.maximum(0.0, arr_a[:, 3] - arr_a[:, 1])
    area_b = np.maximum(0.0, arr_b[:, 2] - arr_b[:, 0]) * np.maximum(0.0, arr_b[:, 3] - arr_b[:, 1])

    union = area_a[:, None] + area_b[None, :] - inter_area
    return np.where(union > 0.0, inter_area / np.maximum(union, 1e-12), 0.0)


def _hungarian_min_cost(cost_matrix: NDArray[np.float64]) -> list[tuple[int, int]]:
    """Exact Kuhn-Munkres / Hungarian assignment for rectangular cost matrices."""
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return []

    transposed = False
    cost = cost_matrix
    if n_rows > n_cols:
        cost = cost_matrix.T
        n_rows, n_cols = n_cols, n_rows
        transposed = True

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.intp)
    way = np.zeros(n_cols + 1, dtype=np.intp)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = math.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = float(row_cost[j - 1]) - float(u[i0]) - float(v[j])
                    if cur < float(minv[j]):
                        minv[j] = cur
                        way[j] = j0
                    if float(minv[j]) < delta:
                        delta = float(minv[j])
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            row_idx = int(p[j]) - 1
            col_idx = j - 1
            if transposed:
                pairs.append((col_idx, row_idx))
            else:
                pairs.append((row_idx, col_idx))
    return pairs


def associate_iou(
    boxes_a: list[BBoxXYXY],
    boxes_b: list[BBoxXYXY],
    iou_threshold: float,
    method: Literal["hungarian", "greedy"] = "hungarian",
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Associate two sets of boxes by IoU using Hungarian or greedy matching."""
    n_a = len(boxes_a)
    n_b = len(boxes_b)
    if n_a == 0 or n_b == 0:
        return [], list(range(n_a)), list(range(n_b))

    iou = compute_iou_matrix(boxes_a, boxes_b)
    matched: list[tuple[int, int]] = []
    matched_a: set[int] = set()
    matched_b: set[int] = set()

    if method == "greedy":
        candidates: list[tuple[float, int, int]] = []
        for i in range(n_a):
            for j in range(n_b):
                score = float(iou[i, j])
                if score >= iou_threshold:
                    candidates.append((score, i, j))
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, i, j in candidates:
            if i not in matched_a and j not in matched_b:
                matched.append((i, j))
                matched_a.add(i)
                matched_b.add(j)
    else:
        invalid_cost = 1e5
        cost = np.where(iou >= iou_threshold, 1.0 - iou, invalid_cost)
        for i, j in _hungarian_min_cost(cost):
            if float(iou[i, j]) >= iou_threshold:
                matched.append((i, j))
                matched_a.add(i)
                matched_b.add(j)

    unmatched_a = [i for i in range(n_a) if i not in matched_a]
    unmatched_b = [j for j in range(n_b) if j not in matched_b]
    return matched, unmatched_a, unmatched_b


def merge_dual_channel_detections(
    detections: tuple[Detection, ...],
    cross_channel_iou_threshold: float,
    matching_method: Literal["hungarian", "greedy"] = "hungarian",
) -> list[MergedDetection]:
    """Pair overlapping same-frame THERMAL and RGB detections into single targets."""
    thermal_dets: list[Detection] = []
    rgb_dets: list[Detection] = []
    fused_dets: list[Detection] = []

    for det in detections:
        if det.source == DetectionSource.THERMAL:
            thermal_dets.append(det)
        elif det.source == DetectionSource.RGB:
            rgb_dets.append(det)
        else:
            fused_dets.append(det)

    merged: list[MergedDetection] = []

    if thermal_dets and rgb_dets:
        matches, unm_th, unm_rgb = associate_iou(
            [d.bbox_xyxy for d in thermal_dets],
            [d.bbox_xyxy for d in rgb_dets],
            iou_threshold=cross_channel_iou_threshold,
            method=matching_method,
        )
        for ti, ri in matches:
            th = thermal_dets[ti]
            rg = rgb_dets[ri]
            class_name = (
                "person"
                if th.class_name.lower() == "person" or rg.class_name.lower() == "person"
                else th.class_name
            )
            merged.append(
                MergedDetection(
                    bbox_xyxy=th.bbox_xyxy,
                    thermal_conf=th.confidence,
                    rgb_conf=rg.confidence,
                    class_name=class_name,
                    assoc_conf=max(th.confidence, rg.confidence),
                )
            )
        for ti in unm_th:
            th = thermal_dets[ti]
            merged.append(
                MergedDetection(
                    bbox_xyxy=th.bbox_xyxy,
                    thermal_conf=th.confidence,
                    rgb_conf=None,
                    class_name=th.class_name,
                    assoc_conf=th.confidence,
                )
            )
        for ri in unm_rgb:
            rg = rgb_dets[ri]
            merged.append(
                MergedDetection(
                    bbox_xyxy=rg.bbox_xyxy,
                    thermal_conf=None,
                    rgb_conf=rg.confidence,
                    class_name=rg.class_name,
                    assoc_conf=rg.confidence,
                )
            )
    else:
        for th in thermal_dets:
            merged.append(
                MergedDetection(
                    bbox_xyxy=th.bbox_xyxy,
                    thermal_conf=th.confidence,
                    rgb_conf=None,
                    class_name=th.class_name,
                    assoc_conf=th.confidence,
                )
            )
        for rg in rgb_dets:
            merged.append(
                MergedDetection(
                    bbox_xyxy=rg.bbox_xyxy,
                    thermal_conf=None,
                    rgb_conf=rg.confidence,
                    class_name=rg.class_name,
                    assoc_conf=rg.confidence,
                )
            )

    for fd in fused_dets:
        merged.append(
            MergedDetection(
                bbox_xyxy=fd.bbox_xyxy,
                thermal_conf=fd.confidence,
                rgb_conf=fd.confidence,
                class_name=fd.class_name,
                assoc_conf=fd.confidence,
            )
        )

    return merged


class KalmanBBoxFilter:
    """BoT-SORT style 8-state Kalman filter tracking [cx, cy, w, h, vx, vy, vw, vh]."""

    _H: NDArray[np.float64] = np.eye(4, 8, dtype=np.float64)
    _I8: NDArray[np.float64] = np.eye(8, dtype=np.float64)

    def __init__(
        self,
        initial_bbox: BBoxXYXY,
        std_weight_position: float = 1.0 / 20.0,
        std_weight_velocity: float = 1.0 / 160.0,
    ) -> None:
        self._std_pos: float = std_weight_position
        self._std_vel: float = std_weight_velocity

        z = bbox_xyxy_to_cxcywh(initial_bbox)
        self._mean: NDArray[np.float64] = np.zeros(8, dtype=np.float64)
        self._mean[:4] = z

        w = max(1.0, float(z[2]))
        h = max(1.0, float(z[3]))
        std = np.array(
            [
                2.0 * self._std_pos * w,
                2.0 * self._std_pos * h,
                2.0 * self._std_pos * w,
                2.0 * self._std_pos * h,
                10.0 * self._std_vel * w,
                10.0 * self._std_vel * h,
                10.0 * self._std_vel * w,
                10.0 * self._std_vel * h,
            ],
            dtype=np.float64,
        )
        self._cov: NDArray[np.float64] = np.diag(np.square(std))

    @property
    def bbox_xyxy(self) -> BBoxXYXY:
        """Current estimated bounding box in (x1, y1, x2, y2) format."""
        return cxcywh_to_bbox_xyxy(self._mean)

    @property
    def center_xy(self) -> tuple[float, float]:
        """Current estimated center (cx, cy)."""
        return (float(self._mean[0]), float(self._mean[1]))

    @property
    def velocity_xy(self) -> tuple[float, float]:
        """Current estimated linear velocity (vx, vy) in pixels/second."""
        return (float(self._mean[4]), float(self._mean[5]))

    @property
    def speed_px_per_sec(self) -> float:
        """Scalar speed in pixels/second."""
        return math.hypot(float(self._mean[4]), float(self._mean[5]))

    def predict(self, dt: float) -> BBoxXYXY:
        """Advance state by dt seconds using a constant-velocity motion model."""
        dt_clamped = max(0.0, float(dt))
        if dt_clamped <= 0.0:
            return self.bbox_xyxy

        motion_mat = np.eye(8, dtype=np.float64)
        for idx in range(4):
            motion_mat[idx, idx + 4] = dt_clamped

        w = max(1.0, float(self._mean[2]))
        h = max(1.0, float(self._mean[3]))
        # Scale process noise smoothly with dt relative to a nominal 30 Hz step.
        dt_scale = max(0.25, dt_clamped * 30.0)
        std_q = np.array(
            [
                self._std_pos * w * dt_scale,
                self._std_pos * h * dt_scale,
                self._std_pos * w * dt_scale,
                self._std_pos * h * dt_scale,
                self._std_vel * w * dt_scale,
                self._std_vel * h * dt_scale,
                self._std_vel * w * dt_scale,
                self._std_vel * h * dt_scale,
            ],
            dtype=np.float64,
        )
        q_mat = np.diag(np.square(std_q))

        self._mean = motion_mat @ self._mean
        self._mean[2] = max(1.0, float(self._mean[2]))
        self._mean[3] = max(1.0, float(self._mean[3]))
        self._cov = motion_mat @ self._cov @ motion_mat.T + q_mat
        return self.bbox_xyxy

    def update(self, bbox_xyxy: BBoxXYXY) -> BBoxXYXY:
        """Incorporate a [cx, cy, w, h] bounding-box measurement."""
        z = bbox_xyxy_to_cxcywh(bbox_xyxy)
        w = max(1.0, float(self._mean[2]))
        h = max(1.0, float(self._mean[3]))
        std_r = np.array(
            [
                self._std_pos * w,
                self._std_pos * h,
                self._std_pos * w,
                self._std_pos * h,
            ],
            dtype=np.float64,
        )
        r_mat = np.diag(np.square(std_r))

        projected_mean = self._H @ self._mean
        projected_cov = self._H @ self._cov @ self._H.T + r_mat
        innovation = z - projected_mean

        kalman_gain = np.linalg.solve(projected_cov, self._H @ self._cov).T
        self._mean = self._mean + kalman_gain @ innovation
        self._mean[2] = max(1.0, float(self._mean[2]))
        self._mean[3] = max(1.0, float(self._mean[3]))

        i_kh = self._I8 - kalman_gain @ self._H
        self._cov = i_kh @ self._cov @ i_kh.T + kalman_gain @ r_mat @ kalman_gain.T
        return self.bbox_xyxy

    def apply_gmc(
        self,
        shift_xy: tuple[float, float] | None = None,
        affine_2x3: NDArray[np.float64] | None = None,
    ) -> None:
        """Apply optional global motion compensation (shift or 2x3 affine warp)."""
        if affine_2x3 is not None and affine_2x3.shape == (2, 3):
            rot = affine_2x3[:, :2]
            trans = affine_2x3[:, 2]
            self._mean[:2] = rot @ self._mean[:2] + trans
            self._mean[4:6] = rot @ self._mean[4:6]
            rot_block = np.eye(8, dtype=np.float64)
            rot_block[:2, :2] = rot
            rot_block[4:6, 4:6] = rot
            self._cov = rot_block @ self._cov @ rot_block.T
        elif shift_xy is not None:
            dx, dy = shift_xy
            self._mean[0] += dx
            self._mean[1] += dy


@dataclass(slots=True)
class TrackRecord:
    """Mutable internal track state maintained by BoTSortTracker."""

    track_id: int
    state: TrackState
    kalman: KalmanBBoxFilter
    class_name: str
    created_ts: float
    last_seen_ts: float
    last_update_ts: float
    lost_since_ts: float | None = None
    nuc_frozen: bool = False
    nuc_freeze_started_ts: float | None = None
    nuc_paused_duration_sec: float = 0.0
    nuc_grace_until_ts: float | None = None
    hits: int = 1
    consecutive_hits: int = 1
    misses: int = 0
    was_verified: bool = False
    was_tracking: bool = False
    thermal_conf: float | None = None
    rgb_conf: float | None = None
    last_integral_score: float = 0.0
    last_source: DetectionSource = DetectionSource.THERMAL
    last_flags: tuple[str, ...] = ()
    center_history: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=30))
    area_history: deque[float] = field(default_factory=lambda: deque(maxlen=30))

    @property
    def bbox_xyxy(self) -> BBoxXYXY:
        return self.kalman.bbox_xyxy

    def record_observation(self, bbox_xyxy: BBoxXYXY) -> None:
        x1, y1, x2, y2 = bbox_xyxy
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        self.center_history.append((cx, cy))
        self.area_history.append(area)


class BoTSortTracker:
    """BoT-SORT tracker without Re-ID, enforcing the stationary-person and NUC_FREEZE rules."""

    def __init__(
        self,
        config: AppConfig,
        params: TrackerParams | None = None,
        *,
        id_allocator: Callable[[], int] | None = None,
    ) -> None:
        self._config: AppConfig = config
        self._params: TrackerParams = params or TrackerParams()
        self._tracks: dict[int, TrackRecord] = {}
        self._next_track_id: int = 1
        self._id_allocator: Callable[[], int] | None = id_allocator

    def _effective_lost_hold_sec(self) -> float:
        if self._params.lost_hold_sec_override is not None:
            return self._params.lost_hold_sec_override
        return self._config.tracking.lost_hold_sec

    def expire_stale_tracks(self, frame_id: int, mono_ts: float) -> list[TrackRecord]:
        """Expire tracks whose elapsed time since last_seen_ts exceeds hold timeout.

        Used by event-driven trackers (e.g. Flank RGB 2-3 FPS bursts) on intermediate
        frames where no inference ran, avoiding false misses while still bounding lifetime.
        """
        base_lost_hold = self._effective_lost_hold_sec()
        to_remove: list[tuple[int, str]] = []
        for track in self.active_tracks:
            elapsed = max(0.0, mono_ts - track.last_seen_ts)
            if track.state == TrackState.CANDIDATE:
                max_hold = min(self._params.candidate_max_lost_sec, base_lost_hold)
            else:
                max_hold = base_lost_hold
            if elapsed > max_hold:
                to_remove.append((track.track_id, f"stale_timeout_{elapsed:.2f}s"))

        for track_id, reason in to_remove:
            self.remove_track(track_id=track_id, frame_id=frame_id, reason=reason)
        return self.active_tracks

    @property
    def active_tracks(self) -> list[TrackRecord]:
        """Return all active and held tracks ordered deterministically by track_id."""
        return [self._tracks[tid] for tid in sorted(self._tracks.keys())]

    def remove_track(self, track_id: int, frame_id: int, reason: str) -> None:
        """Close a track (transitioning logically back to MONITORING) and remove it."""
        track = self._tracks.pop(track_id, None)
        if track is not None:
            prev_state = track.state
            track.state = TrackState.MONITORING
            logger.debug(
                "Track closed -> MONITORING",
                extra={
                    "frame_id": frame_id,
                    "track_id": track_id,
                    "prev_state": prev_state.value,
                    "reason": reason,
                },
            )

    def handle_nuc_freeze(self, frame_id: int, mono_ts: float) -> list[TrackRecord]:
        """Hold all active tracks during NUC shutter pause without aging lost timers."""
        for track in self._tracks.values():
            if not track.nuc_frozen:
                track.nuc_frozen = True
                track.nuc_freeze_started_ts = mono_ts
            track.last_update_ts = mono_ts

        logger.debug(
            "NUC_FREEZE hold active tracks=%d",
            len(self._tracks),
            extra={"frame_id": frame_id, "held_tracks": len(self._tracks)},
        )
        return self.active_tracks

    def update(
        self,
        batch: DetectionBatch,
        sensor_status: SensorStatus | None = None,
        gmc_shift: tuple[float, float] | None = None,
        gmc_affine: NDArray[np.float64] | None = None,
        nuc_freeze: bool = False,
    ) -> list[TrackRecord]:
        """Update tracker state for one frame using Byte-style two-stage IoU association.

        Stationary targets (zero velocity) are never penalized or dropped as long as
        detections continue to arrive; tracks close only after exceeding lost_hold_sec
        measured strictly via mono_ts.
        """
        effective_status = sensor_status if sensor_status is not None else batch.sensor_status
        if nuc_freeze or effective_status == SensorStatus.NUC_FREEZE:
            return self.handle_nuc_freeze(frame_id=batch.frame_id, mono_ts=batch.mono_ts)

        mono_ts = batch.mono_ts
        frame_id = batch.frame_id

        # 1. Resume from NUC_FREEZE if needed and predict Kalman state for all tracks.
        for track in self._tracks.values():
            if track.nuc_frozen:
                pause_start = (
                    track.nuc_freeze_started_ts
                    if track.nuc_freeze_started_ts is not None
                    else mono_ts
                )
                pause_dur = max(0.0, mono_ts - pause_start)
                if track.lost_since_ts is not None:
                    track.nuc_paused_duration_sec += pause_dur
                track.nuc_grace_until_ts = mono_ts + self._config.tracking.nuc_hold_extra_sec
                track.nuc_frozen = False
                track.nuc_freeze_started_ts = None
                track.last_update_ts = mono_ts
                # Do not extrapolate across shutter pause: keep predicted box anchored.
                dt = 0.0
            else:
                dt = min(
                    max(0.0, mono_ts - track.last_update_ts),
                    self._params.max_predict_dt_sec,
                )
                track.last_update_ts = mono_ts

            track.kalman.predict(dt)
            if gmc_shift is not None or gmc_affine is not None:
                track.kalman.apply_gmc(shift_xy=gmc_shift, affine_2x3=gmc_affine)

        # 2. Merge same-frame overlapping THERMAL + RGB detections.
        merged_dets = merge_dual_channel_detections(
            detections=batch.detections,
            cross_channel_iou_threshold=self._params.cross_channel_iou_threshold,
            matching_method=self._params.matching_method,
        )

        high_thresh = (
            self._params.high_conf_threshold
            if self._params.high_conf_threshold is not None
            else self._config.tracking.t1_candidate_threshold
        )
        high_dets = [d for d in merged_dets if d.assoc_conf >= high_thresh]
        low_dets = [
            d
            for d in merged_dets
            if self._params.low_conf_threshold <= d.assoc_conf < high_thresh
        ]

        # Partition existing tracks into confirmed/lost pool vs candidate pool.
        confirmed_pool: list[TrackRecord] = []
        candidate_pool: list[TrackRecord] = []
        for track in self.active_tracks:
            if track.state == TrackState.CANDIDATE:
                candidate_pool.append(track)
            else:
                confirmed_pool.append(track)

        matched_track_ids: set[int] = set()

        # 3. Byte Stage 1: match confirmed/lost tracks with high-confidence detections.
        matches_s1, unm_conf_idx, unm_high_idx = associate_iou(
            [t.bbox_xyxy for t in confirmed_pool],
            [d.bbox_xyxy for d in high_dets],
            iou_threshold=self._params.match_iou_threshold,
            method=self._params.matching_method,
        )
        for ti, di in matches_s1:
            track = confirmed_pool[ti]
            self._apply_match(track, high_dets[di], mono_ts)
            matched_track_ids.add(track.track_id)

        # 4. Byte Stage 2: match remaining active (non-lost) confirmed tracks with low-conf dets.
        still_active_conf = [
            confirmed_pool[i]
            for i in unm_conf_idx
            if confirmed_pool[i].state in (TrackState.TRACKING, TrackState.VERIFIED)
        ]
        if still_active_conf and low_dets:
            matches_s2, _, _ = associate_iou(
                [t.bbox_xyxy for t in still_active_conf],
                [d.bbox_xyxy for d in low_dets],
                iou_threshold=self._params.low_match_iou_threshold,
                method=self._params.matching_method,
            )
            for ti, di in matches_s2:
                track = still_active_conf[ti]
                self._apply_match(track, low_dets[di], mono_ts)
                matched_track_ids.add(track.track_id)

        # 5. Match candidate tracks with remaining high-confidence detections.
        rem_high_dets = [high_dets[i] for i in unm_high_idx]
        if candidate_pool and rem_high_dets:
            matches_cand, _, unm_rem_high_idx = associate_iou(
                [t.bbox_xyxy for t in candidate_pool],
                [d.bbox_xyxy for d in rem_high_dets],
                iou_threshold=self._params.candidate_iou_threshold,
                method=self._params.matching_method,
            )
            for ti, di in matches_cand:
                track = candidate_pool[ti]
                self._apply_match(track, rem_high_dets[di], mono_ts)
                matched_track_ids.add(track.track_id)
            unmatched_new_dets = [rem_high_dets[i] for i in unm_rem_high_idx]
        else:
            unmatched_new_dets = rem_high_dets

        # 6. Mark unmatched tracks as LOST or expire them if lost timeout exceeded.
        to_remove: list[tuple[int, str]] = []
        for track in self.active_tracks:
            if track.track_id in matched_track_ids:
                continue

            track.misses += 1
            track.consecutive_hits = 0
            if track.lost_since_ts is None:
                track.lost_since_ts = mono_ts
                track.nuc_paused_duration_sec = 0.0

            if track.state in (TrackState.TRACKING, TrackState.VERIFIED):
                logger.debug(
                    "Track transitioned %s -> LOST",
                    track.state.value,
                    extra={"frame_id": frame_id, "track_id": track.track_id},
                )
                track.state = TrackState.LOST

            lost_elapsed = max(
                0.0,
                (mono_ts - track.lost_since_ts) - track.nuc_paused_duration_sec,
            )
            base_lost_hold = self._effective_lost_hold_sec()
            if track.state == TrackState.CANDIDATE:
                max_hold = min(
                    self._params.candidate_max_lost_sec,
                    base_lost_hold,
                )
            else:
                max_hold = base_lost_hold
                if (
                    track.nuc_grace_until_ts is not None
                    and mono_ts <= track.nuc_grace_until_ts
                ):
                    max_hold += self._config.tracking.nuc_hold_extra_sec

            if lost_elapsed > max_hold:
                to_remove.append((track.track_id, f"lost_timeout_{lost_elapsed:.2f}s"))

        for track_id, reason in to_remove:
            self.remove_track(track_id=track_id, frame_id=frame_id, reason=reason)

        # 7. Spawn new CANDIDATE tracks from remaining unmatched high-confidence detections.
        for det in unmatched_new_dets:
            self._create_candidate(det, mono_ts, frame_id)

        return self.active_tracks

    def _apply_match(
        self,
        track: TrackRecord,
        det: MergedDetection,
        mono_ts: float,
    ) -> None:
        track.kalman.update(det.bbox_xyxy)
        track.record_observation(det.bbox_xyxy)
        track.class_name = det.class_name
        track.thermal_conf = det.thermal_conf
        track.rgb_conf = det.rgb_conf
        track.last_seen_ts = mono_ts
        track.lost_since_ts = None
        track.nuc_paused_duration_sec = 0.0
        track.hits += 1
        track.consecutive_hits += 1
        track.misses = 0

    def _create_candidate(
        self,
        det: MergedDetection,
        mono_ts: float,
        frame_id: int,
    ) -> TrackRecord:
        if self._id_allocator is not None:
            track_id = self._id_allocator()
        else:
            track_id = self._next_track_id
            self._next_track_id += 1
        kf = KalmanBBoxFilter(
            initial_bbox=det.bbox_xyxy,
            std_weight_position=self._params.std_weight_position,
            std_weight_velocity=self._params.std_weight_velocity,
        )
        track = TrackRecord(
            track_id=track_id,
            state=TrackState.CANDIDATE,
            kalman=kf,
            class_name=det.class_name,
            created_ts=mono_ts,
            last_seen_ts=mono_ts,
            last_update_ts=mono_ts,
            thermal_conf=det.thermal_conf,
            rgb_conf=det.rgb_conf,
            center_history=deque(maxlen=self._params.history_length),
            area_history=deque(maxlen=self._params.history_length),
        )
        track.record_observation(det.bbox_xyxy)
        self._tracks[track_id] = track
        logger.debug(
            "Track created MONITORING -> CANDIDATE",
            extra={"frame_id": frame_id, "track_id": track_id},
        )
        return track
