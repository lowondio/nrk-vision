"""Facade service for Stage 4: dual-zone tracking, H_inf^-1 projection, FP filtering, and fusion."""

from __future__ import annotations

import logging
import math
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from nrk_vision.core.config import AppConfig
from nrk_vision.core.contracts import (
    BBoxXYXY,
    Detection,
    DetectionBatch,
    TrackEvent,
    TrackFeedback,
)
from nrk_vision.core.enums import (
    CoordSpace,
    DetectionSource,
    DetectionZone,
    SensorStatus,
    TrackState,
)
from nrk_vision.stage4_tracking.fp_filters import (
    FalsePositiveFilter,
    FPAssessment,
    FPFilterParams,
)
from nrk_vision.stage4_tracking.fusion import (
    FusionParams,
    FusionResult,
    SensorFusionScorer,
)
from nrk_vision.stage4_tracking.spatial import SpatialAnalyzer, SpatialParams
from nrk_vision.stage4_tracking.tracker import BoTSortTracker, TrackerParams, TrackRecord

logger = logging.getLogger(__name__)


@runtime_checkable
class RgbToThermalProjectorProtocol(Protocol):
    """DI protocol for projecting 4K RGB central-zone boxes into 640x512 thermal via H_inf^-1."""

    def project_rgb_box_to_thermal(
        self,
        rgb_bbox_xyxy: BBoxXYXY,
        *,
        rgb_shape: tuple[int, int] | None = None,
        thermal_shape: tuple[int, int] | None = None,
        allow_pinhole_fallback: bool = True,
    ) -> Any:
        """Return a projection result exposing ``bbox_xyxy`` and ``is_valid``."""
        ...


class Stage4TrackerService:
    """Orchestrates unified central BoT-SORT, flank RGB BoT-SORT, FP filters, and fusion."""

    def __init__(
        self,
        config: AppConfig,
        tracker_params: TrackerParams | None = None,
        fp_params: FPFilterParams | None = None,
        fusion_params: FusionParams | None = None,
        spatial_params: SpatialParams | None = None,
        *,
        flank_tracker_params: TrackerParams | None = None,
        rgb_to_thermal_projector: RgbToThermalProjectorProtocol | None = None,
    ) -> None:
        self._config: AppConfig = config
        self._next_global_track_id: int = 1
        self._rgb_to_thermal_projector = rgb_to_thermal_projector

        self._tracker: BoTSortTracker = BoTSortTracker(
            config=config,
            params=tracker_params,
            id_allocator=self._allocate_track_id,
        )

        eff_flank_params = flank_tracker_params or TrackerParams(
            candidate_max_lost_sec=config.rgb_pipeline.flank_candidate_max_lost_sec,
            lost_hold_sec_override=config.rgb_pipeline.flank_lost_hold_sec,
            max_predict_dt_sec=1.5,
        )
        self._flank_tracker: BoTSortTracker = BoTSortTracker(
            config=config,
            params=eff_flank_params,
            id_allocator=self._allocate_track_id,
        )

        self._fp_filter: FalsePositiveFilter = FalsePositiveFilter(
            config=config,
            params=fp_params,
        )
        self._fusion: SensorFusionScorer = SensorFusionScorer(
            config=config,
            params=fusion_params,
        )
        self._spatial: SpatialAnalyzer = SpatialAnalyzer(
            config=config,
            params=spatial_params,
        )

    def _allocate_track_id(self) -> int:
        tid = self._next_global_track_id
        self._next_global_track_id += 1
        return tid

    @property
    def tracker(self) -> BoTSortTracker:
        """Expose main central/thermal tracker for inspection or direct NUC/GMC control."""
        return self._tracker

    @property
    def flank_tracker(self) -> BoTSortTracker:
        """Expose dedicated 4K RGB flank BoT-SORT tracker."""
        return self._flank_tracker

    @property
    def spatial(self) -> SpatialAnalyzer:
        """Expose dual-space spatial analyzer (thermal 46.2 deg & RGB 86 deg)."""
        return self._spatial

    def _pinhole_rgb_to_thermal(
        self,
        rgb_bbox_xyxy: BBoxXYXY,
        rgb_shape: tuple[int, int],
    ) -> BBoxXYXY | None:
        """Deterministic pinhole FOV inverse projection fallback when no projector is injected."""
        rgb_h, rgb_w = rgb_shape
        th_w = float(self._config.capture.thermal_width)
        th_h = float(self._config.capture.thermal_height)
        f_th_x = (0.5 * th_w) / max(
            math.tan(math.radians(self._config.capture.thermal_fov_h_deg * 0.5)), 1e-6
        )
        f_th_y = (0.5 * th_h) / max(
            math.tan(math.radians(self._config.capture.thermal_fov_v_deg * 0.5)), 1e-6
        )
        f_rgb_x = (0.5 * float(rgb_w)) / max(
            math.tan(math.radians(self._config.capture.rgb_fov_h_deg * 0.5)), 1e-6
        )
        f_rgb_y = f_rgb_x

        sx = f_th_x / max(f_rgb_x, 1e-6)
        sy = f_th_y / max(f_rgb_y, 1e-6)
        cx_rgb = 0.5 * float(rgb_w)
        cy_rgb = 0.5 * float(rgb_h)
        cx_th = 0.5 * th_w
        cy_th = 0.5 * th_h

        x1, y1, x2, y2 = rgb_bbox_xyxy
        tx1 = float(np.clip(cx_th + (x1 - cx_rgb) * sx, 0.0, th_w))
        ty1 = float(np.clip(cy_th + (y1 - cy_rgb) * sy, 0.0, th_h))
        tx2 = float(np.clip(cx_th + (x2 - cx_rgb) * sx, 0.0, th_w))
        ty2 = float(np.clip(cy_th + (y2 - cy_rgb) * sy, 0.0, th_h))
        if (tx2 - tx1) < 1.0 or (ty2 - ty1) < 1.0:
            return None
        return (tx1, ty1, tx2, ty2)

    def _project_center_rgb_to_thermal(
        self,
        det: Detection,
        rgb_shape: tuple[int, int],
    ) -> Detection | None:
        """Map a central-zone 4K RGB detection into 640x512 thermal coordinates via H_inf^-1."""
        if det.coord_space is CoordSpace.THERMAL:
            return det

        th_shape = (self._config.capture.thermal_height, self._config.capture.thermal_width)
        if self._rgb_to_thermal_projector is not None:
            proj = self._rgb_to_thermal_projector.project_rgb_box_to_thermal(
                det.bbox_xyxy,
                rgb_shape=rgb_shape,
                thermal_shape=th_shape,
                allow_pinhole_fallback=True,
            )
            if not getattr(proj, "is_valid", False):
                return None
            mapped_box: BBoxXYXY = proj.bbox_xyxy
        else:
            fallback = self._pinhole_rgb_to_thermal(det.bbox_xyxy, rgb_shape)
            if fallback is None:
                return None
            mapped_box = fallback

        return Detection(
            bbox_xyxy=mapped_box,
            confidence=det.confidence,
            source=det.source,
            class_name=det.class_name,
            zone=DetectionZone.CENTER,
            coord_space=CoordSpace.THERMAL,
        )

    def _partition_detections(
        self,
        batch: DetectionBatch,
        rgb_shape: tuple[int, int],
    ) -> tuple[list[Detection], list[Detection]]:
        """Split batch into thermal-space central detections and 4K RGB flank detections."""
        center_dets: list[Detection] = []
        flank_dets: list[Detection] = []

        for det in batch.detections:
            if det.source is DetectionSource.RGB and det.zone is DetectionZone.FLANK:
                if self._config.rgb_pipeline.flanks_enabled:
                    flank_dets.append(det)
                continue

            if det.source is DetectionSource.RGB and det.coord_space is CoordSpace.RGB_4K:
                projected = self._project_center_rgb_to_thermal(det, rgb_shape)
                if projected is not None:
                    center_dets.append(projected)
                continue

            center_dets.append(det)

        return center_dets, flank_dets

    def process(
        self,
        batch: DetectionBatch,
        sensor_status: SensorStatus | None = None,
        bg_anomaly_map: np.ndarray | None = None,
        gmc_shift: tuple[float, float] | None = None,
        gmc_affine: NDArray[np.float64] | None = None,
        *,
        rgb_shape: tuple[int, int] | None = None,
    ) -> tuple[list[TrackEvent], TrackFeedback]:
        """Process one detection batch and return Stage 4 TrackEvents and Stage 2/3 Feedback."""
        effective_status = sensor_status if sensor_status is not None else batch.sensor_status
        frame_id = batch.frame_id
        mono_ts = batch.mono_ts
        eff_rgb_shape = (
            rgb_shape
            if rgb_shape is not None
            else (self._config.rgb_pipeline.rgb_height, self._config.rgb_pipeline.rgb_width)
        )

        if effective_status == SensorStatus.NUC_FREEZE:
            held_tracks = self._tracker.handle_nuc_freeze(frame_id=frame_id, mono_ts=mono_ts)
            flank_tracks = self._flank_tracker.expire_stale_tracks(
                frame_id=frame_id,
                mono_ts=mono_ts,
            )
            return self._build_outputs(
                center_tracks=held_tracks,
                flank_tracks=flank_tracks,
                frame_id=frame_id,
                mono_ts=mono_ts,
                rgb_width=float(eff_rgb_shape[1]),
                extra_flag="nuc_freeze_hold",
            )

        center_dets, flank_dets = self._partition_detections(batch, eff_rgb_shape)
        anomaly_f32: NDArray[np.float32] | None = None
        if bg_anomaly_map is not None:
            anomaly_f32 = np.asarray(bg_anomaly_map, dtype=np.float32)

        # 1. Unified main central/thermal tracker (640x512 space).
        center_batch = DetectionBatch(
            frame_id=frame_id,
            mono_ts=mono_ts,
            detections=tuple(center_dets),
            weather_mode=batch.weather_mode,
            sensor_status=effective_status,
            rgb_ran=batch.rgb_ran,
            rgb_flank_ran=False,
            daylight_phase=batch.daylight_phase,
            rgb_sleeping=batch.rgb_sleeping,
        )
        center_tracks = self._tracker.update(
            batch=center_batch,
            sensor_status=effective_status,
            gmc_shift=gmc_shift,
            gmc_affine=gmc_affine,
            nuc_freeze=False,
        )
        self._score_and_advance_tracks(
            tracker=self._tracker,
            tracks=center_tracks,
            batch=batch,
            effective_status=effective_status,
            anomaly_f32=anomaly_f32,
            zone=DetectionZone.CENTER,
            coord_space=CoordSpace.THERMAL,
            required_confirm_override=None,
        )

        # 2. Separate event-driven Flank RGB tracker (4K RGB space, updated only when RGB ran).
        if self._config.rgb_pipeline.flanks_enabled and (batch.rgb_flank_ran or flank_dets):
            flank_batch = DetectionBatch(
                frame_id=frame_id,
                mono_ts=mono_ts,
                detections=tuple(flank_dets),
                weather_mode=batch.weather_mode,
                sensor_status=effective_status,
                rgb_ran=True,
                rgb_flank_ran=True,
                daylight_phase=batch.daylight_phase,
                rgb_sleeping=batch.rgb_sleeping,
            )
            flank_tracks = self._flank_tracker.update(
                batch=flank_batch,
                sensor_status=effective_status,
                gmc_shift=None,
                gmc_affine=None,
                nuc_freeze=False,
            )
            self._score_and_advance_tracks(
                tracker=self._flank_tracker,
                tracks=flank_tracks,
                batch=batch,
                effective_status=effective_status,
                anomaly_f32=None,
                zone=DetectionZone.FLANK,
                coord_space=CoordSpace.RGB_4K,
                required_confirm_override=self._config.rgb_pipeline.burst_confirm_frames,
            )
        else:
            # On thermal-only frames, keep active flank burst candidates alive; expire only stale.
            self._flank_tracker.expire_stale_tracks(frame_id=frame_id, mono_ts=mono_ts)

        return self._build_outputs(
            center_tracks=self._tracker.active_tracks,
            flank_tracks=self._flank_tracker.active_tracks,
            frame_id=frame_id,
            mono_ts=mono_ts,
            rgb_width=float(eff_rgb_shape[1]),
            extra_flag=None,
        )

    def _score_and_advance_tracks(
        self,
        *,
        tracker: BoTSortTracker,
        tracks: list[TrackRecord],
        batch: DetectionBatch,
        effective_status: SensorStatus,
        anomaly_f32: NDArray[np.float32] | None,
        zone: DetectionZone,
        coord_space: CoordSpace,
        required_confirm_override: int | None,
    ) -> None:
        frame_id = batch.frame_id
        dropped_ids: list[int] = []

        for track in tracks:
            if track.misses > 0:
                continue

            distance_sector = self._spatial.estimate_distance_sector(
                track.bbox_xyxy,
                coord_space=coord_space,
            )
            has_rgb = (
                track.rgb_conf is not None
                and self._config.capture.rgb_enabled
                and not batch.rgb_sleeping
            )

            fp_assessment = self._fp_filter.assess(
                bbox_xyxy=track.bbox_xyxy,
                weather_mode=batch.weather_mode,
                distance_sector=distance_sector,
                speed_px_per_sec=track.kalman.speed_px_per_sec,
                center_history=track.center_history,
                area_history=track.area_history,
                has_rgb_confirmation=has_rgb,
                bg_anomaly_map=anomaly_f32,
                coord_space=coord_space,
                required_confirm_override=required_confirm_override,
            )

            fusion_result = self._fusion.score(
                thermal_conf=track.thermal_conf,
                rgb_conf=track.rgb_conf,
                weather_mode=batch.weather_mode,
                sensor_status=effective_status,
                class_name=track.class_name,
                fp_score_multiplier=fp_assessment.score_multiplier,
                fp_passed=fp_assessment.passed,
                extra_flags=fp_assessment.flags,
                zone=zone,
                rgb_sleeping=batch.rgb_sleeping,
            )

            track.last_integral_score = fusion_result.integral_score
            track.last_source = fusion_result.source
            track.last_flags = fusion_result.flags

            if track.hits == 1 and fusion_result.integral_score < fusion_result.effective_t1:
                dropped_ids.append(track.track_id)
                continue

            self._update_track_lifecycle(
                track=track,
                fp_assessment=fp_assessment,
                fusion_result=fusion_result,
                frame_id=frame_id,
            )

        for tid in dropped_ids:
            tracker.remove_track(track_id=tid, frame_id=frame_id, reason="below_t1")

    def _update_track_lifecycle(
        self,
        track: TrackRecord,
        fp_assessment: FPAssessment,
        fusion_result: FusionResult,
        frame_id: int,
    ) -> None:
        """Advance track state machine: CANDIDATE -> TRACKING <-> LOST -> VERIFIED."""
        prev_state = track.state

        if fusion_result.max_allowed_state == TrackState.CANDIDATE:
            # e.g., daytime HEAT without RGB confirmation: cap strictly at CANDIDATE (L1 at most).
            track.state = TrackState.CANDIDATE
            if prev_state != track.state:
                logger.info(
                    "Track capped %s -> CANDIDATE (RGB required)",
                    prev_state.value,
                    extra={"frame_id": frame_id, "track_id": track.track_id},
                )
            return

        if track.state == TrackState.LOST:
            if track.was_verified and fusion_result.can_verify:
                track.state = TrackState.VERIFIED
            elif track.was_tracking and fp_assessment.passed:
                track.state = TrackState.TRACKING
            else:
                track.state = TrackState.CANDIDATE
            logger.info(
                "Track reacquired LOST -> %s",
                track.state.value,
                extra={"frame_id": frame_id, "track_id": track.track_id},
            )

        if (
            track.state == TrackState.CANDIDATE
            and fp_assessment.passed
            and track.hits >= fp_assessment.required_confirm_frames
            and fusion_result.integral_score >= fusion_result.effective_t1
        ):
            track.state = TrackState.TRACKING
            track.was_tracking = True

        if track.state == TrackState.TRACKING:
            if fusion_result.can_verify:
                track.state = TrackState.VERIFIED
                track.was_verified = True
                track.was_tracking = True
        elif track.state == TrackState.VERIFIED:
            if not fp_assessment.passed:
                track.state = TrackState.CANDIDATE
            elif fusion_result.integral_score < fusion_result.effective_t1:
                track.state = TrackState.TRACKING

        if track.state != prev_state:
            logger.info(
                "Track state %s -> %s (score=%.3f, hits=%d)",
                prev_state.value,
                track.state.value,
                fusion_result.integral_score,
                track.hits,
                extra={"frame_id": frame_id, "track_id": track.track_id},
            )

    def _build_outputs(
        self,
        *,
        center_tracks: list[TrackRecord],
        flank_tracks: list[TrackRecord],
        frame_id: int,
        mono_ts: float,
        rgb_width: float,
        extra_flag: str | None,
    ) -> tuple[list[TrackEvent], TrackFeedback]:
        center_boxes = {track.track_id: track.bbox_xyxy for track in center_tracks}
        center_groups = self._spatial.compute_group_sizes(
            center_boxes,
            coord_space=CoordSpace.THERMAL,
        )

        flank_boxes = {track.track_id: track.bbox_xyxy for track in flank_tracks}
        flank_groups = self._spatial.compute_group_sizes(
            flank_boxes,
            coord_space=CoordSpace.RGB_4K,
        )

        events: list[TrackEvent] = []
        for track in center_tracks:
            flags = track.last_flags
            if extra_flag is not None and extra_flag not in flags:
                flags = (*flags, extra_flag)
            events.append(
                TrackEvent(
                    track_id=track.track_id,
                    state=track.state,
                    bbox_xyxy=track.bbox_xyxy,
                    integral_score=track.last_integral_score,
                    source=track.last_source,
                    azimuth_deg=self._spatial.compute_azimuth_deg(
                        track.bbox_xyxy,
                        coord_space=CoordSpace.THERMAL,
                    ),
                    distance_sector=self._spatial.estimate_distance_sector(
                        track.bbox_xyxy,
                        coord_space=CoordSpace.THERMAL,
                    ),
                    duration_sec=max(0.0, mono_ts - track.created_ts),
                    group_size=center_groups.get(track.track_id, 1),
                    flags=flags,
                    zone=DetectionZone.CENTER,
                    coord_space=CoordSpace.THERMAL,
                )
            )

        for track in flank_tracks:
            flags = track.last_flags
            if "rgb_only_flank" not in flags:
                flags = (*flags, "rgb_only_flank")
            events.append(
                TrackEvent(
                    track_id=track.track_id,
                    state=track.state,
                    bbox_xyxy=track.bbox_xyxy,
                    integral_score=track.last_integral_score,
                    source=DetectionSource.RGB,
                    azimuth_deg=self._spatial.compute_azimuth_deg(
                        track.bbox_xyxy,
                        coord_space=CoordSpace.RGB_4K,
                        image_width=rgb_width,
                    ),
                    distance_sector=self._spatial.estimate_distance_sector(
                        track.bbox_xyxy,
                        coord_space=CoordSpace.RGB_4K,
                    ),
                    duration_sec=max(0.0, mono_ts - track.created_ts),
                    group_size=flank_groups.get(track.track_id, 1),
                    flags=flags,
                    zone=DetectionZone.FLANK,
                    coord_space=CoordSpace.RGB_4K,
                )
            )

        # Feed ONLY thermal-space boxes back to Stage 2 MOG2 and Stage 3 Mode 1.
        candidate_boxes = tuple(
            track.bbox_xyxy for track in center_tracks if track.state is TrackState.CANDIDATE
        )
        feedback = TrackFeedback(
            frame_id=frame_id,
            active_boxes_xyxy=tuple(track.bbox_xyxy for track in center_tracks),
            candidate_boxes_xyxy=candidate_boxes,
        )
        return events, feedback
