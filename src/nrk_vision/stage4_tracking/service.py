"""Facade service for Stage 4: tracking, verification, FP filtering, and spatial binding."""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

from nrk_vision.core.config import AppConfig
from nrk_vision.core.contracts import (
    DetectionBatch,
    TrackEvent,
    TrackFeedback,
)
from nrk_vision.core.enums import SensorStatus, TrackState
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


class Stage4TrackerService:
    """Orchestrates BoT-SORT tracking, FP filtering, multi-sensor fusion, and spatial outputs."""

    def __init__(
        self,
        config: AppConfig,
        tracker_params: TrackerParams | None = None,
        fp_params: FPFilterParams | None = None,
        fusion_params: FusionParams | None = None,
        spatial_params: SpatialParams | None = None,
    ) -> None:
        self._config: AppConfig = config
        self._tracker: BoTSortTracker = BoTSortTracker(config=config, params=tracker_params)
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

    @property
    def tracker(self) -> BoTSortTracker:
        """Expose underlying tracker for inspection or direct NUC/GMC control."""
        return self._tracker

    def process(
        self,
        batch: DetectionBatch,
        sensor_status: SensorStatus | None = None,
        bg_anomaly_map: np.ndarray | None = None,
        gmc_shift: tuple[float, float] | None = None,
        gmc_affine: NDArray[np.float64] | None = None,
    ) -> tuple[list[TrackEvent], TrackFeedback]:
        """Process one detection batch and return Stage 4 TrackEvents and Stage 2 TrackFeedback."""
        effective_status = sensor_status if sensor_status is not None else batch.sensor_status
        frame_id = batch.frame_id
        mono_ts = batch.mono_ts

        if effective_status == SensorStatus.NUC_FREEZE:
            held_tracks = self._tracker.handle_nuc_freeze(frame_id=frame_id, mono_ts=mono_ts)
            return self._build_outputs(
                tracks=held_tracks,
                frame_id=frame_id,
                mono_ts=mono_ts,
                extra_flag="nuc_freeze_hold",
            )

        tracks = self._tracker.update(
            batch=batch,
            sensor_status=effective_status,
            gmc_shift=gmc_shift,
            gmc_affine=gmc_affine,
            nuc_freeze=False,
        )

        anomaly_f32: NDArray[np.float32] | None = None
        if bg_anomaly_map is not None:
            anomaly_f32 = np.asarray(bg_anomaly_map, dtype=np.float32)

        dropped_ids: list[int] = []

        for track in tracks:
            if track.misses > 0:
                # Track is currently LOST or unmatched; keep previous score/source until reacquired.
                continue

            distance_sector = self._spatial.estimate_distance_sector(track.bbox_xyxy)
            has_rgb = track.rgb_conf is not None and self._config.capture.rgb_enabled

            fp_assessment = self._fp_filter.assess(
                bbox_xyxy=track.bbox_xyxy,
                weather_mode=batch.weather_mode,
                distance_sector=distance_sector,
                speed_px_per_sec=track.kalman.speed_px_per_sec,
                center_history=track.center_history,
                area_history=track.area_history,
                has_rgb_confirmation=has_rgb,
                bg_anomaly_map=anomaly_f32,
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
            self._tracker.remove_track(track_id=tid, frame_id=frame_id, reason="below_t1")

        return self._build_outputs(
            tracks=self._tracker.active_tracks,
            frame_id=frame_id,
            mono_ts=mono_ts,
            extra_flag=None,
        )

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
            # e.g., HEAT without RGB confirmation: cap strictly at CANDIDATE (L1 at most).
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
        tracks: list[TrackRecord],
        frame_id: int,
        mono_ts: float,
        extra_flag: str | None,
    ) -> tuple[list[TrackEvent], TrackFeedback]:
        track_boxes = {track.track_id: track.bbox_xyxy for track in tracks}
        group_sizes = self._spatial.compute_group_sizes(track_boxes)

        events: list[TrackEvent] = []
        for track in tracks:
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
                    azimuth_deg=self._spatial.compute_azimuth_deg(track.bbox_xyxy),
                    distance_sector=self._spatial.estimate_distance_sector(track.bbox_xyxy),
                    duration_sec=max(0.0, mono_ts - track.created_ts),
                    group_size=group_sizes.get(track.track_id, 1),
                    flags=flags,
                )
            )

        feedback = TrackFeedback(
            frame_id=frame_id,
            active_boxes_xyxy=tuple(track.bbox_xyxy for track in tracks),
        )
        return events, feedback
