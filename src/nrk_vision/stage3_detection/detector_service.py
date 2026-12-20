"""Stage 3 Detection facade orchestrating thermal inference and 3-mode 4K RGB detection."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from types import TracebackType

import numpy as np

from nrk_vision.core.config import DetectionConfig, RgbPipelineConfig, TrackingConfig
from nrk_vision.core.contracts import (
    AnomalyMap,
    BBoxXYXY,
    Detection,
    DetectionBatch,
    FrameArray,
    PreprocessOutput,
)
from nrk_vision.core.enums import (
    CoordSpace,
    DaylightPhase,
    DetectionSource,
    DetectionZone,
    SensorStatus,
    WeatherMode,
)
from nrk_vision.stage3_detection.base import (
    BaseDetector,
    RgbTilerProtocol,
    RgbZoneClassifierProtocol,
    RoiCropperProtocol,
)
from nrk_vision.stage3_detection.tile_fusion import (
    compute_iou,
    crop_4k_native_window,
    map_window_detection_to_4k,
    merge_tile_detections,
)
from nrk_vision.stage3_detection.yolo_rgb import RgbRoiDetector

logger = logging.getLogger(__name__)

_ADVERSE_RGB_WEATHER_MODES: frozenset[WeatherMode] = frozenset(
    {WeatherMode.HEAT, WeatherMode.PRECIPITATION}
)
_MODE1_CLUTTER_WEATHER_MODES: frozenset[WeatherMode] = frozenset(
    {WeatherMode.HEAT, WeatherMode.PRECIPITATION, WeatherMode.LOW_VISIBILITY}
)


def _bbox_height(bbox_xyxy: BBoxXYXY) -> float:
    return max(0.0, bbox_xyxy[3] - bbox_xyxy[1])


def _as_rgb_detection(
    det: Detection,
    *,
    zone: DetectionZone = DetectionZone.CENTER,
    coord_space: CoordSpace | None = None,
) -> Detection:
    eff_space = det.coord_space if coord_space is None else coord_space
    if (
        det.source is DetectionSource.RGB
        and det.zone is zone
        and det.coord_space is eff_space
    ):
        return det
    return Detection(
        bbox_xyxy=det.bbox_xyxy,
        confidence=det.confidence,
        source=DetectionSource.RGB,
        class_name=det.class_name,
        zone=zone,
        coord_space=eff_space,
    )


def _sample_bg_anomaly(
    bbox_xyxy: BBoxXYXY,
    bg_anomaly_map: AnomalyMap,
    thermal_shape: tuple[int, int] | None = None,
) -> float:
    if bg_anomaly_map.ndim != 2 or bg_anomaly_map.size == 0:
        return 0.0
    map_h, map_w = bg_anomaly_map.shape
    if thermal_shape is not None and thermal_shape[0] > 0 and thermal_shape[1] > 0:
        th_h, th_w = thermal_shape
    else:
        th_h, th_w = map_h, map_w

    scale_x = map_w / max(float(th_w), 1.0)
    scale_y = map_h / max(float(th_h), 1.0)
    x1, y1, x2, y2 = bbox_xyxy
    ix1 = max(0, min(map_w - 1, int(math.floor(x1 * scale_x))))
    iy1 = max(0, min(map_h - 1, int(math.floor(y1 * scale_y))))
    ix2 = max(ix1 + 1, min(map_w, int(math.ceil(x2 * scale_x))))
    iy2 = max(iy1 + 1, min(map_h, int(math.ceil(y2 * scale_y))))

    roi = bg_anomaly_map[iy1:iy2, ix1:ix2]
    if roi.size == 0:
        return 0.0
    return float(np.mean(roi))


@dataclass(slots=True)
class _RgbBurstTarget:
    """Active Mode 3 local 4K native ROI confirmation burst target."""

    bbox_xyxy: BBoxXYXY
    zone: DetectionZone
    remaining_frames: int
    next_due_mono_ts: float
    expires_mono_ts: float
    consecutive_misses: int = 0


class Stage3Detector:
    """Facade for Stage 3 thermal and 3-mode auxiliary 4K RGB person detection."""

    def __init__(
        self,
        config: DetectionConfig,
        thermal_detector: BaseDetector,
        rgb_detector: BaseDetector | None = None,
        roi_cropper: RoiCropperProtocol | None = None,
        *,
        anchor_roi_to_thermal: bool = True,
        rgb_config: RgbPipelineConfig | None = None,
        tracking_config: TrackingConfig | None = None,
        rgb_tiler: RgbTilerProtocol | None = None,
        zone_classifier: RgbZoneClassifierProtocol | None = None,
    ) -> None:
        self._config = config
        self._rgb_config = rgb_config
        self._effective_rgb_config = rgb_config or RgbPipelineConfig()
        self._tracking_config = tracking_config or TrackingConfig()
        self._thermal_detector = thermal_detector
        self._rgb_detector = rgb_detector
        self._roi_cropper = roi_cropper
        self._rgb_tiler = rgb_tiler
        self._zone_classifier = zone_classifier
        self._anchor_roi_to_thermal = anchor_roi_to_thermal

        self._last_rgb_check_mono_ts: float | None = None
        self._last_heat_scan_mono_ts: float | None = None
        self._burst_targets: list[_RgbBurstTarget] = []

    @property
    def last_rgb_check_mono_ts(self) -> float | None:
        """Last monotonic timestamp when the periodic Mode 3 RGB timer initialized or fired."""
        return self._last_rgb_check_mono_ts

    @property
    def last_heat_scan_mono_ts(self) -> float | None:
        """Last monotonic timestamp when a Mode 2 HEAT tiled scan executed."""
        return self._last_heat_scan_mono_ts

    @property
    def active_burst_count(self) -> int:
        """Number of currently scheduled Mode 3 local 4K ROI confirmation burst targets."""
        return len(self._burst_targets)

    def warmup(self) -> None:
        """Warm up configured thermal and optional RGB detectors."""
        self._thermal_detector.warmup()
        if self._rgb_detector is not None:
            self._rgb_detector.warmup()

    def close(self) -> None:
        """Release configured thermal and optional RGB detectors."""
        self._thermal_detector.close()
        if self._rgb_detector is not None:
            self._rgb_detector.close()

    def __enter__(self) -> Stage3Detector:
        self.warmup()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def _periodic_interval_sec(self) -> float:
        if self._rgb_config is not None:
            return self._rgb_config.periodic_scan_sec
        return self._config.rgb_periodic_check_sec

    def _is_periodic_rgb_due(self, mono_ts: float) -> bool:
        if self._last_rgb_check_mono_ts is None:
            self._last_rgb_check_mono_ts = mono_ts
            return False

        elapsed = mono_ts - self._last_rgb_check_mono_ts
        if elapsed < 0.0:
            # Handle replay loop or monotonic reset safely without false triggers.
            self._last_rgb_check_mono_ts = mono_ts
            self._last_heat_scan_mono_ts = None
            self._burst_targets.clear()
            return False

        return elapsed >= self._periodic_interval_sec()

    def _is_heat_scan_due(self, mono_ts: float) -> bool:
        if self._last_heat_scan_mono_ts is None:
            return True
        elapsed = mono_ts - self._last_heat_scan_mono_ts
        if elapsed < 0.0:
            self._last_heat_scan_mono_ts = None
            return True
        return elapsed >= self._effective_rgb_config.heat_scan_interval_sec

    def _classify_zone(
        self,
        rgb_bbox_xyxy: BBoxXYXY,
        rgb_shape: tuple[int, int],
    ) -> DetectionZone:
        if self._zone_classifier is not None:
            return self._zone_classifier.classify_rgb_zone(rgb_bbox_xyxy, rgb_shape)
        return DetectionZone.CENTER

    def _run_rgb_overview(self, rgb_frame: FrameArray, *, frame_id: int) -> list[Detection]:
        if self._rgb_detector is None:
            return []
        rgb_h, rgb_w = rgb_frame.shape[:2]
        raw = self._rgb_detector.detect(rgb_frame, frame_id=frame_id)
        out: list[Detection] = []
        for det in raw:
            zone = self._classify_zone(det.bbox_xyxy, (rgb_h, rgb_w))
            if zone is DetectionZone.FLANK and not self._effective_rgb_config.flanks_enabled:
                continue
            out.append(_as_rgb_detection(det, zone=zone, coord_space=det.coord_space))
        return out

    def _run_tiled_scan(self, rgb_frame: FrameArray, *, frame_id: int) -> list[Detection]:
        """Run full-frame modular RGB tiling, remap to 4K, fuse overlaps (NMS/WBF), tag zones."""
        if self._rgb_detector is None or self._rgb_tiler is None:
            return []

        rgb_h, rgb_w = rgb_frame.shape[:2]
        tiles = self._rgb_tiler.tile(rgb_frame)
        if not tiles:
            return []

        raw_4k: list[Detection] = []
        if isinstance(self._rgb_detector, RgbRoiDetector):
            raw_4k = self._rgb_detector.detect_tiles(
                tiles,
                rgb_shape=(rgb_h, rgb_w),
                frame_id=frame_id,
            )
        else:
            for tile in tiles:
                local_dets = self._rgb_detector.detect(tile.image, frame_id=frame_id)
                for det in local_dets:
                    global_box = tile.map_box_to_rgb(det.bbox_xyxy, clip_shape=(rgb_h, rgb_w))
                    raw_4k.append(
                        Detection(
                            bbox_xyxy=global_box,
                            confidence=det.confidence,
                            source=DetectionSource.RGB,
                            class_name=det.class_name,
                            zone=DetectionZone.CENTER,
                            coord_space=CoordSpace.RGB_4K,
                        )
                    )

        if not raw_4k:
            return []

        merged = merge_tile_detections(
            raw_4k,
            method=self._effective_rgb_config.merge_method,
            iou_threshold=self._effective_rgb_config.merge_iou_threshold,
        )

        classified: list[Detection] = []
        for det in merged:
            zone = self._classify_zone(det.bbox_xyxy, (rgb_h, rgb_w))
            if zone is DetectionZone.FLANK and not self._effective_rgb_config.flanks_enabled:
                continue
            classified.append(
                Detection(
                    bbox_xyxy=det.bbox_xyxy,
                    confidence=det.confidence,
                    source=DetectionSource.RGB,
                    class_name=det.class_name,
                    zone=zone,
                    coord_space=CoordSpace.RGB_4K,
                )
            )

        logger.debug(
            "Tiled RGB scan complete: frame_id=%d tiles=%d raw=%d merged=%d kept=%d method=%s",
            frame_id,
            len(tiles),
            len(raw_4k),
            len(merged),
            len(classified),
            self._effective_rgb_config.merge_method.value,
            extra={"frame_id": frame_id},
        )
        return classified

    def _schedule_burst_targets(
        self,
        detections: Sequence[Detection],
        *,
        mono_ts: float,
    ) -> None:
        """Schedule Mode 3 immediate local 4K ROI confirmation bursts (2-3 FPS for N frames)."""
        t1 = self._tracking_config.t1_candidate_threshold
        rgb_cfg = self._effective_rgb_config
        candidates = [
            det
            for det in detections
            if det.confidence >= t1
            and (det.zone is DetectionZone.CENTER or rgb_cfg.flanks_enabled)
        ]
        if not candidates:
            return

        candidates.sort(key=lambda d: d.confidence, reverse=True)
        burst_period = 1.0 / max(rgb_cfg.burst_fps, 1e-6)
        remaining = max(1, rgb_cfg.burst_confirm_frames)
        burst_ttl = remaining * burst_period + 2.0

        for det in candidates:
            updated_existing = False
            for existing in self._burst_targets:
                if compute_iou(existing.bbox_xyxy, det.bbox_xyxy) >= 0.20:
                    existing.bbox_xyxy = det.bbox_xyxy
                    existing.zone = det.zone
                    existing.remaining_frames = max(existing.remaining_frames, remaining)
                    existing.next_due_mono_ts = mono_ts + burst_period
                    existing.expires_mono_ts = mono_ts + burst_ttl
                    existing.consecutive_misses = 0
                    updated_existing = True
                    break

            if not updated_existing and len(self._burst_targets) < rgb_cfg.burst_max_targets:
                self._burst_targets.append(
                    _RgbBurstTarget(
                        bbox_xyxy=det.bbox_xyxy,
                        zone=det.zone,
                        remaining_frames=remaining,
                        next_due_mono_ts=mono_ts + burst_period,
                        expires_mono_ts=mono_ts + burst_ttl,
                    )
                )

    def _run_due_bursts(
        self,
        rgb_frame: FrameArray,
        *,
        mono_ts: float,
        frame_id: int,
    ) -> tuple[list[Detection], bool, bool]:
        """Execute due Mode 3 local native 4K ROI confirmation crops at burst_fps (2-3 FPS)."""
        if not self._burst_targets or self._rgb_detector is None:
            return [], False, False

        rgb_cfg = self._effective_rgb_config
        burst_period = 1.0 / max(rgb_cfg.burst_fps, 1e-6)
        rgb_h, rgb_w = rgb_frame.shape[:2]

        # Prune finished, expired, or lost burst targets.
        self._burst_targets = [
            t
            for t in self._burst_targets
            if t.remaining_frames > 0
            and mono_ts <= t.expires_mono_ts
            and t.consecutive_misses < 2
        ]
        if not self._burst_targets:
            return [], False, False

        due_targets = [t for t in self._burst_targets if mono_ts >= t.next_due_mono_ts]
        if not due_targets:
            return [], False, False

        emitted: list[Detection] = []
        flank_ran = False
        for target in due_targets:
            if target.zone is DetectionZone.FLANK:
                flank_ran = True

            window = crop_4k_native_window(
                rgb_frame,
                target.bbox_xyxy,
                window_size=rgb_cfg.mode1_roi_window_px,
                padding_ratio=rgb_cfg.burst_roi_padding_ratio,
            )
            target.remaining_frames -= 1
            target.next_due_mono_ts = mono_ts + burst_period

            if window is None:
                target.consecutive_misses += 1
                continue

            crop_img, src_box, sx, sy = window
            local_dets = self._rgb_detector.detect(crop_img, frame_id=frame_id)
            if not local_dets:
                target.consecutive_misses += 1
                continue

            remapped_crop_dets: list[Detection] = []
            for det in local_dets:
                mapped = map_window_detection_to_4k(
                    det,
                    src_box_xyxy=src_box,
                    scale_x=sx,
                    scale_y=sy,
                    rgb_shape=(rgb_h, rgb_w),
                    zone=target.zone,
                )
                zone = self._classify_zone(mapped.bbox_xyxy, (rgb_h, rgb_w))
                if zone is DetectionZone.FLANK and not rgb_cfg.flanks_enabled:
                    continue
                if zone is DetectionZone.FLANK:
                    flank_ran = True
                remapped_crop_dets.append(
                    Detection(
                        bbox_xyxy=mapped.bbox_xyxy,
                        confidence=mapped.confidence,
                        source=DetectionSource.RGB,
                        class_name=mapped.class_name,
                        zone=zone,
                        coord_space=CoordSpace.RGB_4K,
                    )
                )

            if remapped_crop_dets:
                best = max(remapped_crop_dets, key=lambda d: d.confidence)
                target.bbox_xyxy = best.bbox_xyxy
                target.zone = best.zone
                target.consecutive_misses = 0
                emitted.extend(remapped_crop_dets)
            else:
                target.consecutive_misses += 1

        # Clean up targets exhausted on this tick.
        self._burst_targets = [
            t
            for t in self._burst_targets
            if t.remaining_frames > 0 and t.consecutive_misses < 2
        ]

        if len(emitted) > 1:
            emitted = merge_tile_detections(
                emitted,
                method=rgb_cfg.merge_method,
                iou_threshold=rgb_cfg.merge_iou_threshold,
            )

        logger.debug(
            "Mode 3 burst step complete: frame_id=%d due=%d detections=%d flank_ran=%s",
            frame_id,
            len(due_targets),
            len(emitted),
            flank_ran,
            extra={"frame_id": frame_id},
        )
        return emitted, True, flank_ran

    def _run_rgb_rois(
        self,
        crops: Sequence[FrameArray],
        roi_boxes_xyxy: Sequence[tuple[int, int, int, int]],
        thermal_candidates_xyxy: Sequence[BBoxXYXY],
        *,
        frame_id: int,
    ) -> list[Detection]:
        if self._rgb_detector is None or not crops:
            return []

        anchor_arg = thermal_candidates_xyxy if self._anchor_roi_to_thermal else None
        if isinstance(self._rgb_detector, RgbRoiDetector):
            return self._rgb_detector.detect_rois(
                crops,
                roi_boxes_xyxy,
                thermal_candidates_xyxy=anchor_arg,
                frame_id=frame_id,
            )

        # Generic BaseDetector fallback (e.g. MockDetector injected in CPU tests).
        results: list[Detection] = []
        for crop, roi_box, thermal_bbox in zip(
            crops, roi_boxes_xyxy, thermal_candidates_xyxy, strict=True
        ):
            local_dets = self._rgb_detector.detect(crop, frame_id=frame_id)
            if not local_dets:
                continue
            if self._anchor_roi_to_thermal:
                best = max(local_dets, key=lambda d: d.confidence)
                results.append(
                    Detection(
                        bbox_xyxy=thermal_bbox,
                        confidence=best.confidence,
                        source=DetectionSource.RGB,
                        class_name=best.class_name,
                        zone=DetectionZone.CENTER,
                        coord_space=CoordSpace.THERMAL,
                    )
                )
            else:
                rx1, ry1, _rx2, _ry2 = roi_box
                for det in local_dets:
                    lx1, ly1, lx2, ly2 = det.bbox_xyxy
                    results.append(
                        Detection(
                            bbox_xyxy=(
                                float(rx1) + lx1,
                                float(ry1) + ly1,
                                float(rx1) + lx2,
                                float(ry1) + ly2,
                            ),
                            confidence=det.confidence,
                            source=DetectionSource.RGB,
                            class_name=det.class_name,
                            zone=DetectionZone.CENTER,
                            coord_space=CoordSpace.RGB_4K,
                        )
                    )
        return results

    def _select_mode1_roi_candidates(
        self,
        thermal_detections: Sequence[Detection],
        pre: PreprocessOutput,
    ) -> list[BBoxXYXY]:
        """Select thermal boxes needing Mode 1 native 4K ROI verification."""
        t1 = self._tracking_config.t1_candidate_threshold
        t2 = self._tracking_config.t2_verified_threshold
        max_small_h = self._config.rgb_roi_trigger_max_height_px
        clutter_weather = (
            pre.weather_mode in _MODE1_CLUTTER_WEATHER_MODES or pre.fire_detected
        )
        bg_thresh = self._effective_rgb_config.mode1_bg_anomaly_threshold

        thermal_shape: tuple[int, int] | None = None
        if pre.tensor_thermal is not None and pre.tensor_thermal.ndim >= 2:
            thermal_shape = (int(pre.tensor_thermal.shape[-2]), int(pre.tensor_thermal.shape[-1]))

        selected: list[BBoxXYXY] = []
        for det in thermal_detections:
            is_weak = t1 <= det.confidence < t2
            is_small = _bbox_height(det.bbox_xyxy) <= max_small_h
            is_candidate = any(
                compute_iou(det.bbox_xyxy, cand_box) >= 0.20
                for cand_box in pre.candidate_boxes_xyxy
            )
            is_bg_spot = (
                pre.bg_anomaly_map is not None
                and _sample_bg_anomaly(det.bbox_xyxy, pre.bg_anomaly_map, thermal_shape)
                >= bg_thresh
            )
            if clutter_weather or is_small or is_weak or is_candidate or is_bg_spot:
                selected.append(det.bbox_xyxy)

        # Also verify unconfirmed Stage 4 CANDIDATE boxes when thermal missed or skipped them.
        if pre.candidate_boxes_xyxy:
            for cand_box in pre.candidate_boxes_xyxy:
                if not any(compute_iou(cand_box, box) >= 0.30 for box in selected):
                    selected.append(cand_box)

        return selected

    def process(self, pre: PreprocessOutput) -> DetectionBatch:
        """Process a Stage 2 output packet and emit a Stage 3 DetectionBatch."""
        is_night_sleep = pre.rgb_sleeping or pre.daylight_phase is DaylightPhase.NIGHT
        if is_night_sleep:
            sensor_status = SensorStatus.OK
            self._burst_targets.clear()
        else:
            sensor_status = SensorStatus.DEGRADED if pre.rgb_frame is None else SensorStatus.OK

        periodic_rgb_due = False if is_night_sleep else self._is_periodic_rgb_due(pre.mono_ts)

        thermal_detections: list[Detection] = []
        thermal_ran = False
        if pre.motion_triggered and pre.tensor_thermal is not None:
            thermal_detections = self._thermal_detector.detect(
                pre.tensor_thermal,
                frame_id=pre.frame_id,
            )
            thermal_ran = True
        else:
            logger.debug(
                "Skipping thermal inference: frame_id=%d motion_triggered=%s has_tensor=%s",
                pre.frame_id,
                pre.motion_triggered,
                pre.tensor_thermal is not None,
                extra={"frame_id": pre.frame_id},
            )

        if is_night_sleep or self._rgb_detector is None or pre.rgb_frame is None:
            if not is_night_sleep and (periodic_rgb_due or thermal_detections):
                logger.debug(
                    "Skipping RGB verification (degraded/unavailable): "
                    "frame_id=%d has_rgb_frame=%s has_rgb_detector=%s",
                    pre.frame_id,
                    pre.rgb_frame is not None,
                    self._rgb_detector is not None,
                    extra={"frame_id": pre.frame_id},
                )
            return DetectionBatch(
                frame_id=pre.frame_id,
                mono_ts=pre.mono_ts,
                detections=tuple(thermal_detections),
                weather_mode=pre.weather_mode,
                sensor_status=sensor_status,
                rgb_ran=False,
                rgb_flank_ran=False,
                daylight_phase=pre.daylight_phase,
                rgb_sleeping=pre.rgb_sleeping,
            )

        rgb_detections: list[Detection] = []
        rgb_ran = False
        rgb_flank_ran = False
        full_scan_ran = False
        tiled_scan_results: list[Detection] = []
        flanks_enabled = self._effective_rgb_config.flanks_enabled

        # Scenario 1: Targeted native 4K ROI verification.
        roi_candidate_bboxes = self._select_mode1_roi_candidates(thermal_detections, pre)
        if roi_candidate_bboxes:
            if self._roi_cropper is not None and pre.roi_projector_ready:
                crops: list[FrameArray] = []
                roi_boxes: list[tuple[int, int, int, int]] = []
                candidate_bboxes: list[BBoxXYXY] = []

                for cand_bbox in roi_candidate_bboxes:
                    projected = self._roi_cropper.crop_rgb_roi(
                        pre.rgb_frame,
                        cand_bbox,
                    )
                    if projected is None:
                        continue
                    crop_img, roi_xyxy = projected
                    crops.append(crop_img)
                    roi_boxes.append(roi_xyxy)
                    candidate_bboxes.append(cand_bbox)

                if crops:
                    logger.debug(
                        "Running Mode 1 RGB ROI verification: frame_id=%d weather=%s rois=%d",
                        pre.frame_id,
                        pre.weather_mode.value,
                        len(crops),
                        extra={"frame_id": pre.frame_id},
                    )
                    rgb_detections.extend(
                        self._run_rgb_rois(
                            crops,
                            roi_boxes,
                            candidate_bboxes,
                            frame_id=pre.frame_id,
                        )
                    )
                    rgb_ran = True
            else:
                logger.debug(
                    "ROI projector unavailable; running full-frame RGB fallback: "
                    "frame_id=%d weather=%s candidates=%d",
                    pre.frame_id,
                    pre.weather_mode.value,
                    len(roi_candidate_bboxes),
                    extra={"frame_id": pre.frame_id},
                )
                if self._rgb_tiler is not None:
                    tiled_scan_results = self._run_tiled_scan(
                        pre.rgb_frame,
                        frame_id=pre.frame_id,
                    )
                    rgb_detections.extend(tiled_scan_results)
                    rgb_flank_ran = flanks_enabled
                else:
                    rgb_detections.extend(
                        self._run_rgb_overview(pre.rgb_frame, frame_id=pre.frame_id)
                    )
                rgb_ran = True
                full_scan_ran = True

        # Scenario 2: Adverse HEAT mode regular tiled full-frame scan capped by thermal budget.
        is_adverse_weather = pre.weather_mode in _ADVERSE_RGB_WEATHER_MODES
        if not full_scan_ran and pre.weather_mode is WeatherMode.HEAT:
            if self._rgb_tiler is not None:
                if self._is_heat_scan_due(pre.mono_ts):
                    tiled_scan_results = self._run_tiled_scan(
                        pre.rgb_frame,
                        frame_id=pre.frame_id,
                    )
                    rgb_detections.extend(tiled_scan_results)
                    self._last_heat_scan_mono_ts = pre.mono_ts
                    rgb_ran = True
                    rgb_flank_ran = flanks_enabled
                    full_scan_ran = True
            elif thermal_ran and not roi_candidate_bboxes:
                rgb_detections.extend(
                    self._run_rgb_overview(pre.rgb_frame, frame_id=pre.frame_id)
                )
                rgb_ran = True
                full_scan_ran = True
        elif (
            not full_scan_ran
            and self._rgb_tiler is None
            and thermal_ran
            and is_adverse_weather
            and not roi_candidate_bboxes
        ):
            rgb_detections.extend(self._run_rgb_overview(pre.rgb_frame, frame_id=pre.frame_id))
            rgb_ran = True
            full_scan_ran = True

        # Scenario 3: Periodic tiled scan (10s) -> immediate local 4K ROI burst (2-3 FPS).
        if periodic_rgb_due:
            if self._rgb_tiler is not None:
                if not full_scan_ran:
                    logger.debug(
                        "Running Mode 3 periodic tiled RGB scan: frame_id=%d mono_ts=%.3f",
                        pre.frame_id,
                        pre.mono_ts,
                        extra={"frame_id": pre.frame_id},
                    )
                    tiled_scan_results = self._run_tiled_scan(
                        pre.rgb_frame,
                        frame_id=pre.frame_id,
                    )
                    rgb_detections.extend(tiled_scan_results)
                    rgb_ran = True
                    rgb_flank_ran = flanks_enabled
                    full_scan_ran = True
                self._schedule_burst_targets(tiled_scan_results, mono_ts=pre.mono_ts)
            else:
                if not full_scan_ran:
                    logger.debug(
                        "Running periodic RGB overview check: frame_id=%d mono_ts=%.3f",
                        pre.frame_id,
                        pre.mono_ts,
                        extra={"frame_id": pre.frame_id},
                    )
                    rgb_detections.extend(
                        self._run_rgb_overview(pre.rgb_frame, frame_id=pre.frame_id)
                    )
                    rgb_ran = True
                    full_scan_ran = True
            self._last_rgb_check_mono_ts = pre.mono_ts
        elif not full_scan_ran and self._burst_targets:
            burst_dets, burst_ran, burst_flank = self._run_due_bursts(
                pre.rgb_frame,
                mono_ts=pre.mono_ts,
                frame_id=pre.frame_id,
            )
            if burst_ran:
                rgb_detections.extend(burst_dets)
                rgb_ran = True
                rgb_flank_ran = rgb_flank_ran or burst_flank

        combined = tuple(thermal_detections) + tuple(rgb_detections)
        return DetectionBatch(
            frame_id=pre.frame_id,
            mono_ts=pre.mono_ts,
            detections=combined,
            weather_mode=pre.weather_mode,
            sensor_status=sensor_status,
            rgb_ran=rgb_ran,
            rgb_flank_ran=rgb_flank_ran,
            daylight_phase=pre.daylight_phase,
            rgb_sleeping=pre.rgb_sleeping,
        )
