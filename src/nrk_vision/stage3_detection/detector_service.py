"""Stage 3 Detection facade orchestrating thermal inference and targeted 4K RGB verification."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from types import TracebackType

from nrk_vision.core.config import DetectionConfig
from nrk_vision.core.contracts import (
    BBoxXYXY,
    Detection,
    DetectionBatch,
    FrameArray,
    PreprocessOutput,
)
from nrk_vision.core.enums import DetectionSource, SensorStatus, WeatherMode
from nrk_vision.stage3_detection.base import BaseDetector, RoiCropperProtocol
from nrk_vision.stage3_detection.yolo_rgb import RgbRoiDetector

logger = logging.getLogger(__name__)

_ADVERSE_RGB_WEATHER_MODES: frozenset[WeatherMode] = frozenset(
    {WeatherMode.HEAT, WeatherMode.PRECIPITATION}
)


def _bbox_height(bbox_xyxy: BBoxXYXY) -> float:
    return max(0.0, bbox_xyxy[3] - bbox_xyxy[1])


def _as_rgb_detection(det: Detection) -> Detection:
    if det.source is DetectionSource.RGB:
        return det
    return Detection(
        bbox_xyxy=det.bbox_xyxy,
        confidence=det.confidence,
        source=DetectionSource.RGB,
        class_name=det.class_name,
    )


class Stage3Detector:
    """Facade for Stage 3 dual-channel thermal/RGB person detection."""

    def __init__(
        self,
        config: DetectionConfig,
        thermal_detector: BaseDetector,
        rgb_detector: BaseDetector | None = None,
        roi_cropper: RoiCropperProtocol | None = None,
        *,
        anchor_roi_to_thermal: bool = True,
    ) -> None:
        self._config = config
        self._thermal_detector = thermal_detector
        self._rgb_detector = rgb_detector
        self._roi_cropper = roi_cropper
        self._anchor_roi_to_thermal = anchor_roi_to_thermal
        self._last_rgb_check_mono_ts: float | None = None

    @property
    def last_rgb_check_mono_ts(self) -> float | None:
        """Last monotonic timestamp when the periodic RGB timer was initialized or fired."""
        return self._last_rgb_check_mono_ts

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

    def _is_periodic_rgb_due(self, mono_ts: float) -> bool:
        if self._last_rgb_check_mono_ts is None:
            self._last_rgb_check_mono_ts = mono_ts
            return False

        elapsed = mono_ts - self._last_rgb_check_mono_ts
        if elapsed < 0.0:
            # Handle replay loop or monotonic reset safely without false triggers.
            self._last_rgb_check_mono_ts = mono_ts
            return False

        return elapsed >= self._config.rgb_periodic_check_sec

    def _run_rgb_overview(self, rgb_frame: FrameArray, *, frame_id: int) -> list[Detection]:
        if self._rgb_detector is None:
            return []
        raw = self._rgb_detector.detect(rgb_frame, frame_id=frame_id)
        return [_as_rgb_detection(det) for det in raw]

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
                        )
                    )
        return results

    def process(self, pre: PreprocessOutput) -> DetectionBatch:
        """Process a Stage 2 output packet and emit a Stage 3 DetectionBatch."""
        periodic_rgb_due = self._is_periodic_rgb_due(pre.mono_ts)
        sensor_status = SensorStatus.DEGRADED if pre.rgb_frame is None else SensorStatus.OK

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
            )

        rgb_detections: list[Detection] = []
        if self._rgb_detector is None or pre.rgb_frame is None:
            if periodic_rgb_due or thermal_detections:
                logger.debug(
                    "Skipping RGB verification (degraded/unavailable): "
                    "frame_id=%d has_rgb_frame=%s has_rgb_detector=%s",
                    pre.frame_id,
                    pre.rgb_frame is not None,
                    self._rgb_detector is not None,
                )
            return DetectionBatch(
                frame_id=pre.frame_id,
                mono_ts=pre.mono_ts,
                detections=tuple(thermal_detections),
                weather_mode=pre.weather_mode,
                sensor_status=sensor_status,
            )

        overview_ran = False
        is_adverse_weather = pre.weather_mode in _ADVERSE_RGB_WEATHER_MODES
        max_small_h = self._config.rgb_roi_trigger_max_height_px

        # Rules (a) small/distant targets and (b) adverse weather double confirmation.
        roi_candidates = [
            det
            for det in thermal_detections
            if is_adverse_weather or _bbox_height(det.bbox_xyxy) <= max_small_h
        ]

        if roi_candidates:
            if self._roi_cropper is not None and pre.roi_projector_ready:
                crops: list[FrameArray] = []
                roi_boxes: list[tuple[int, int, int, int]] = []
                candidate_bboxes: list[BBoxXYXY] = []

                for candidate in roi_candidates:
                    projected = self._roi_cropper.crop_rgb_roi(
                        pre.rgb_frame,
                        candidate.bbox_xyxy,
                    )
                    if projected is None:
                        continue
                    crop_img, roi_xyxy = projected
                    crops.append(crop_img)
                    roi_boxes.append(roi_xyxy)
                    candidate_bboxes.append(candidate.bbox_xyxy)

                if crops:
                    logger.debug(
                        "Running RGB ROI verification: frame_id=%d weather=%s rois=%d",
                        pre.frame_id,
                        pre.weather_mode.value,
                        len(crops),
                    )
                    rgb_detections.extend(
                        self._run_rgb_rois(
                            crops,
                            roi_boxes,
                            candidate_bboxes,
                            frame_id=pre.frame_id,
                        )
                    )
            else:
                logger.debug(
                    "ROI projector unavailable; running RGB overview verification: "
                    "frame_id=%d weather=%s candidates=%d",
                    pre.frame_id,
                    pre.weather_mode.value,
                    len(roi_candidates),
                )
                rgb_detections.extend(self._run_rgb_overview(pre.rgb_frame, frame_id=pre.frame_id))
                overview_ran = True
        elif thermal_ran and is_adverse_weather:
            # In HEAT/PRECIPITATION, low thermal contrast may yield 0 thermal hits despite motion.
            logger.debug(
                "Adverse weather RGB confirmation without thermal hits: frame_id=%d weather=%s",
                pre.frame_id,
                pre.weather_mode.value,
            )
            rgb_detections.extend(self._run_rgb_overview(pre.rgb_frame, frame_id=pre.frame_id))
            overview_ran = True

        # Rule (c) periodic full/overview RGB check based strictly on mono_ts.
        if periodic_rgb_due:
            if not overview_ran:
                logger.debug(
                    "Running periodic RGB overview check: frame_id=%d mono_ts=%.3f",
                    pre.frame_id,
                    pre.mono_ts,
                )
                rgb_detections.extend(self._run_rgb_overview(pre.rgb_frame, frame_id=pre.frame_id))
                overview_ran = True
            self._last_rgb_check_mono_ts = pre.mono_ts

        combined = tuple(thermal_detections) + tuple(rgb_detections)
        return DetectionBatch(
            frame_id=pre.frame_id,
            mono_ts=pre.mono_ts,
            detections=combined,
            weather_mode=pre.weather_mode,
            sensor_status=sensor_status,
        )
