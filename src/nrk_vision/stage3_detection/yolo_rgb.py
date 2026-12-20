"""Auxiliary 4K RGB YOLO detector supporting overview frames and batched ROI crops."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from nrk_vision.core.config import DetectionConfig
from nrk_vision.core.contracts import BBoxXYXY, Detection, FrameArray, TensorArray
from nrk_vision.core.enums import CoordSpace, DetectionSource, DetectionZone
from nrk_vision.stage3_detection.base import BaseDetector, RgbTileProtocol
from nrk_vision.stage3_detection.yolo_thermal import (
    _load_ultralytics_yolo,
    _parse_ultralytics_result,
    _validate_model_path,
)

logger = logging.getLogger(__name__)


def _prepare_rgb_input(image: FrameArray | TensorArray) -> np.ndarray:
    """Normalize an RGB frame or crop into contiguous HWC uint8 format."""
    arr = np.asarray(image)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for 4D RGB input, got shape {arr.shape}.")
        arr = arr[0]

    if arr.ndim == 3:
        if arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
    elif arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    else:
        raise ValueError(f"Expected 2D, 3D, or 4D RGB input, got shape {arr.shape}.")

    if np.issubdtype(arr.dtype, np.floating):
        finite = arr[np.isfinite(arr)]
        if finite.size > 0 and float(finite.min()) >= 0.0 and float(finite.max()) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.shape[2] != 3:
        raise ValueError(f"Expected 1 or 3 channels for RGB input, got shape {arr.shape}.")

    return np.ascontiguousarray(arr)


class RgbRoiDetector(BaseDetector):
    """Dedicated RGB YOLO detector for 4K ROI crops and periodic overview checks."""

    def __init__(
        self,
        config: DetectionConfig,
        *,
        person_class_id: int = 0,
        roi_imgsz: int | tuple[int, int] = 640,
        overview_imgsz: int | tuple[int, int] = 640,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        if person_class_id < 0:
            raise ValueError("person_class_id must be >= 0.")

        self._config = config
        self._model_path = _validate_model_path(config.rgb_model_path)
        self._person_class_id = person_class_id
        self._roi_imgsz = roi_imgsz
        self._overview_imgsz = overview_imgsz
        self._model_factory = model_factory or _load_ultralytics_yolo
        self._model: Any | None = None
        self._warmed_up = False

    @property
    def model_path(self) -> str:
        """Configured RGB model artifact path (.pt, .onnx, or .engine)."""
        return self._model_path

    @property
    def person_class_id(self) -> int:
        """Target YOLO class index representing 'person'."""
        return self._person_class_id

    @property
    def is_loaded(self) -> bool:
        """Whether the underlying YOLO backend model has been lazily instantiated."""
        return self._model is not None

    def _ensure_model(self) -> Any:
        if self._model is None:
            logger.info(
                "Loading RgbRoiDetector model=%s device=%s precision=%s",
                self._model_path,
                self._config.device,
                self._config.precision,
            )
            self._model = self._model_factory(self._model_path)
        return self._model

    def _predict_kwargs(self, *, imgsz: int | tuple[int, int]) -> dict[str, Any]:
        use_half = self._config.precision == "fp16" and self._config.device.lower() != "cpu"
        return {
            "imgsz": imgsz,
            "conf": self._config.rgb_conf_threshold,
            "iou": self._config.nms_iou_threshold,
            "classes": [self._person_class_id],
            "device": self._config.device,
            "half": use_half,
            "verbose": False,
        }

    def warmup(self) -> None:
        """Lazily load the RGB model and execute a warmup inference pass."""
        model = self._ensure_model()
        if isinstance(self._roi_imgsz, tuple):
            h, w = self._roi_imgsz
        else:
            h = w = self._roi_imgsz
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        model.predict(dummy, **self._predict_kwargs(imgsz=self._roi_imgsz))
        self._warmed_up = True
        logger.debug("RgbRoiDetector warmup complete: imgsz=%s", self._roi_imgsz)

    def detect(
        self,
        image: FrameArray | TensorArray,
        *,
        frame_id: int | None = None,
    ) -> list[Detection]:
        """Run RGB person detection on a single overview frame or standalone crop."""
        model = self._ensure_model()
        prepared = _prepare_rgb_input(image)
        results = model.predict(prepared, **self._predict_kwargs(imgsz=self._overview_imgsz))
        if not results:
            return []

        detections = _parse_ultralytics_result(
            results[0],
            person_class_id=self._person_class_id,
            conf_threshold=self._config.rgb_conf_threshold,
            source=DetectionSource.RGB,
        )
        logger.debug(
            "RgbRoiDetector overview inference complete: frame_id=%s detections=%d",
            frame_id,
            len(detections),
        )
        return detections

    def detect_rois(
        self,
        crops: Sequence[FrameArray],
        roi_boxes_xyxy: Sequence[tuple[int, int, int, int]],
        *,
        thermal_candidates_xyxy: Sequence[BBoxXYXY] | None = None,
        frame_id: int | None = None,
    ) -> list[Detection]:
        """Run single or batched inference over 4K ROI crops and remap or anchor coordinates.

        When ``thermal_candidates_xyxy`` is ``None``, local crop detections are translated back
        into global 4K RGB coordinates using ``roi_boxes_xyxy``.
        When ``thermal_candidates_xyxy`` is provided, each ROI containing one or more confirmed
        person detections produces an RGB confirmation detection anchored to the corresponding
        originating thermal bbox with the maximum confidence observed in that crop.
        """
        if len(crops) != len(roi_boxes_xyxy):
            raise ValueError(
                f"Mismatched crops ({len(crops)}) and roi_boxes_xyxy ({len(roi_boxes_xyxy)})."
            )
        if thermal_candidates_xyxy is not None and len(thermal_candidates_xyxy) != len(crops):
            raise ValueError(
                f"Mismatched thermal_candidates_xyxy ({len(thermal_candidates_xyxy)}) "
                f"and crops ({len(crops)})."
            )
        if not crops:
            return []

        model = self._ensure_model()
        prepared_batch = [_prepare_rgb_input(crop) for crop in crops]
        predict_input: Any = prepared_batch[0] if len(prepared_batch) == 1 else prepared_batch
        results = model.predict(predict_input, **self._predict_kwargs(imgsz=self._roi_imgsz))

        remapped: list[Detection] = []
        for idx, result in enumerate(results):
            if idx >= len(roi_boxes_xyxy):
                break
            local_detections = _parse_ultralytics_result(
                result,
                person_class_id=self._person_class_id,
                conf_threshold=self._config.rgb_conf_threshold,
                source=DetectionSource.RGB,
            )
            if not local_detections:
                continue

            if thermal_candidates_xyxy is not None:
                best = max(local_detections, key=lambda d: d.confidence)
                remapped.append(
                    Detection(
                        bbox_xyxy=thermal_candidates_xyxy[idx],
                        confidence=best.confidence,
                        source=DetectionSource.RGB,
                        class_name="person",
                    )
                )
            else:
                rx1, ry1, _rx2, _ry2 = roi_boxes_xyxy[idx]
                for det in local_detections:
                    lx1, ly1, lx2, ly2 = det.bbox_xyxy
                    remapped.append(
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

        logger.debug(
            "RgbRoiDetector ROI inference complete: frame_id=%s rois=%d detections=%d anchored=%s",
            frame_id,
            len(crops),
            len(remapped),
            thermal_candidates_xyxy is not None,
        )
        return remapped

    def detect_tiles(
        self,
        tiles: Sequence[RgbTileProtocol],
        *,
        rgb_shape: tuple[int, int],
        frame_id: int | None = None,
    ) -> list[Detection]:
        """Run batched inference over modular RGB tiles and remap boxes back into 4K RGB space."""
        if not tiles:
            return []

        model = self._ensure_model()
        prepared_batch = [_prepare_rgb_input(tile.image) for tile in tiles]
        predict_input: Any = prepared_batch[0] if len(prepared_batch) == 1 else prepared_batch
        results = model.predict(predict_input, **self._predict_kwargs(imgsz=self._roi_imgsz))

        remapped: list[Detection] = []
        for idx, result in enumerate(results):
            if idx >= len(tiles):
                break
            tile = tiles[idx]
            local_detections = _parse_ultralytics_result(
                result,
                person_class_id=self._person_class_id,
                conf_threshold=self._config.rgb_conf_threshold,
                source=DetectionSource.RGB,
            )
            for det in local_detections:
                global_box = tile.map_box_to_rgb(det.bbox_xyxy, clip_shape=rgb_shape)
                remapped.append(
                    Detection(
                        bbox_xyxy=global_box,
                        confidence=det.confidence,
                        source=DetectionSource.RGB,
                        class_name=det.class_name,
                        zone=DetectionZone.CENTER,
                        coord_space=CoordSpace.RGB_4K,
                    )
                )

        logger.debug(
            "RgbRoiDetector tile inference complete: frame_id=%s tiles=%d detections=%d",
            frame_id,
            len(tiles),
            len(remapped),
        )
        return remapped

    def close(self) -> None:
        """Release reference to the loaded YOLO backend."""
        self._model = None
        self._warmed_up = False
