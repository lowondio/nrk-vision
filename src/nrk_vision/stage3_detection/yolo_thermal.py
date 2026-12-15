"""Thermal YOLO detector supporting .pt, .onnx, and TensorRT .engine backends."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nrk_vision.core.config import DetectionConfig
from nrk_vision.core.contracts import Detection, FrameArray, TensorArray
from nrk_vision.core.enums import DetectionSource
from nrk_vision.stage3_detection.base import BaseDetector

logger = logging.getLogger(__name__)

SUPPORTED_MODEL_SUFFIXES: frozenset[str] = frozenset({".pt", ".onnx", ".engine"})


def _validate_model_path(model_path: str) -> str:
    cleaned = model_path.strip()
    if not cleaned:
        raise ValueError("Model path must not be empty.")
    suffix = Path(cleaned).suffix.lower()
    if suffix not in SUPPORTED_MODEL_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_MODEL_SUFFIXES))
        raise ValueError(
            f"Unsupported YOLO model format '{suffix or '<none>'}' for '{cleaned}'. "
            f"Expected one of: {supported}."
        )
    return cleaned


def _load_ultralytics_yolo(model_path: str) -> Any:
    """Lazily import ultralytics and instantiate YOLO model."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "The 'ultralytics' package is required for YOLO inference. "
            "Install it or inject MockDetector for CPU-only testing."
        ) from exc
    return YOLO(model_path)


def _to_numpy(value: Any) -> np.ndarray:
    """Convert a torch Tensor, numpy array, or sequence into a numpy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _parse_ultralytics_result(
    result: Any,
    *,
    person_class_id: int,
    conf_threshold: float,
    source: DetectionSource,
) -> list[Detection]:
    """Filter and convert a single ultralytics Result into Detection instances."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    xyxy = _to_numpy(boxes.xyxy)
    if xyxy.size == 0:
        return []

    conf = _to_numpy(boxes.conf).reshape(-1)
    cls_ids = _to_numpy(boxes.cls).reshape(-1)
    xyxy = xyxy.reshape(-1, 4)

    detections: list[Detection] = []
    for box, score, cls_id in zip(xyxy, conf, cls_ids, strict=False):
        if int(round(float(cls_id))) != person_class_id:
            continue
        score_f = float(score)
        if score_f < conf_threshold:
            continue
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(
            Detection(
                bbox_xyxy=(x1, y1, x2, y2),
                confidence=min(1.0, max(0.0, score_f)),
                source=source,
                class_name="person",
            )
        )
    return detections


def _prepare_thermal_input(
    image: FrameArray | TensorArray,
    *,
    native_width: int,
    native_height: int,
) -> np.ndarray:
    """Normalize 2D/3D/4D thermal frame or tensor to native 640x512 HWC uint8 without letterbox."""
    arr = np.asarray(image)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for 4D tensor, got shape {arr.shape}.")
        arr = arr[0]

    if arr.ndim == 3:
        if arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
    elif arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    else:
        raise ValueError(f"Expected 2D, 3D, or 4D thermal input, got shape {arr.shape}.")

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
        raise ValueError(f"Expected 1 or 3 channels for thermal input, got shape {arr.shape}.")

    height, width = arr.shape[:2]
    if width != native_width or height != native_height:
        # Direct native-geometry resize without letterbox padding bars.
        arr = cv2.resize(arr, (native_width, native_height), interpolation=cv2.INTER_LINEAR)

    return np.ascontiguousarray(arr)


class ThermalYoloDetector(BaseDetector):
    """Infrared YOLO detector operating at native 640x512 resolution without letterbox."""

    def __init__(
        self,
        config: DetectionConfig,
        *,
        person_class_id: int = 0,
        native_width: int = 640,
        native_height: int = 512,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        if person_class_id < 0:
            raise ValueError("person_class_id must be >= 0.")
        if native_width <= 0 or native_height <= 0:
            raise ValueError("native_width and native_height must be > 0.")

        self._config = config
        self._model_path = _validate_model_path(config.thermal_model_path)
        self._person_class_id = person_class_id
        self._native_width = native_width
        self._native_height = native_height
        self._model_factory = model_factory or _load_ultralytics_yolo
        self._model: Any | None = None
        self._warmed_up = False

    @property
    def model_path(self) -> str:
        """Configured thermal model artifact path (.pt, .onnx, or .engine)."""
        return self._model_path

    @property
    def person_class_id(self) -> int:
        """Target YOLO class index representing 'person'."""
        return self._person_class_id

    @property
    def native_size(self) -> tuple[int, int]:
        """Native (width, height) inference resolution without letterbox."""
        return (self._native_width, self._native_height)

    @property
    def is_loaded(self) -> bool:
        """Whether the underlying YOLO backend model has been lazily instantiated."""
        return self._model is not None

    def _ensure_model(self) -> Any:
        if self._model is None:
            logger.info(
                "Loading ThermalYoloDetector model=%s device=%s precision=%s",
                self._model_path,
                self._config.device,
                self._config.precision,
            )
            self._model = self._model_factory(self._model_path)
        return self._model

    def _predict_kwargs(self) -> dict[str, Any]:
        use_half = self._config.precision == "fp16" and self._config.device.lower() != "cpu"
        return {
            "imgsz": (self._native_height, self._native_width),
            "rect": False,
            "conf": self._config.thermal_conf_threshold,
            "iou": self._config.nms_iou_threshold,
            "classes": [self._person_class_id],
            "device": self._config.device,
            "half": use_half,
            "verbose": False,
        }

    def warmup(self) -> None:
        """Lazily load model weights/engine and execute a single native-size warmup pass."""
        model = self._ensure_model()
        dummy = np.zeros((self._native_height, self._native_width, 3), dtype=np.uint8)
        model.predict(dummy, **self._predict_kwargs())
        self._warmed_up = True
        logger.debug(
            "ThermalYoloDetector warmup complete: size=%dx%d",
            self._native_width,
            self._native_height,
        )

    def detect(
        self,
        image: FrameArray | TensorArray,
        *,
        frame_id: int | None = None,
    ) -> list[Detection]:
        """Run native 640x512 thermal inference and return filtered person detections."""
        model = self._ensure_model()
        prepared = _prepare_thermal_input(
            image,
            native_width=self._native_width,
            native_height=self._native_height,
        )
        results = model.predict(prepared, **self._predict_kwargs())
        if not results:
            return []

        detections = _parse_ultralytics_result(
            results[0],
            person_class_id=self._person_class_id,
            conf_threshold=self._config.thermal_conf_threshold,
            source=DetectionSource.THERMAL,
        )
        logger.debug(
            "ThermalYoloDetector inference complete: frame_id=%s detections=%d",
            frame_id,
            len(detections),
        )
        return detections

    def close(self) -> None:
        """Release reference to the loaded YOLO backend."""
        self._model = None
        self._warmed_up = False
