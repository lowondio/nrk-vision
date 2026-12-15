"""Deterministic CPU mock detector for fast unit tests and weight-free E2E runs."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence

import cv2
import numpy as np

from nrk_vision.core.contracts import Detection, FrameArray, TensorArray
from nrk_vision.core.enums import DetectionSource
from nrk_vision.stage3_detection.base import BaseDetector

logger = logging.getLogger(__name__)


def _to_grayscale_uint8(image: FrameArray | TensorArray) -> np.ndarray:
    """Convert a 2D/3D/4D frame or float tensor into a 2D uint8 grayscale image."""
    arr = np.asarray(image)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3:
        if arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        arr = arr[:, :, 0] if arr.shape[2] == 1 else np.max(arr, axis=2)
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D, 3D, or 4D image/tensor, got shape {arr.shape}.")

    if np.issubdtype(arr.dtype, np.floating):
        finite = arr[np.isfinite(arr)]
        if finite.size > 0 and float(finite.min()) >= 0.0 and float(finite.max()) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(arr)


class MockDetector(BaseDetector):
    """Deterministic detector supporting scripted frame_id scenarios and bright-blob detection."""

    def __init__(
        self,
        *,
        source: DetectionSource = DetectionSource.THERMAL,
        scripted_detections: Mapping[int, Sequence[Detection]] | None = None,
        scenario_fn: Callable[[int | None, FrameArray | TensorArray], Sequence[Detection]]
        | None = None,
        detect_bright_blobs: bool | None = None,
        brightness_threshold: int = 200,
        min_blob_area_px: int = 12,
        max_blob_area_px: int | None = None,
        conf_threshold: float = 0.25,
    ) -> None:
        if not 0 <= brightness_threshold <= 255:
            raise ValueError("brightness_threshold must be within [0, 255].")
        if min_blob_area_px < 1:
            raise ValueError("min_blob_area_px must be >= 1.")
        if max_blob_area_px is not None and max_blob_area_px < min_blob_area_px:
            raise ValueError("max_blob_area_px must be >= min_blob_area_px.")
        if not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("conf_threshold must be within [0.0, 1.0].")

        self._source = source
        self._scripted: dict[int, list[Detection]] = (
            {fid: list(dets) for fid, dets in scripted_detections.items()}
            if scripted_detections is not None
            else {}
        )
        self._scenario_fn = scenario_fn
        if detect_bright_blobs is None:
            self._detect_bright_blobs = scripted_detections is None and scenario_fn is None
        else:
            self._detect_bright_blobs = detect_bright_blobs

        self._brightness_threshold = brightness_threshold
        self._min_blob_area_px = min_blob_area_px
        self._max_blob_area_px = max_blob_area_px
        self._conf_threshold = conf_threshold

        self._warmed_up = False
        self._closed = False
        self._call_count = 0
        self._called_frame_ids: list[int | None] = []

    @property
    def source(self) -> DetectionSource:
        """Optical source label emitted by this mock detector."""
        return self._source

    @property
    def warmed_up(self) -> bool:
        """Whether warmup() has been called."""
        return self._warmed_up

    @property
    def closed(self) -> bool:
        """Whether close() has been called."""
        return self._closed

    @property
    def call_count(self) -> int:
        """Total number of detect() invocations."""
        return self._call_count

    @property
    def called_frame_ids(self) -> list[int | None]:
        """Recorded frame_id arguments passed to detect()."""
        return list(self._called_frame_ids)

    def reset_stats(self) -> None:
        """Reset recorded invocation counters."""
        self._call_count = 0
        self._called_frame_ids.clear()

    def warmup(self) -> None:
        """Mark the mock detector as warmed up."""
        self._closed = False
        self._warmed_up = True

    def detect(
        self,
        image: FrameArray | TensorArray,
        *,
        frame_id: int | None = None,
    ) -> list[Detection]:
        """Return scripted detections or detect synthetic bright blobs deterministically."""
        self._call_count += 1
        self._called_frame_ids.append(frame_id)

        if frame_id is not None and frame_id in self._scripted:
            detections = [
                det for det in self._scripted[frame_id] if det.confidence >= self._conf_threshold
            ]
            logger.debug(
                "MockDetector scripted hit: frame_id=%s source=%s count=%d",
                frame_id,
                self._source.value,
                len(detections),
            )
            return detections

        if self._scenario_fn is not None:
            detections = [
                det
                for det in self._scenario_fn(frame_id, image)
                if det.confidence >= self._conf_threshold
            ]
            logger.debug(
                "MockDetector scenario_fn hit: frame_id=%s source=%s count=%d",
                frame_id,
                self._source.value,
                len(detections),
            )
            return detections

        if not self._detect_bright_blobs:
            return []

        return self._extract_bright_blobs(image, frame_id=frame_id)

    def _extract_bright_blobs(
        self,
        image: FrameArray | TensorArray,
        *,
        frame_id: int | None,
    ) -> list[Detection]:
        gray = _to_grayscale_uint8(image)
        mask = (gray >= self._brightness_threshold).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

        detections: list[Detection] = []
        for label_idx in range(1, num_labels):
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            if area < self._min_blob_area_px:
                continue
            if self._max_blob_area_px is not None and area > self._max_blob_area_px:
                continue

            x = int(stats[label_idx, cv2.CC_STAT_LEFT])
            y = int(stats[label_idx, cv2.CC_STAT_TOP])
            w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            if w <= 0 or h <= 0:
                continue

            blob_pixels = gray[labels == label_idx]
            mean_intensity = float(blob_pixels.mean()) if blob_pixels.size > 0 else 255.0
            confidence = round(min(0.99, max(0.0, mean_intensity / 255.0)), 4)
            if confidence < self._conf_threshold:
                continue

            detections.append(
                Detection(
                    bbox_xyxy=(float(x), float(y), float(x + w), float(y + h)),
                    confidence=confidence,
                    source=self._source,
                    class_name="person",
                )
            )

        detections.sort(key=lambda d: (d.bbox_xyxy[0], d.bbox_xyxy[1], -d.confidence))
        logger.debug(
            "MockDetector blob scan: frame_id=%s source=%s count=%d",
            frame_id,
            self._source.value,
            len(detections),
        )
        return detections

    def close(self) -> None:
        """Mark the mock detector as closed."""
        self._closed = True
        self._warmed_up = False
