"""Abstract interfaces and DI protocols for Stage 3 detection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from types import TracebackType
from typing import Protocol, TypeVar, runtime_checkable

from nrk_vision.core.contracts import BBoxXYXY, Detection, FrameArray, TensorArray
from nrk_vision.core.enums import DetectionZone

_DetectorT = TypeVar("_DetectorT", bound="BaseDetector")


@runtime_checkable
class RgbTileProtocol(Protocol):
    """Protocol for an RGB tile or native ROI window carrying 4K remap metadata."""

    @property
    def image(self) -> FrameArray:
        ...

    @property
    def src_box_xyxy(self) -> BBoxXYXY:
        ...

    @property
    def scale_x(self) -> float:
        ...

    @property
    def scale_y(self) -> float:
        ...

    def map_box_to_rgb(
        self,
        local_bbox_xyxy: BBoxXYXY,
        *,
        clip_shape: tuple[int, int] | None = None,
    ) -> BBoxXYXY:
        ...


@runtime_checkable
class RgbTilerProtocol(Protocol):
    """Protocol for Stage 2 modular RGB tilers injected into Stage 3."""

    def tile(self, rgb_frame: FrameArray) -> Sequence[RgbTileProtocol]:
        """Split a full 4K RGB frame into tiles ready for Stage 3 inference."""
        ...


@runtime_checkable
class RgbZoneClassifierProtocol(Protocol):
    """Protocol for classifying a 4K RGB bbox into CENTER vs FLANK."""

    def classify_rgb_zone(
        self,
        rgb_bbox_xyxy: BBoxXYXY,
        rgb_shape: tuple[int, int] | None = None,
    ) -> DetectionZone:
        """Return DetectionZone.CENTER or DetectionZone.FLANK for a 4K RGB bbox."""
        ...


@runtime_checkable
class RoiCropperProtocol(Protocol):
    """Dependency-injected projector that crops a 4K RGB ROI for a thermal bbox."""

    def crop_rgb_roi(
        self,
        rgb_frame: FrameArray,
        thermal_bbox_xyxy: BBoxXYXY,
        velocity_xy: tuple[float, float] | None = None,
    ) -> tuple[FrameArray, tuple[int, int, int, int]] | None:
        """Project thermal bbox into 4K RGB space and return `(crop, roi_xyxy)` or `None`."""
        ...


class BaseDetector(ABC):
    """Abstract base class for thermal, RGB, and mock person detectors."""

    @abstractmethod
    def warmup(self) -> None:
        """Initialize backend resources and run a warmup pass."""

    @abstractmethod
    def detect(
        self,
        image: FrameArray | TensorArray,
        *,
        frame_id: int | None = None,
    ) -> list[Detection]:
        """Run person detection on a frame or prepared inference tensor."""

    @abstractmethod
    def close(self) -> None:
        """Release model and accelerator resources."""

    def __enter__(self: _DetectorT) -> _DetectorT:
        self.warmup()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
