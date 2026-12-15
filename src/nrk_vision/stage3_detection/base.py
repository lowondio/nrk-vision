"""Abstract interfaces and DI protocols for Stage 3 detection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Protocol, TypeVar, runtime_checkable

from nrk_vision.core.contracts import BBoxXYXY, Detection, FrameArray, TensorArray

_DetectorT = TypeVar("_DetectorT", bound="BaseDetector")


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
