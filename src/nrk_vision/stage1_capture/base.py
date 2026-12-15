"""Abstract base interface for Stage 1 frame capture sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from types import TracebackType
from typing import TypeVar

from nrk_vision.core.contracts import FramePacket

_TSource = TypeVar("_TSource", bound="BaseFrameSource")


class BaseFrameSource(ABC):
    """Abstract contract for live or replayed thermal/RGB capture sources."""

    @abstractmethod
    def open(self) -> None:
        """Acquire underlying devices, files, or streams."""

    @abstractmethod
    def read(self) -> FramePacket | None:
        """Read the next synchronized FramePacket, or None when the stream ends."""

    @abstractmethod
    def close(self) -> None:
        """Release all underlying resources cleanly."""

    def __enter__(self: _TSource) -> _TSource:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def __iter__(self) -> Iterator[FramePacket]:
        while True:
            packet = self.read()
            if packet is None:
                return
            yield packet
