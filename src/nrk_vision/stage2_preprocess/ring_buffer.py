"""Thread-safe ring buffer for full-resolution original thermal and RGB frames."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

from nrk_vision.core.contracts import FrameArray, FramePacket


@dataclass(frozen=True, slots=True)
class BufferedFrameRecord:
    """Immutable snapshot of original frames stored for Stage 5 clip export."""

    original_ref_id: int
    frame_id: int
    mono_ts: float
    wall_ts: float
    thermal_frame: FrameArray
    rgb_frame: FrameArray | None = None


class OriginalRingBuffer:
    """Thread-safe bounded ring buffer indexed by original_ref_id and mono_ts."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError(f"Ring buffer capacity must be >= 1, got {capacity}.")
        self._capacity = capacity
        self._lock = threading.RLock()
        self._records: deque[BufferedFrameRecord] = deque()
        self._index: dict[int, BufferedFrameRecord] = {}
        self._next_ref_id = 1

    @property
    def capacity(self) -> int:
        """Maximum number of frame records retained in the buffer."""
        return self._capacity

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    def push(self, packet: FramePacket) -> int:
        """Store deep copies of original frames and return the assigned reference ID."""
        thermal_copy = packet.thermal_frame.copy()
        rgb_copy = packet.rgb_frame.copy() if packet.rgb_frame is not None else None

        with self._lock:
            ref_id = self._next_ref_id
            self._next_ref_id += 1

            record = BufferedFrameRecord(
                original_ref_id=ref_id,
                frame_id=packet.frame_id,
                mono_ts=packet.mono_ts,
                wall_ts=packet.wall_ts,
                thermal_frame=thermal_copy,
                rgb_frame=rgb_copy,
            )

            if len(self._records) >= self._capacity:
                evicted = self._records.popleft()
                self._index.pop(evicted.original_ref_id, None)

            self._records.append(record)
            self._index[ref_id] = record
            return ref_id

    def get(self, original_ref_id: int) -> BufferedFrameRecord | None:
        """Retrieve a buffered frame record by its original_ref_id, or None if evicted."""
        with self._lock:
            return self._index.get(original_ref_id)

    def get_window(self, t_start: float, t_end: float) -> list[BufferedFrameRecord]:
        """Return all buffered records with monotonic timestamps in [t_start, t_end]."""
        if t_end < t_start:
            return []
        with self._lock:
            return [
                record
                for record in self._records
                if t_start <= record.mono_ts <= t_end
            ]

    def latest(self) -> BufferedFrameRecord | None:
        """Return the most recently stored frame record, or None if empty."""
        with self._lock:
            if not self._records:
                return None
            return self._records[-1]

    def clear(self) -> None:
        """Remove all stored frame records while preserving monotonic ref IDs."""
        with self._lock:
            self._records.clear()
            self._index.clear()
