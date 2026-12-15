"""Thread-safe bounded drop-oldest queue for low-latency stage coupling."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from typing import Generic, TypeVar

T = TypeVar("T")

MIN_QUEUE_SIZE = 1
MAX_QUEUE_SIZE = 2


class DropOldestQueue(Generic[T]):
    """Thread-safe FIFO queue (capacity 1..2) that evicts the oldest item on overflow."""

    def __init__(self, maxsize: int = MAX_QUEUE_SIZE) -> None:
        if not (MIN_QUEUE_SIZE <= maxsize <= MAX_QUEUE_SIZE):
            raise ValueError(
                f"DropOldestQueue maxsize must be between {MIN_QUEUE_SIZE} and {MAX_QUEUE_SIZE}, "
                f"got {maxsize}."
            )
        self._maxsize = maxsize
        self._buffer: deque[T] = deque()
        self._dropped_count: int = 0
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped_count

    def qsize(self) -> int:
        with self._lock:
            return len(self._buffer)

    def empty(self) -> bool:
        with self._lock:
            return len(self._buffer) == 0

    def put_drop_oldest(self, item: T) -> bool:
        """Enqueue an item without blocking, dropping the oldest item if full.

        Returns True if an older item was evicted, False otherwise.
        """
        dropped = False
        with self._not_empty:
            if len(self._buffer) >= self._maxsize:
                self._buffer.popleft()
                self._dropped_count += 1
                dropped = True
            self._buffer.append(item)
            self._not_empty.notify()
        return dropped

    def get(self, timeout: float | None = None) -> T:
        """Remove and return the oldest item, waiting up to timeout seconds."""
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be a non-negative number or None.")

        with self._not_empty:
            if timeout is None:
                while not self._buffer:
                    self._not_empty.wait()
            else:
                deadline = time.monotonic() + timeout
                while not self._buffer:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise queue.Empty
                    self._not_empty.wait(remaining)
            return self._buffer.popleft()

    def get_nowait(self) -> T:
        """Remove and return the oldest item immediately, or raise queue.Empty."""
        with self._lock:
            if not self._buffer:
                raise queue.Empty
            return self._buffer.popleft()

    def clear(self) -> int:
        """Remove all buffered items and return how many were cleared."""
        with self._lock:
            cleared = len(self._buffer)
            self._buffer.clear()
            return cleared
