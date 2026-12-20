"""Deterministic and real-time replay frame source for offline Stage 2-5 development."""

from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from nrk_vision.core.config import AppConfig, CaptureConfig
from nrk_vision.core.contracts import FrameArray, FramePacket
from nrk_vision.core.enums import DaylightPhase, SensorStatus
from nrk_vision.core.queues import DropOldestQueue
from nrk_vision.stage1_capture.base import BaseFrameSource
from nrk_vision.stage1_capture.daylight import DaylightController

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
)
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")


def _natural_sort_key(path: Path) -> list[int | str]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in _NATURAL_SPLIT_RE.split(path.name)
    ]


def _imread_unicode(path: Path, flags: int) -> FrameArray | None:
    """Read an image file safely even when the filesystem path contains non-ASCII chars."""
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size == 0:
        return None
    img = cv2.imdecode(raw, flags)
    if img is None:
        return None
    return np.asarray(img, dtype=np.uint8)


class _MediaReader:
    """Unified sequential reader for either an image directory or a video file."""

    def __init__(self, source_path: Path, *, imread_flags: int) -> None:
        self._source_path = source_path
        self._imread_flags = imread_flags
        self._is_dir = False
        self._image_paths: list[Path] = []
        self._image_index = 0
        self._video_cap: cv2.VideoCapture | None = None
        self._opened = False

    def open(self) -> None:
        if not self._source_path.exists():
            raise FileNotFoundError(f"Replay source path does not exist: {self._source_path}")

        if self._source_path.is_dir():
            self._is_dir = True
            self._image_paths = sorted(
                (
                    p
                    for p in self._source_path.iterdir()
                    if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
                ),
                key=_natural_sort_key,
            )
            if not self._image_paths:
                raise ValueError(
                    f"No supported image files found in directory: {self._source_path}"
                )
            self._image_index = 0
        else:
            self._is_dir = False
            cap = cv2.VideoCapture(str(self._source_path))
            if not cap.isOpened():
                cap.release()
                raise ValueError(f"Failed to open video file: {self._source_path}")
            self._video_cap = cap

        self._opened = True

    def read(self) -> FrameArray | None:
        if not self._opened:
            raise RuntimeError("MediaReader must be opened before calling read().")

        if self._is_dir:
            if self._image_index >= len(self._image_paths):
                return None
            img_path = self._image_paths[self._image_index]
            self._image_index += 1
            frame = _imread_unicode(img_path, self._imread_flags)
            if frame is None:
                raise ValueError(f"Failed to decode image file: {img_path}")
            return frame

        assert self._video_cap is not None
        ok, frame = self._video_cap.read()
        if not ok or frame is None:
            return None
        return np.asarray(frame, dtype=np.uint8)

    def reset(self) -> None:
        if not self._opened:
            return
        if self._is_dir:
            self._image_index = 0
        elif self._video_cap is not None:
            self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def close(self) -> None:
        if self._video_cap is not None:
            self._video_cap.release()
            self._video_cap = None
        self._opened = False


class ReplayFrameSource(BaseFrameSource):
    """Emulates Stage 1 capture from recorded image directories or video files.

    Supports two execution modes:
    - ``deterministic``: pull-based ``read()`` at maximum speed with virtual
      ``mono_ts = start_mono_ts + frame_id / fps``.
    - ``realtime``: background producer thread pacing frames at ``capture.fps``
      and pushing into a ``DropOldestQueue[FramePacket]``.
    """

    def __init__(
        self,
        config: CaptureConfig,
        *,
        daylight_controller: DaylightController | None = None,
    ) -> None:
        self._config = config
        self._replay_cfg = config.replay
        self._fps = config.fps
        self._frame_period = 1.0 / self._fps
        self._daylight_controller = daylight_controller

        self._thermal_reader: _MediaReader | None = None
        self._rgb_reader: _MediaReader | None = None
        self._rgb_source_path: Path | None = None
        self._rgb_asleep = False
        self._opened = False
        self._frame_id = 0
        self._last_thermal_frame: FrameArray | None = None

        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

    @classmethod
    def from_app_config(
        cls,
        config: AppConfig,
        *,
        daylight_controller: DaylightController | None = None,
    ) -> ReplayFrameSource:
        """Construct a ReplayFrameSource directly from root AppConfig."""
        ctrl = daylight_controller or DaylightController(config.rgb_pipeline.illumination)
        return cls(config.capture, daylight_controller=ctrl)

    @property
    def mode(self) -> str:
        return self._replay_cfg.mode

    @property
    def is_running(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    @property
    def is_rgb_asleep(self) -> bool:
        """True when the daylight controller has suspended the RGB stream at night."""
        return self._rgb_asleep

    def _open_rgb_reader(self) -> None:
        if self._rgb_source_path is None or self._rgb_reader is not None:
            return
        reader = _MediaReader(self._rgb_source_path, imread_flags=cv2.IMREAD_COLOR)
        reader.open()
        self._rgb_reader = reader

    def _close_rgb_reader(self) -> None:
        if self._rgb_reader is not None:
            self._rgb_reader.close()
            self._rgb_reader = None

    def open(self) -> None:
        if self._opened:
            return
        if not self._replay_cfg.thermal_source:
            raise ValueError(
                "capture.replay.thermal_source must be configured for ReplayFrameSource."
            )

        thermal_path = Path(self._replay_cfg.thermal_source)
        self._thermal_reader = _MediaReader(thermal_path, imread_flags=cv2.IMREAD_UNCHANGED)
        self._thermal_reader.open()

        self._rgb_asleep = False
        if self._config.rgb_enabled and self._replay_cfg.rgb_source:
            self._rgb_source_path = Path(self._replay_cfg.rgb_source)
            self._open_rgb_reader()
        else:
            self._rgb_source_path = None
            self._rgb_reader = None

        self._frame_id = 0
        self._last_thermal_frame = None
        self._opened = True
        logger.info(
            "ReplayFrameSource opened (mode=%s, fps=%.2f, thermal=%s, rgb=%s)",
            self._replay_cfg.mode,
            self._fps,
            thermal_path,
            self._replay_cfg.rgb_source,
        )

    def _is_nuc_freeze(self, frame_id: int) -> bool:
        return any(
            start <= frame_id <= end for start, end in self._replay_cfg.nuc_freeze_ranges
        )

    def _next_raw_frames(
        self,
        *,
        sleep_rgb: bool = False,
    ) -> tuple[FrameArray, FrameArray | None] | None:
        assert self._thermal_reader is not None
        thermal = self._thermal_reader.read()
        if thermal is None:
            if not self._replay_cfg.loop:
                return None
            self._thermal_reader.reset()
            if self._rgb_reader is not None:
                self._rgb_reader.reset()
            thermal = self._thermal_reader.read()
            if thermal is None:
                return None

        if sleep_rgb:
            if not self._rgb_asleep:
                self._close_rgb_reader()
                self._rgb_asleep = True
                logger.info(
                    "RGB stream put to sleep for night phase (USB bus released)",
                    extra={"frame_id": self._frame_id},
                )
            return thermal, None

        if self._rgb_asleep:
            self._rgb_asleep = False
            if self._config.rgb_enabled and self._rgb_source_path is not None:
                self._open_rgb_reader()
                logger.info(
                    "RGB stream resumed at dawn/day phase",
                    extra={"frame_id": self._frame_id},
                )

        rgb: FrameArray | None = None
        if self._rgb_reader is not None:
            rgb = self._rgb_reader.read()
            if rgb is None and self._replay_cfg.loop:
                self._rgb_reader.reset()
                rgb = self._rgb_reader.read()

        return thermal, rgb

    def read(self) -> FramePacket | None:
        """Read the next FramePacket synchronously."""
        if not self._opened:
            raise RuntimeError("ReplayFrameSource must be opened before calling read().")

        frame_id = self._frame_id
        if self._replay_cfg.mode == "deterministic":
            offset = frame_id * self._frame_period
            mono_ts = self._replay_cfg.start_mono_ts + offset
            wall_ts = self._replay_cfg.start_wall_ts + offset
        else:
            mono_ts = time.monotonic()
            wall_ts = time.time()

        daylight_phase = DaylightPhase.DAY
        rgb_sleeping = False
        solar_elev: float | None = None
        if self._daylight_controller is not None:
            decision = self._daylight_controller.evaluate(wall_ts, frame_id=frame_id)
            daylight_phase = decision.phase
            rgb_sleeping = decision.rgb_should_sleep
            solar_elev = decision.solar_elevation_deg

        raw = self._next_raw_frames(sleep_rgb=rgb_sleeping)
        if raw is None:
            return None

        self._frame_id += 1
        thermal_frame, rgb_frame = raw

        nuc_injected = self._is_nuc_freeze(frame_id)
        if nuc_injected:
            sensor_status = SensorStatus.NUC_FREEZE
            if self._last_thermal_frame is not None:
                emitted_thermal = self._last_thermal_frame.copy()
            else:
                emitted_thermal = thermal_frame
                self._last_thermal_frame = thermal_frame
            logger.debug("Injected synthetic NUC_FREEZE [frame_id=%d]", frame_id)
        else:
            sensor_status = SensorStatus.OK
            emitted_thermal = thermal_frame
            self._last_thermal_frame = thermal_frame

        metadata: dict[str, object] = {
            "source": "replay",
            "mode": self._replay_cfg.mode,
            "nuc_injected": nuc_injected,
            "daylight_phase": daylight_phase.value,
            "rgb_sleeping": rgb_sleeping,
        }
        if solar_elev is not None:
            metadata["solar_elevation_deg"] = solar_elev

        return FramePacket(
            frame_id=frame_id,
            mono_ts=mono_ts,
            wall_ts=wall_ts,
            thermal_frame=emitted_thermal,
            rgb_frame=rgb_frame,
            sensor_status=sensor_status,
            metadata=metadata,
            daylight_phase=daylight_phase,
            rgb_sleeping=rgb_sleeping,
        )

    def start(self, out_queue: DropOldestQueue[FramePacket]) -> None:
        """Start background real-time streaming into out_queue (realtime mode only)."""
        if self._replay_cfg.mode != "realtime":
            raise RuntimeError(
                "start() is only supported when capture.replay.mode == 'realtime'."
            )
        if self.is_running:
            raise RuntimeError("ReplayFrameSource background thread is already running.")

        if not self._opened:
            self.open()

        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._realtime_loop,
            args=(out_queue,),
            name="nrk-replay-source",
            daemon=True,
        )
        self._worker_thread.start()

    def _realtime_loop(self, out_queue: DropOldestQueue[FramePacket]) -> None:
        next_deadline = time.monotonic()
        while not self._stop_event.is_set():
            packet = self.read()
            if packet is None:
                logger.info("ReplayFrameSource stream exhausted [last_frame_id=%d]", self._frame_id)
                break

            dropped = out_queue.put_drop_oldest(packet)
            if dropped:
                logger.debug(
                    "ReplayFrameSource evicted oldest frame from queue [frame_id=%d, dropped=%d]",
                    packet.frame_id,
                    out_queue.dropped_count,
                )

            next_deadline += self._frame_period
            wait_sec = next_deadline - time.monotonic()
            if wait_sec > 0.0:
                if self._stop_event.wait(wait_sec):
                    break
            else:
                # Resynchronize pacing clock after large stalls.
                next_deadline = time.monotonic()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the real-time producer thread to stop and wait for it to finish."""
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=timeout)
            self._worker_thread = None

    def close(self) -> None:
        """Stop any running thread and release media readers."""
        self.stop()
        if self._thermal_reader is not None:
            self._thermal_reader.close()
            self._thermal_reader = None
        if self._rgb_reader is not None:
            self._rgb_reader.close()
            self._rgb_reader = None
        self._opened = False
