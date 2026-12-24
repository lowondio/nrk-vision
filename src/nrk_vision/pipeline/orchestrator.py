"""End-to-end pipeline orchestrator uniting Stages 1-5 with DI, feedback, and NUC bypass."""

from __future__ import annotations

import logging
import math
import queue
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Literal

from nrk_vision.core.config import AppConfig
from nrk_vision.core.contracts import (
    AlertPacket,
    AnomalyMap,
    BBoxXYXY,
    Detection,
    DetectionBatch,
    FrameArray,
    FramePacket,
    PreprocessOutput,
    TrackEvent,
    TrackFeedback,
)
from nrk_vision.core.enums import (
    AlertLevel,
    DaylightPhase,
    DetectionSource,
    SensorStatus,
    WeatherMode,
)
from nrk_vision.core.queues import DropOldestQueue
from nrk_vision.stage1_capture import BaseFrameSource, ReplayFrameSource
from nrk_vision.stage2_preprocess import (
    GeometryProjector,
    OriginalRingBuffer,
    Stage2Params,
    Stage2Preprocessor,
)
from nrk_vision.stage3_detection import (
    BaseDetector,
    MockDetector,
    RgbRoiDetector,
    RoiCropperProtocol,
    Stage3Detector,
    ThermalYoloDetector,
)
from nrk_vision.stage4_tracking import Stage4TrackerService
from nrk_vision.stage5_decisions import (
    BaseNotifier,
    ClipFrameProviderProtocol,
    ConsoleNotifier,
    OutboxRecord,
    OutboxStatus,
    Stage5DecisionEngine,
    StoreAndForwardOutbox,
)

logger = logging.getLogger(__name__)

DetectorBackend = Literal["mock", "yolo"]
StageName = Literal["stage1", "stage2", "stage3", "stage4", "stage5"]
_STAGE_NAMES: tuple[str, ...] = ("stage1", "stage2", "stage3", "stage4", "stage5")
_QUEUE_POLL_SEC: float = 0.05


class GeometryRoiCropperAdapter(RoiCropperProtocol):
    """Adapts Stage 2 GeometryProjector to Stage 3 RoiCropperProtocol and caches latest crop."""

    def __init__(
        self,
        projector: GeometryProjector,
        *,
        use_native_square_window: bool = True,
        window_size: int | None = None,
    ) -> None:
        self._projector = projector
        self._use_native_square_window = use_native_square_window
        self._window_size = window_size
        self._lock = threading.Lock()
        self._last_crop: FrameArray | None = None
        self._last_roi_box: tuple[int, int, int, int] | None = None

    def latest_roi(self) -> tuple[FrameArray | None, tuple[int, int, int, int] | None]:
        """Return a thread-safe snapshot of the most recently extracted 4K RGB ROI crop."""
        with self._lock:
            return self._last_crop, self._last_roi_box

    def crop_rgb_roi(
        self,
        rgb_frame: FrameArray,
        thermal_bbox_xyxy: BBoxXYXY,
        velocity_xy: tuple[float, float] | None = None,
    ) -> tuple[FrameArray, tuple[int, int, int, int]] | None:
        """Project thermal bbox into 4K RGB space and return `(crop, roi_xyxy)` or `None`."""
        if not self._projector.is_ready:
            return None

        if self._use_native_square_window:
            tile, projection = self._projector.crop_native_rgb_roi(
                rgb_frame=rgb_frame,
                thermal_bbox_xyxy=thermal_bbox_xyxy,
                window_size=self._window_size,
                velocity_xy=velocity_xy,
                allow_pinhole_fallback=False,
            )
            if tile is None or not projection.is_valid:
                return None
            crop = tile.image
            box_src = tile.src_box_xyxy
        else:
            crop_opt, projection = self._projector.crop_rgb_roi(
                rgb_frame=rgb_frame,
                thermal_bbox_xyxy=thermal_bbox_xyxy,
                velocity_xy=velocity_xy,
            )
            if crop_opt is None or not projection.is_valid:
                return None
            crop = crop_opt
            box_src = projection.bbox_xyxy

        rgb_h, rgb_w = rgb_frame.shape[:2]
        eps = 1e-6
        ix1 = max(0, min(rgb_w, int(math.floor(box_src[0] + eps))))
        iy1 = max(0, min(rgb_h, int(math.floor(box_src[1] + eps))))
        ix2 = max(0, min(rgb_w, int(math.ceil(box_src[2] - eps))))
        iy2 = max(0, min(rgb_h, int(math.ceil(box_src[3] - eps))))
        if ix2 <= ix1 or iy2 <= iy1:
            return None

        roi_xyxy = (ix1, iy1, ix2, iy2)
        with self._lock:
            self._last_crop = crop.copy()
            self._last_roi_box = roi_xyxy
        return crop, roi_xyxy


class RingBufferClipProviderAdapter(ClipFrameProviderProtocol):
    """Adapts Stage 2 OriginalRingBuffer to Stage 5 ClipFrameProviderProtocol."""

    def __init__(self, ring_buffer: OriginalRingBuffer) -> None:
        self._ring_buffer = ring_buffer

    def get_frames(
        self,
        start_mono_ts: float,
        end_mono_ts: float,
    ) -> list[FrameArray]:
        """Return original full-resolution thermal frames within [start_mono_ts, end_mono_ts]."""
        records = self._ring_buffer.get_window(start_mono_ts, end_mono_ts)
        return [record.thermal_frame for record in records]


class _ThreadSafeOutbox(StoreAndForwardOutbox):
    """Thread-safe SQLite StoreAndForwardOutbox adapter for multi-threaded realtime runs."""

    def __init__(self, db_path: str | Path) -> None:
        self._lock = threading.RLock()
        self._closed = False
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._init_schema()
            self._conn.execute("PRAGMA busy_timeout=5000;")

    def enqueue(
        self,
        packet: AlertPacket,
        mono_ts: float,
        crop_path: str | None = None,
        clip_path: str | None = None,
        frame_id: int | None = None,
    ) -> OutboxRecord:
        with self._lock:
            return super().enqueue(
                packet=packet,
                mono_ts=mono_ts,
                crop_path=crop_path,
                clip_path=clip_path,
                frame_id=frame_id,
            )

    def next_light_pending(self, limit: int = 10) -> list[OutboxRecord]:
        with self._lock:
            return super().next_light_pending(limit=limit)

    def next_clip_pending(self, limit: int = 10) -> list[OutboxRecord]:
        with self._lock:
            return super().next_clip_pending(limit=limit)

    def mark_light_sent(self, event_id: str, mono_ts: float) -> OutboxRecord:
        with self._lock:
            return super().mark_light_sent(event_id=event_id, mono_ts=mono_ts)

    def mark_delivered(self, event_id: str, mono_ts: float) -> OutboxRecord:
        with self._lock:
            return super().mark_delivered(event_id=event_id, mono_ts=mono_ts)

    def mark_failed(self, event_id: str, mono_ts: float, error: str) -> OutboxRecord:
        with self._lock:
            return super().mark_failed(event_id=event_id, mono_ts=mono_ts, error=error)

    def record_attempt_error(self, event_id: str, mono_ts: float, error: str) -> OutboxRecord:
        with self._lock:
            return super().record_attempt_error(event_id=event_id, mono_ts=mono_ts, error=error)

    def get(self, event_id: str) -> OutboxRecord | None:
        with self._lock:
            return super().get(event_id=event_id)

    def list_records(self, status: OutboxStatus | None = None) -> list[OutboxRecord]:
        with self._lock:
            return super().list_records(status=status)

    def count_by_status(self) -> dict[OutboxStatus, int]:
        with self._lock:
            return super().count_by_status()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                super().close()
                self._closed = True


@dataclass(frozen=True, slots=True)
class TelemetrySnapshot:
    """Non-blocking point-in-time pipeline state published for DebugHUD and monitoring."""

    frame_id: int
    mono_ts: float
    wall_ts: float
    thermal_frame: FrameArray | None
    rgb_frame: FrameArray | None
    rgb_roi_crop: FrameArray | None
    rgb_roi_box: tuple[int, int, int, int] | None
    mog2_mask: FrameArray | None
    freeze_boxes: tuple[BBoxXYXY, ...]
    gate_status: str
    weather_mode: WeatherMode
    sensor_status: SensorStatus
    detections: tuple[Detection, ...]
    tracks: tuple[TrackEvent, ...]
    recent_alerts: tuple[AlertPacket, ...]
    fps: float
    stage_latencies_ms: dict[str, float]
    dropped_counts: dict[str, int]
    outbox_counts: dict[OutboxStatus, int]
    rgb_enabled: bool
    freeze_dilate_px: int
    daylight_phase: DaylightPhase = DaylightPhase.DAY
    rgb_sleeping: bool = False


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    """Final execution counters, timings, and queue drop statistics."""

    frames_processed: int
    nuc_freeze_frames: int
    mog2_triggers: int
    forced_wakeups: int
    detector_runs: int
    detector_skipped: int
    total_detections: int
    alerts_by_level: dict[AlertLevel, int]
    stage_latencies_ms: dict[str, list[float]]
    dropped_counts: dict[str, int]
    elapsed_wall_sec: float
    avg_fps: float
    worker_errors: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class _Stage2Envelope:
    """Internal queue payload carrying Stage 2 output + sideband context without altering core."""

    packet: FramePacket
    pre: PreprocessOutput
    effective_sensor_status: SensorStatus
    mog2_mask: FrameArray | None
    freeze_boxes: tuple[BBoxXYXY, ...]
    gate_status: str
    gmc_shift: tuple[float, float] | None
    daylight_phase: DaylightPhase = DaylightPhase.DAY
    rgb_sleeping: bool = False


@dataclass(frozen=True, slots=True)
class _Stage3Envelope:
    """Internal queue payload from Stage 3 (or Stage 1 NUC bypass) into Stage 4."""

    batch: DetectionBatch
    wall_ts: float
    effective_sensor_status: SensorStatus
    bg_anomaly_map: AnomalyMap | None
    gmc_shift: tuple[float, float] | None
    thermal_frame: FrameArray
    rgb_frame: FrameArray | None
    original_ref_id: int | None
    mog2_mask: FrameArray | None
    freeze_boxes: tuple[BBoxXYXY, ...]
    gate_status: str
    is_nuc_freeze: bool = False
    daylight_phase: DaylightPhase = DaylightPhase.DAY
    rgb_sleeping: bool = False


@dataclass(frozen=True, slots=True)
class _Stage4Envelope:
    """Internal queue payload from Stage 4 into Stage 5."""

    frame_id: int
    mono_ts: float
    wall_ts: float
    weather_mode: WeatherMode
    effective_sensor_status: SensorStatus
    detections: tuple[Detection, ...]
    tracks: tuple[TrackEvent, ...]
    freeze_boxes: tuple[BBoxXYXY, ...]
    thermal_frame: FrameArray
    rgb_frame: FrameArray | None
    original_ref_id: int | None
    mog2_mask: FrameArray | None
    gate_status: str
    is_nuc_freeze: bool = False
    daylight_phase: DaylightPhase = DaylightPhase.DAY
    rgb_sleeping: bool = False


class PipelineOrchestrator:
    """Assembles and executes Stages 1-5 in deterministic or multi-threaded realtime mode."""

    def __init__(
        self,
        config: AppConfig,
        *,
        source: BaseFrameSource | None = None,
        preprocessor: Stage2Preprocessor | None = None,
        detector: Stage3Detector | None = None,
        thermal_detector: BaseDetector | None = None,
        rgb_detector: BaseDetector | None = None,
        detector_backend: DetectorBackend = "mock",
        tracker: Stage4TrackerService | None = None,
        notifier: BaseNotifier | None = None,
        decision_engine: Stage5DecisionEngine | None = None,
        on_snapshot: Callable[[TelemetrySnapshot], None] | None = None,
        max_latency_samples: int = 100_000,
    ) -> None:
        self._config = config
        self._on_snapshot = on_snapshot
        self._max_latency_samples = max(1, max_latency_samples)

        # Stage 1: Capture source (with RTC daylight controller wired from AppConfig)
        self._owns_source = source is None
        self._source: BaseFrameSource = source or ReplayFrameSource.from_app_config(config)

        # Stage 2: Preprocessing with explicit 32-field Stage2Params binding from AppConfig
        stage2_params = Stage2Params.from_config(config.preprocess)
        self._preprocessor: Stage2Preprocessor = preprocessor or Stage2Preprocessor(
            config,
            params=stage2_params,
        )

        # Inter-stage adapters
        self._roi_adapter = GeometryRoiCropperAdapter(
            self._preprocessor.geometry,
            use_native_square_window=config.rgb_pipeline.mode1_use_native_square_window,
            window_size=config.rgb_pipeline.mode1_roi_window_px,
        )
        self._clip_provider = RingBufferClipProviderAdapter(self._preprocessor.ring_buffer)

        # Stage 3: Detector service with injected Stage 2 ROI cropper, tiler, and zone mask
        self._owns_detector = detector is None
        if detector is not None:
            self._detector = detector
        else:
            th_det, rg_det = self._build_detectors(
                backend=detector_backend,
                thermal_detector=thermal_detector,
                rgb_detector=rgb_detector,
            )
            self._detector = Stage3Detector(
                config=config.detection,
                thermal_detector=th_det,
                rgb_detector=rg_det,
                roi_cropper=self._roi_adapter,
                rgb_config=config.rgb_pipeline,
                tracking_config=config.tracking,
                rgb_tiler=self._preprocessor.rgb_tiler,
                zone_classifier=self._preprocessor.geometry,
            )

        # Stage 4: Dual-zone tracking, H_inf^-1 projection, verification, and FP filtering
        self._tracker: Stage4TrackerService = tracker or Stage4TrackerService(
            config=config,
            rgb_to_thermal_projector=self._preprocessor.geometry,
        )

        # Stage 5: Decision engine with Stage 2 original ring buffer adapter & thread-safe outbox
        self._notifier: BaseNotifier = notifier or ConsoleNotifier()
        self._owns_decision_engine = decision_engine is None
        if decision_engine is not None:
            self._decision_engine = decision_engine
        else:
            outbox_path = Path(config.decision.storage_dir) / "outbox.db"
            outbox = _ThreadSafeOutbox(outbox_path)
            self._decision_engine = Stage5DecisionEngine(
                config=config,
                notifier=self._notifier,
                frame_provider=self._clip_provider,
                outbox=outbox,
            )
            # Mark outbox owned so engine.close() cleans it up.
            self._decision_engine._owns_outbox = True  # noqa: SLF001

        # Stage 4 -> Stage 2 atomic feedback slot
        self._feedback_lock = threading.Lock()
        self._latest_feedback: TrackFeedback | None = None

        # Last known weather mode (used during NUC_FREEZE bypass when Stage 2 is skipped)
        self._weather_lock = threading.Lock()
        self._last_weather_mode: WeatherMode = WeatherMode.NORMAL

        # Telemetry & metrics state
        self._stats_lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self._latest_snapshot: TelemetrySnapshot | None = None
        self._recent_alerts: deque[AlertPacket] = deque(maxlen=12)
        self._latencies_ms: dict[str, deque[float]] = {
            name: deque(maxlen=self._max_latency_samples) for name in _STAGE_NAMES
        }
        self._last_stage_latency_ms: dict[str, float] = {name: 0.0 for name in _STAGE_NAMES}
        self._fps_timestamps: deque[float] = deque(maxlen=30)

        self._frames_processed: int = 0
        self._nuc_freeze_frames: int = 0
        self._mog2_triggers: int = 0
        self._forced_wakeups: int = 0
        self._detector_runs: int = 0
        self._detector_skipped: int = 0
        self._total_detections: int = 0
        self._alerts_by_level: dict[AlertLevel, int] = {level: 0 for level in AlertLevel}
        self._outbox_counts: dict[OutboxStatus, int] = {status: 0 for status in OutboxStatus}

        # Runtime / threading state
        self._stop_event = threading.Event()
        self._stage1_done = threading.Event()
        self._stage2_done = threading.Event()
        self._stage3_done = threading.Event()
        self._stage4_done = threading.Event()
        self._stage5_done = threading.Event()

        self._q_cap_to_pre: DropOldestQueue[FramePacket] | None = None
        self._q_pre_to_det: DropOldestQueue[_Stage2Envelope] | None = None
        self._q_det_to_track: DropOldestQueue[_Stage3Envelope] | None = None
        self._q_track_to_dec: DropOldestQueue[_Stage4Envelope] | None = None

        self._threads: list[threading.Thread] = []
        self._running = False
        self._run_started_wall: float = 0.0
        self._run_finished_wall: float = 0.0
        self._worker_errors: list[str] = []
        self._source_opened = False
        self._detector_warmed = False
        self._closed = False
        self._last_stage4_frame_id: int = -1

    def _build_detectors(
        self,
        *,
        backend: DetectorBackend,
        thermal_detector: BaseDetector | None,
        rgb_detector: BaseDetector | None,
    ) -> tuple[BaseDetector, BaseDetector | None]:
        if thermal_detector is None:
            if backend == "yolo":
                thermal_detector = ThermalYoloDetector(
                    config=self._config.detection,
                    native_width=self._config.preprocess.tensor_width,
                    native_height=self._config.preprocess.tensor_height,
                )
            elif backend == "mock":
                thermal_detector = MockDetector(
                    source=DetectionSource.THERMAL,
                    conf_threshold=self._config.detection.thermal_conf_threshold,
                )
            else:
                raise ValueError(f"Unsupported detector_backend: {backend!r}")

        if rgb_detector is None and self._config.capture.rgb_enabled:
            if backend == "yolo":
                rgb_imgsz = self._config.rgb_pipeline.rgb_model_imgsz
                rgb_detector = RgbRoiDetector(
                    config=self._config.detection,
                    roi_imgsz=rgb_imgsz,
                    overview_imgsz=rgb_imgsz,
                )
            else:
                rgb_detector = MockDetector(
                    source=DetectionSource.RGB,
                    conf_threshold=self._config.detection.rgb_conf_threshold,
                )

        return thermal_detector, rgb_detector

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    @property
    def config(self) -> AppConfig:
        """Validated root AppConfig bound to this orchestrator."""
        return self._config

    @property
    def source(self) -> BaseFrameSource:
        """Stage 1 capture source."""
        return self._source

    @property
    def preprocessor(self) -> Stage2Preprocessor:
        """Stage 2 preprocessing layer."""
        return self._preprocessor

    @property
    def detector(self) -> Stage3Detector:
        """Stage 3 dual-channel detection facade."""
        return self._detector

    @property
    def tracker(self) -> Stage4TrackerService:
        """Stage 4 tracking, verification, and FP-filtering service."""
        return self._tracker

    @property
    def decision_engine(self) -> Stage5DecisionEngine:
        """Stage 5 decision engine, clip writer, and outbox."""
        return self._decision_engine

    @property
    def roi_adapter(self) -> GeometryRoiCropperAdapter:
        """Stage 2 -> Stage 3 geometric ROI projection adapter."""
        return self._roi_adapter

    @property
    def clip_provider(self) -> RingBufferClipProviderAdapter:
        """Stage 2 -> Stage 5 original ring buffer adapter."""
        return self._clip_provider

    @property
    def is_running(self) -> bool:
        """True while multi-threaded worker threads are active."""
        return self._running and any(thread.is_alive() for thread in self._threads)

    @property
    def stage_latencies_ms(self) -> dict[str, list[float]]:
        """Copy of recorded per-stage execution latencies in milliseconds."""
        with self._stats_lock:
            return {name: list(samples) for name, samples in self._latencies_ms.items()}

    @property
    def dropped_counts(self) -> dict[str, int]:
        """Current drop counts across all inter-stage DropOldestQueue links."""
        return {
            "capture_to_preprocess": (
                self._q_cap_to_pre.dropped_count if self._q_cap_to_pre is not None else 0
            ),
            "preprocess_to_detection": (
                self._q_pre_to_det.dropped_count if self._q_pre_to_det is not None else 0
            ),
            "detection_to_tracking": (
                self._q_det_to_track.dropped_count if self._q_det_to_track is not None else 0
            ),
            "tracking_to_decision": (
                self._q_track_to_dec.dropped_count if self._q_track_to_dec is not None else 0
            ),
        }

    def get_latest_feedback(self) -> TrackFeedback | None:
        """Atomically read the latest Stage 4 -> Stage 2 TrackFeedback."""
        with self._feedback_lock:
            return self._latest_feedback

    def _set_latest_feedback(self, feedback: TrackFeedback) -> None:
        with self._feedback_lock:
            self._latest_feedback = feedback

    def get_telemetry_snapshot(self) -> TelemetrySnapshot | None:
        """Non-blocking read of the most recent TelemetrySnapshot for DebugHUD."""
        with self._snapshot_lock:
            return self._latest_snapshot

    def request_stop(self) -> None:
        """Signal deterministic or realtime execution loops to stop cleanly."""
        self._stop_event.set()

    def get_summary(self) -> PipelineSummary:
        """Build a thread-safe summary of pipeline metrics, timings, and queue drops."""
        with self._stats_lock:
            now = time.perf_counter()
            end_wall = self._run_finished_wall if self._run_finished_wall > 0.0 else now
            elapsed = max(0.0, end_wall - self._run_started_wall) if self._run_started_wall else 0.0
            avg_fps = self._frames_processed / elapsed if elapsed > 1e-9 else 0.0
            return PipelineSummary(
                frames_processed=self._frames_processed,
                nuc_freeze_frames=self._nuc_freeze_frames,
                mog2_triggers=self._mog2_triggers,
                forced_wakeups=self._forced_wakeups,
                detector_runs=self._detector_runs,
                detector_skipped=self._detector_skipped,
                total_detections=self._total_detections,
                alerts_by_level=dict(self._alerts_by_level),
                stage_latencies_ms={
                    name: list(samples) for name, samples in self._latencies_ms.items()
                },
                dropped_counts=self.dropped_counts,
                elapsed_wall_sec=elapsed,
                avg_fps=avg_fps,
                worker_errors=tuple(self._worker_errors),
            )

    # ------------------------------------------------------------------
    # Internal stage execution helpers
    # ------------------------------------------------------------------

    def _ensure_ready(self) -> None:
        if not self._source_opened:
            self._source.open()
            self._source_opened = True
        if not self._detector_warmed:
            self._detector.warmup()
            self._detector_warmed = True

    def _reset_run_stats(self) -> None:
        with self._stats_lock:
            for samples in self._latencies_ms.values():
                samples.clear()
            for name in _STAGE_NAMES:
                self._last_stage_latency_ms[name] = 0.0
            self._fps_timestamps.clear()
            self._recent_alerts.clear()
            self._frames_processed = 0
            self._nuc_freeze_frames = 0
            self._mog2_triggers = 0
            self._forced_wakeups = 0
            self._detector_runs = 0
            self._detector_skipped = 0
            self._total_detections = 0
            self._alerts_by_level = {level: 0 for level in AlertLevel}
            self._worker_errors.clear()
            self._run_started_wall = time.perf_counter()
            self._run_finished_wall = 0.0
        self._last_stage4_frame_id = -1

    def _record_latency(self, stage_name: str, elapsed_ms: float) -> None:
        with self._stats_lock:
            self._latencies_ms[stage_name].append(elapsed_ms)
            self._last_stage_latency_ms[stage_name] = elapsed_ms

    def _resolve_sensor_status(
        self,
        packet_status: SensorStatus,
        rgb_frame: FrameArray | None,
        *,
        daylight_phase: DaylightPhase = DaylightPhase.DAY,
        rgb_sleeping: bool = False,
    ) -> SensorStatus:
        if packet_status != SensorStatus.OK:
            return packet_status
        # Planned night-time RGB sleep is nominal operation, never DEGRADED.
        if rgb_sleeping or daylight_phase is DaylightPhase.NIGHT:
            return SensorStatus.OK
        if self._config.capture.rgb_enabled and rgb_frame is None:
            return SensorStatus.DEGRADED
        return SensorStatus.OK

    def _get_last_weather_mode(self) -> WeatherMode:
        with self._weather_lock:
            return self._last_weather_mode

    def _set_last_weather_mode(self, mode: WeatherMode) -> None:
        with self._weather_lock:
            self._last_weather_mode = mode

    def _make_nuc_bypass_envelope(self, packet: FramePacket) -> _Stage3Envelope:
        weather_mode = self._get_last_weather_mode()
        fb = self.get_latest_feedback()
        freeze_boxes = fb.active_boxes_xyxy if fb is not None else ()
        batch = DetectionBatch(
            frame_id=packet.frame_id,
            mono_ts=packet.mono_ts,
            detections=(),
            weather_mode=weather_mode,
            sensor_status=SensorStatus.NUC_FREEZE,
            daylight_phase=packet.daylight_phase,
            rgb_sleeping=packet.rgb_sleeping,
        )
        with self._stats_lock:
            self._nuc_freeze_frames += 1
        return _Stage3Envelope(
            batch=batch,
            wall_ts=packet.wall_ts,
            effective_sensor_status=SensorStatus.NUC_FREEZE,
            bg_anomaly_map=None,
            gmc_shift=None,
            thermal_frame=packet.thermal_frame,
            rgb_frame=packet.rgb_frame,
            original_ref_id=None,
            mog2_mask=None,
            freeze_boxes=freeze_boxes,
            gate_status="NUC_FREEZE",
            is_nuc_freeze=True,
            daylight_phase=packet.daylight_phase,
            rgb_sleeping=packet.rgb_sleeping,
        )

    def _execute_stage2(self, packet: FramePacket) -> _Stage2Envelope:
        feedback = self.get_latest_feedback()
        freeze_boxes = feedback.active_boxes_xyxy if feedback is not None else ()

        t0 = time.perf_counter()
        pre = self._preprocessor.process(packet, feedback=feedback)
        self._record_latency("stage2", (time.perf_counter() - t0) * 1000.0)

        self._set_last_weather_mode(pre.weather_mode)
        effective_status = self._resolve_sensor_status(
            packet.sensor_status,
            pre.rgb_frame,
            daylight_phase=pre.daylight_phase,
            rgb_sleeping=pre.rgb_sleeping,
        )

        motion_res = self._preprocessor.last_motion_result
        agc_res = self._preprocessor.last_agc_result
        mog2_mask = motion_res.fg_mask if motion_res is not None else None
        forced_wakeup = bool(motion_res.forced_wakeup) if motion_res is not None else False
        active_track_hold = bool(motion_res.active_track_hold) if motion_res is not None else False
        record_only = self._preprocessor.last_record_only

        if record_only:
            gate_status = "RECORD_ONLY"
        elif forced_wakeup:
            gate_status = "WAKEUP"
        elif active_track_hold:
            gate_status = "TRACK_HOLD"
        elif pre.motion_triggered:
            gate_status = "OPEN"
        else:
            gate_status = "SKIPPED"

        with self._stats_lock:
            if pre.motion_triggered:
                self._mog2_triggers += 1
            if forced_wakeup:
                self._forced_wakeups += 1

        gmc_shift: tuple[float, float] | None = None
        if agc_res is not None and not agc_res.stabilized and agc_res.shift_magnitude > 0.0:
            gmc_shift = (agc_res.shift_dx, agc_res.shift_dy)

        return _Stage2Envelope(
            packet=packet,
            pre=pre,
            effective_sensor_status=effective_status,
            mog2_mask=mog2_mask,
            freeze_boxes=freeze_boxes,
            gate_status=gate_status,
            gmc_shift=gmc_shift,
            daylight_phase=pre.daylight_phase,
            rgb_sleeping=pre.rgb_sleeping,
        )

    def _execute_stage3(self, env2: _Stage2Envelope) -> _Stage3Envelope:
        pre = env2.pre
        detector_will_run = bool(pre.motion_triggered and pre.tensor_thermal is not None)

        t0 = time.perf_counter()
        batch = self._detector.process(pre)
        self._record_latency("stage3", (time.perf_counter() - t0) * 1000.0)

        with self._stats_lock:
            if detector_will_run:
                self._detector_runs += 1
            else:
                self._detector_skipped += 1
            self._total_detections += len(batch.detections)

        return _Stage3Envelope(
            batch=batch,
            wall_ts=env2.packet.wall_ts,
            effective_sensor_status=env2.effective_sensor_status,
            bg_anomaly_map=pre.bg_anomaly_map,
            gmc_shift=env2.gmc_shift,
            thermal_frame=env2.packet.thermal_frame,
            rgb_frame=pre.rgb_frame,
            original_ref_id=pre.original_ref_id,
            mog2_mask=env2.mog2_mask,
            freeze_boxes=env2.freeze_boxes,
            gate_status=env2.gate_status,
            is_nuc_freeze=False,
            daylight_phase=env2.daylight_phase,
            rgb_sleeping=env2.rgb_sleeping,
        )

    def _execute_stage4(self, env3: _Stage3Envelope) -> _Stage4Envelope:
        rgb_shape = (
            (int(env3.rgb_frame.shape[0]), int(env3.rgb_frame.shape[1]))
            if env3.rgb_frame is not None
            else None
        )
        t0 = time.perf_counter()
        tracks, feedback = self._tracker.process(
            batch=env3.batch,
            sensor_status=env3.effective_sensor_status,
            bg_anomaly_map=env3.bg_anomaly_map,
            gmc_shift=env3.gmc_shift,
            rgb_shape=rgb_shape,
        )
        self._record_latency("stage4", (time.perf_counter() - t0) * 1000.0)

        # Publish Stage 4 -> Stage 2/3 feedback atomically.
        self._set_latest_feedback(feedback)

        return _Stage4Envelope(
            frame_id=env3.batch.frame_id,
            mono_ts=env3.batch.mono_ts,
            wall_ts=env3.wall_ts,
            weather_mode=env3.batch.weather_mode,
            effective_sensor_status=env3.effective_sensor_status,
            detections=env3.batch.detections,
            tracks=tuple(tracks),
            freeze_boxes=feedback.active_boxes_xyxy,
            thermal_frame=env3.thermal_frame,
            rgb_frame=env3.rgb_frame,
            original_ref_id=env3.original_ref_id,
            mog2_mask=env3.mog2_mask,
            gate_status=env3.gate_status,
            is_nuc_freeze=env3.is_nuc_freeze,
            daylight_phase=env3.daylight_phase,
            rgb_sleeping=env3.rgb_sleeping,
        )

    def _execute_stage5(self, env4: _Stage4Envelope) -> TelemetrySnapshot:
        source_frame: FrameArray | None = env4.thermal_frame
        rgb_source_frame: FrameArray | None = env4.rgb_frame
        if env4.original_ref_id is not None:
            buffered = self._preprocessor.ring_buffer.get(env4.original_ref_id)
            if buffered is not None:
                source_frame = buffered.thermal_frame
                if buffered.rgb_frame is not None:
                    rgb_source_frame = buffered.rgb_frame

        # During NUC_FREEZE, keep escalation timers & outbox ticking without firing new alerts.
        events_for_stage5: tuple[TrackEvent, ...] = () if env4.is_nuc_freeze else env4.tracks

        t0 = time.perf_counter()
        alerts = self._decision_engine.process_events(
            events=events_for_stage5,
            mono_ts=env4.mono_ts,
            wall_ts=env4.wall_ts,
            weather_mode=env4.weather_mode,
            sensor_status=env4.effective_sensor_status,
            source_frame=None if env4.is_nuc_freeze else source_frame,
            frame_id=env4.frame_id,
            rgb_frame=None if env4.is_nuc_freeze else rgb_source_frame,
            rgb_sleeping=env4.rgb_sleeping,
        )
        outbox_counts = self._decision_engine.outbox.count_by_status()
        self._record_latency("stage5", (time.perf_counter() - t0) * 1000.0)

        now = time.perf_counter()
        with self._stats_lock:
            self._frames_processed += 1
            for alert in alerts:
                self._alerts_by_level[alert.level] += 1
                self._recent_alerts.append(alert)
            self._outbox_counts = outbox_counts
            self._fps_timestamps.append(now)
            if len(self._fps_timestamps) >= 2:
                span = self._fps_timestamps[-1] - self._fps_timestamps[0]
                fps = (len(self._fps_timestamps) - 1) / span if span > 1e-9 else 0.0
            else:
                fps = 0.0
            stage_lat_snapshot = dict(self._last_stage_latency_ms)
            recent_alerts_tuple = tuple(self._recent_alerts)

        roi_crop, roi_box = self._roi_adapter.latest_roi()
        snapshot = TelemetrySnapshot(
            frame_id=env4.frame_id,
            mono_ts=env4.mono_ts,
            wall_ts=env4.wall_ts,
            thermal_frame=env4.thermal_frame,
            rgb_frame=env4.rgb_frame,
            rgb_roi_crop=roi_crop,
            rgb_roi_box=roi_box,
            mog2_mask=env4.mog2_mask,
            freeze_boxes=env4.freeze_boxes,
            gate_status=env4.gate_status,
            weather_mode=env4.weather_mode,
            sensor_status=env4.effective_sensor_status,
            detections=env4.detections,
            tracks=env4.tracks,
            recent_alerts=recent_alerts_tuple,
            fps=fps,
            stage_latencies_ms=stage_lat_snapshot,
            dropped_counts=self.dropped_counts,
            outbox_counts=outbox_counts,
            rgb_enabled=self._config.capture.rgb_enabled,
            freeze_dilate_px=self._config.preprocess.mog2_freeze_dilate_px,
            daylight_phase=env4.daylight_phase,
            rgb_sleeping=env4.rgb_sleeping,
        )
        with self._snapshot_lock:
            self._latest_snapshot = snapshot
        return snapshot

    # ------------------------------------------------------------------
    # Mode 1: Deterministic synchronous execution
    # ------------------------------------------------------------------

    def run_deterministic(
        self,
        max_frames: int | None = None,
        *,
        on_snapshot: Callable[[TelemetrySnapshot], None] | None = None,
    ) -> PipelineSummary:
        """Run the full 5-stage pipeline synchronously frame-by-frame in one thread."""
        if self.is_running:
            raise RuntimeError("Cannot run deterministic mode while realtime threads are active.")
        if max_frames is not None and max_frames < 0:
            raise ValueError(f"max_frames must be >= 0 or None, got {max_frames}.")

        callback = on_snapshot if on_snapshot is not None else self._on_snapshot
        self._stop_event.clear()
        self._ensure_ready()
        self._reset_run_stats()

        processed = 0
        try:
            while not self._stop_event.is_set():
                if max_frames is not None and processed >= max_frames:
                    break

                t0 = time.perf_counter()
                packet = self._source.read()
                stage1_ms = (time.perf_counter() - t0) * 1000.0
                if packet is None:
                    break
                self._record_latency("stage1", stage1_ms)

                if packet.sensor_status == SensorStatus.NUC_FREEZE:
                    # Direct Stage 1 -> Stage 4 bypass (skipping Stages 2 & 3).
                    env3 = self._make_nuc_bypass_envelope(packet)
                else:
                    env2 = self._execute_stage2(packet)
                    env3 = self._execute_stage3(env2)

                env4 = self._execute_stage4(env3)
                snapshot = self._execute_stage5(env4)
                processed += 1

                if callback is not None:
                    callback(snapshot)
        finally:
            with self._stats_lock:
                self._run_finished_wall = time.perf_counter()

        return self.get_summary()

    # ------------------------------------------------------------------
    # Mode 2: Multi-threaded realtime execution
    # ------------------------------------------------------------------

    def start(self, max_frames: int | None = None) -> None:
        """Launch isolated Stage 1-5 worker threads coupled via DropOldestQueue."""
        if self.is_running:
            raise RuntimeError("PipelineOrchestrator is already running.")
        if max_frames is not None and max_frames < 0:
            raise ValueError(f"max_frames must be >= 0 or None, got {max_frames}.")

        self._stop_event.clear()
        self._stage1_done.clear()
        self._stage2_done.clear()
        self._stage3_done.clear()
        self._stage4_done.clear()
        self._stage5_done.clear()

        self._ensure_ready()
        self._reset_run_stats()

        q_cfg = self._config.queues
        self._q_cap_to_pre = DropOldestQueue[FramePacket](maxsize=q_cfg.capture_to_preprocess)
        self._q_pre_to_det = DropOldestQueue[_Stage2Envelope](
            maxsize=q_cfg.preprocess_to_detection
        )
        self._q_det_to_track = DropOldestQueue[_Stage3Envelope](
            maxsize=q_cfg.detection_to_tracking
        )
        self._q_track_to_dec = DropOldestQueue[_Stage4Envelope](
            maxsize=q_cfg.tracking_to_decision
        )

        self._threads = [
            threading.Thread(
                target=self._stage1_worker,
                args=(max_frames,),
                name="nrk-stage1-capture",
                daemon=True,
            ),
            threading.Thread(
                target=self._stage2_worker,
                name="nrk-stage2-preprocess",
                daemon=True,
            ),
            threading.Thread(
                target=self._stage3_worker,
                name="nrk-stage3-detection",
                daemon=True,
            ),
            threading.Thread(
                target=self._stage4_worker,
                name="nrk-stage4-tracking",
                daemon=True,
            ),
            threading.Thread(
                target=self._stage5_worker,
                name="nrk-stage5-decision",
                daemon=True,
            ),
        ]
        self._running = True
        for thread in self._threads:
            thread.start()

        logger.info(
            "PipelineOrchestrator started in realtime mode (workers=%d)",
            len(self._threads),
        )

    def wait_until_done(self, timeout: float | None = None) -> bool:
        """Wait for all pipeline stages to drain after source exhaustion."""
        return self._stage5_done.wait(timeout=timeout)

    def stop(self, timeout: float = 2.0) -> PipelineSummary:
        """Signal all worker threads to stop and join them cleanly within timeout."""
        self._stop_event.set()
        deadline = time.monotonic() + max(0.0, timeout)

        for thread in self._threads:
            remaining = max(0.0, deadline - time.monotonic())
            thread.join(timeout=remaining)
            if thread.is_alive():
                logger.warning(
                    "Worker thread %s did not exit within %.2fs timeout",
                    thread.name,
                    timeout,
                )

        self._running = False
        self._threads.clear()
        with self._stats_lock:
            if self._run_finished_wall == 0.0:
                self._run_finished_wall = time.perf_counter()

        logger.info("PipelineOrchestrator stopped cleanly")
        return self.get_summary()

    def _record_worker_error(self, stage_name: str, exc: BaseException) -> None:
        msg = f"{stage_name}: {type(exc).__name__}: {exc}"
        logger.exception("Unhandled error in %s worker", stage_name)
        with self._stats_lock:
            self._worker_errors.append(msg)

    def _stage1_worker(self, max_frames: int | None) -> None:
        assert self._q_cap_to_pre is not None
        assert self._q_det_to_track is not None

        pace_realtime = self._config.capture.replay.mode == "realtime"
        frame_period = 1.0 / self._config.capture.fps
        next_deadline = time.monotonic()
        emitted = 0

        try:
            while not self._stop_event.is_set():
                if max_frames is not None and emitted >= max_frames:
                    break

                t0 = time.perf_counter()
                packet = self._source.read()
                stage1_ms = (time.perf_counter() - t0) * 1000.0
                if packet is None:
                    break
                self._record_latency("stage1", stage1_ms)
                emitted += 1

                if packet.sensor_status == SensorStatus.NUC_FREEZE:
                    # Direct Stage 1 -> Stage 4 bypass (skipping Stages 2 & 3).
                    env3 = self._make_nuc_bypass_envelope(packet)
                    self._q_det_to_track.put_drop_oldest(env3)
                else:
                    self._q_cap_to_pre.put_drop_oldest(packet)

                if pace_realtime:
                    next_deadline += frame_period
                    wait_sec = next_deadline - time.monotonic()
                    if wait_sec > 0.0:
                        if self._stop_event.wait(wait_sec):
                            break
                    else:
                        next_deadline = time.monotonic()
        except Exception as exc:  # pragma: no cover - defensive guard
            self._record_worker_error("stage1", exc)
        finally:
            self._stage1_done.set()

    def _stage2_worker(self) -> None:
        assert self._q_cap_to_pre is not None
        assert self._q_pre_to_det is not None
        assert self._q_det_to_track is not None

        try:
            while not self._stop_event.is_set():
                try:
                    packet = self._q_cap_to_pre.get(timeout=_QUEUE_POLL_SEC)
                except queue.Empty:
                    if self._stage1_done.is_set():
                        break
                    continue

                if packet.sensor_status == SensorStatus.NUC_FREEZE:
                    env3 = self._make_nuc_bypass_envelope(packet)
                    self._q_det_to_track.put_drop_oldest(env3)
                    continue

                env2 = self._execute_stage2(packet)
                self._q_pre_to_det.put_drop_oldest(env2)
        except Exception as exc:  # pragma: no cover - defensive guard
            self._record_worker_error("stage2", exc)
        finally:
            self._stage2_done.set()

    def _stage3_worker(self) -> None:
        assert self._q_pre_to_det is not None
        assert self._q_det_to_track is not None

        try:
            while not self._stop_event.is_set():
                try:
                    env2 = self._q_pre_to_det.get(timeout=_QUEUE_POLL_SEC)
                except queue.Empty:
                    if self._stage2_done.is_set():
                        break
                    continue

                env3 = self._execute_stage3(env2)
                self._q_det_to_track.put_drop_oldest(env3)
        except Exception as exc:  # pragma: no cover - defensive guard
            self._record_worker_error("stage3", exc)
        finally:
            self._stage3_done.set()

    def _stage4_worker(self) -> None:
        assert self._q_det_to_track is not None
        assert self._q_track_to_dec is not None

        try:
            while not self._stop_event.is_set():
                try:
                    env3 = self._q_det_to_track.get(timeout=_QUEUE_POLL_SEC)
                except queue.Empty:
                    if self._stage1_done.is_set() and self._stage3_done.is_set():
                        break
                    continue

                # Monotonic guard prevents a delayed pre-NUC frame from prematurely unfreezing NUC.
                if env3.batch.frame_id <= self._last_stage4_frame_id:
                    logger.debug(
                        "Dropping stale out-of-order frame in Stage 4 (frame_id=%d <= %d)",
                        env3.batch.frame_id,
                        self._last_stage4_frame_id,
                        extra={"frame_id": env3.batch.frame_id},
                    )
                    continue
                self._last_stage4_frame_id = env3.batch.frame_id

                env4 = self._execute_stage4(env3)
                self._q_track_to_dec.put_drop_oldest(env4)
        except Exception as exc:  # pragma: no cover - defensive guard
            self._record_worker_error("stage4", exc)
        finally:
            self._stage4_done.set()

    def _stage5_worker(self) -> None:
        assert self._q_track_to_dec is not None

        try:
            while not self._stop_event.is_set():
                try:
                    env4 = self._q_track_to_dec.get(timeout=_QUEUE_POLL_SEC)
                except queue.Empty:
                    if self._stage4_done.is_set():
                        break
                    continue

                self._execute_stage5(env4)
        except Exception as exc:  # pragma: no cover - defensive guard
            self._record_worker_error("stage5", exc)
        finally:
            self._stage5_done.set()
            with self._stats_lock:
                if self._run_finished_wall == 0.0:
                    self._run_finished_wall = time.perf_counter()

    # ------------------------------------------------------------------
    # Resource cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Stop active worker threads and release Stage 1, 3, and 5 resources."""
        if self._closed:
            return
        if self._threads:
            self.stop()
        if self._source_opened:
            self._source.close()
            self._source_opened = False
        if self._detector_warmed or self._owns_detector:
            self._detector.close()
            self._detector_warmed = False
        if self._owns_decision_engine:
            self._decision_engine.close()
        self._closed = True

    def __enter__(self) -> PipelineOrchestrator:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
