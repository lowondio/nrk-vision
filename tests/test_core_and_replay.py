"""Unit tests for Wave 0 core contracts, config, queues, and ReplayFrameSource."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import FrozenInstanceError
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from nrk_vision.core.config import (
    AppConfig,
    CaptureConfig,
    DecisionConfig,
    PreprocessConfig,
    QueueConfig,
    ReplayConfig,
    TrackingConfig,
    load_config,
)
from nrk_vision.core.contracts import (
    AlertPacket,
    Detection,
    DetectionBatch,
    FramePacket,
    PreprocessOutput,
    TrackEvent,
    TrackFeedback,
)
from nrk_vision.core.enums import (
    AlertLevel,
    DetectionSource,
    DistanceSector,
    SensorStatus,
    TrackState,
    WeatherMode,
)
from nrk_vision.core.queues import DropOldestQueue
from nrk_vision.stage1_capture import ReplayFrameSource

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"


def _write_png_unicode(path: Path, image: np.ndarray) -> None:
    """Write a PNG file safely even if path contains non-ASCII characters on Windows."""
    ok, encoded = cv2.imencode(".png", image)
    assert ok, f"Failed to encode image for {path}"
    encoded.tofile(path)


def _create_synthetic_dataset(
    base_dir: Path,
    count: int = 8,
    *,
    with_rgb: bool = True,
) -> tuple[Path, Path | None]:
    thermal_dir = base_dir / "thermal"
    thermal_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir: Path | None = None
    if with_rgb:
        rgb_dir = base_dir / "rgb"
        rgb_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(count):
        # Distinct pixel intensity per frame so ordering and NUC freeze repetition can be verified.
        thermal_img = np.full((64, 80), fill_value=(idx + 1) * 20, dtype=np.uint8)
        _write_png_unicode(thermal_dir / f"frame_{idx}.png", thermal_img)

        if rgb_dir is not None:
            rgb_img = np.full((96, 128, 3), fill_value=(idx + 1) * 15, dtype=np.uint8)
            _write_png_unicode(rgb_dir / f"rgb_{idx}.png", rgb_img)

    return thermal_dir, rgb_dir


# ---------------------------------------------------------------------------
# Enums & Contracts
# ---------------------------------------------------------------------------


def test_enums_have_expected_values() -> None:
    assert {m.value for m in SensorStatus} == {"OK", "NUC_FREEZE", "DEGRADED", "STREAM_FROZEN"}
    assert {m.value for m in WeatherMode} == {
        "NORMAL",
        "LOW_VISIBILITY",
        "PRECIPITATION",
        "HIGH_WIND",
        "HEAT",
        "DIRTY_LENS",
    }
    assert {m.value for m in TrackState} == {
        "MONITORING",
        "CANDIDATE",
        "TRACKING",
        "LOST",
        "VERIFIED",
    }
    assert {m.value for m in AlertLevel} == {"L0_LOG", "L1_SILENT", "L2_ALERT", "L3_URGENT"}
    assert {m.value for m in DistanceSector} == {"CLOSE", "MEDIUM", "FAR"}
    assert {m.value for m in DetectionSource} == {"THERMAL", "RGB", "FUSED"}


def test_contracts_instantiation_and_immutability() -> None:
    frame = np.zeros((512, 640), dtype=np.uint8)
    packet = FramePacket(frame_id=1, mono_ts=0.033, wall_ts=1700000000.0, thermal_frame=frame)
    assert packet.sensor_status is SensorStatus.OK
    with pytest.raises(FrozenInstanceError):
        packet.frame_id = 2  # type: ignore[misc]

    prep = PreprocessOutput(
        frame_id=1,
        mono_ts=0.033,
        tensor_thermal=np.zeros((1, 1, 512, 640), dtype=np.float32),
        motion_triggered=True,
        weather_mode=WeatherMode.NORMAL,
        roi_projector_ready=True,
        original_ref_id=1,
    )
    assert prep.original_ref_id == 1

    det = Detection(
        bbox_xyxy=(10.0, 20.0, 40.0, 80.0),
        confidence=0.82,
        source=DetectionSource.THERMAL,
    )
    assert det.class_name == "person"

    batch = DetectionBatch(
        frame_id=1,
        mono_ts=0.033,
        detections=(det,),
        weather_mode=WeatherMode.NORMAL,
    )
    assert batch.sensor_status is SensorStatus.OK

    fb = TrackFeedback(frame_id=1, active_boxes_xyxy=(det.bbox_xyxy,))
    assert len(fb.active_boxes_xyxy) == 1

    event = TrackEvent(
        track_id=7,
        state=TrackState.VERIFIED,
        bbox_xyxy=det.bbox_xyxy,
        integral_score=0.79,
        source=DetectionSource.FUSED,
        azimuth_deg=-12.5,
        distance_sector=DistanceSector.MEDIUM,
        duration_sec=2.1,
        group_size=1,
        flags=("rgb_confirmed",),
    )
    alert = AlertPacket(
        event_id="evt-001",
        level=AlertLevel.L2_ALERT,
        track_events=(event,),
        mono_ts=2.1,
        wall_ts=1700000002.1,
        weather_flags=("normal",),
    )
    assert alert.level is AlertLevel.L2_ALERT


# ---------------------------------------------------------------------------
# Config Loading & Validation
# ---------------------------------------------------------------------------


def test_load_default_and_profile_configs() -> None:
    default_cfg = load_config(CONFIGS_DIR / "default.yaml")
    assert isinstance(default_cfg, AppConfig)
    assert default_cfg.profile == "default"
    assert set(default_cfg.weather_profiles.keys()) == set(WeatherMode)
    assert default_cfg.weather_profiles[WeatherMode.HEAT].require_rgb_for_l2 is True
    assert default_cfg.weather_profiles[WeatherMode.HIGH_WIND].enable_stabilization is True

    dev_cfg = load_config(
        CONFIGS_DIR / "default.yaml",
        CONFIGS_DIR / "profiles" / "dev_replay.yaml",
    )
    assert dev_cfg.profile == "dev_replay"
    assert dev_cfg.capture.replay.mode == "deterministic"
    assert dev_cfg.capture.replay.nuc_freeze_ranges == [(40, 48)]
    assert dev_cfg.detection.device == "cpu"

    jetson_cfg = load_config(
        CONFIGS_DIR / "default.yaml",
        CONFIGS_DIR / "profiles" / "jetson_prod.yaml",
    )
    assert jetson_cfg.profile == "jetson_prod"
    assert jetson_cfg.capture.fps == 60.0
    assert jetson_cfg.detection.device == "cuda:0"
    assert jetson_cfg.detection.precision == "fp16"


def test_config_validation_t2_ge_t1() -> None:
    valid = TrackingConfig(t1_candidate_threshold=0.5, t2_verified_threshold=0.5)
    assert valid.t2_verified_threshold == valid.t1_candidate_threshold

    with pytest.raises(ValidationError, match="T2"):
        TrackingConfig(t1_candidate_threshold=0.7, t2_verified_threshold=0.4)


@pytest.mark.parametrize("bad_maxsize", [0, -1, 3, 10])
def test_config_validation_queue_maxsize_bounds(bad_maxsize: int) -> None:
    with pytest.raises(ValidationError):
        QueueConfig(maxsize=bad_maxsize)


def test_config_validation_positive_timers_and_ranges() -> None:
    with pytest.raises(ValidationError):
        CaptureConfig(fps=0.0)
    with pytest.raises(ValidationError):
        PreprocessConfig(forced_wakeup_sec=-0.5)
    with pytest.raises(ValidationError):
        TrackingConfig(lost_hold_sec=0.0)
    with pytest.raises(ValidationError):
        DecisionConfig(track_cooldown_sec=-1.0)
    with pytest.raises(ValidationError):
        ReplayConfig(nuc_freeze_ranges=[(10, 5)])
    with pytest.raises(ValidationError):
        ReplayConfig(nuc_freeze_ranges=[(-1, 3)])


# ---------------------------------------------------------------------------
# DropOldestQueue
# ---------------------------------------------------------------------------


def test_drop_oldest_queue_eviction_and_counter() -> None:
    q: DropOldestQueue[int] = DropOldestQueue(maxsize=2)
    assert q.empty()
    assert q.dropped_count == 0

    assert q.put_drop_oldest(1) is False
    assert q.put_drop_oldest(2) is False
    assert q.qsize() == 2
    assert q.dropped_count == 0

    # Pushing 3 evicts 1; pushing 4 evicts 2.
    assert q.put_drop_oldest(3) is True
    assert q.put_drop_oldest(4) is True
    assert q.qsize() == 2
    assert q.dropped_count == 2

    assert q.get_nowait() == 3
    assert q.get_nowait() == 4
    assert q.empty()

    with pytest.raises(queue.Empty):
        q.get_nowait()
    with pytest.raises(queue.Empty):
        q.get(timeout=0.01)


def test_drop_oldest_queue_invalid_maxsize_and_capacity_one() -> None:
    with pytest.raises(ValueError):
        DropOldestQueue(maxsize=0)
    with pytest.raises(ValueError):
        DropOldestQueue(maxsize=3)

    q: DropOldestQueue[str] = DropOldestQueue(maxsize=1)
    assert q.put_drop_oldest("old") is False
    assert q.put_drop_oldest("new") is True
    assert q.dropped_count == 1
    assert q.get_nowait() == "new"


def test_drop_oldest_queue_thread_safety() -> None:
    q: DropOldestQueue[int] = DropOldestQueue(maxsize=2)
    received: list[int] = []
    done = threading.Event()

    def producer() -> None:
        for i in range(100):
            q.put_drop_oldest(i)
        done.set()

    def consumer() -> None:
        while not (done.is_set() and q.empty()):
            try:
                received.append(q.get(timeout=0.02))
            except queue.Empty:
                continue

    t_prod = threading.Thread(target=producer)
    t_cons = threading.Thread(target=consumer)
    t_prod.start()
    t_cons.start()
    t_prod.join(timeout=2.0)
    t_cons.join(timeout=2.0)

    assert len(received) + q.dropped_count == 100
    assert received == sorted(received)


# ---------------------------------------------------------------------------
# ReplayFrameSource
# ---------------------------------------------------------------------------


def test_replay_source_deterministic_mode_and_nuc_freeze(tmp_path: Path) -> None:
    thermal_dir, rgb_dir = _create_synthetic_dataset(tmp_path, count=11, with_rgb=True)
    fps = 25.0
    cfg = CaptureConfig(
        fps=fps,
        rgb_enabled=True,
        replay=ReplayConfig(
            mode="deterministic",
            thermal_source=str(thermal_dir),
            rgb_source=str(rgb_dir),
            start_mono_ts=10.0,
            start_wall_ts=1700000000.0,
            nuc_freeze_ranges=[(3, 5)],
        ),
    )

    with ReplayFrameSource(cfg) as source:
        packets = list(source)

    assert len(packets) == 11
    for idx, pkt in enumerate(packets):
        assert pkt.frame_id == idx
        assert pkt.mono_ts == pytest.approx(10.0 + idx / fps, abs=1e-9)
        assert pkt.wall_ts == pytest.approx(1700000000.0 + idx / fps, abs=1e-9)
        assert pkt.rgb_frame is not None
        assert pkt.rgb_frame.shape == (96, 128, 3)

    # Frame 2 is last normal frame before NUC freeze range [3, 5].
    frozen_pixel = int(packets[2].thermal_frame[0, 0])
    assert frozen_pixel == 3 * 20  # frame_2 has value (2 + 1) * 20

    for idx in (3, 4, 5):
        assert packets[idx].sensor_status is SensorStatus.NUC_FREEZE
        assert packets[idx].metadata["nuc_injected"] is True
        assert int(packets[idx].thermal_frame[0, 0]) == frozen_pixel

    # Frame 6 resumes normal updates with its own pixel intensity.
    assert packets[6].sensor_status is SensorStatus.OK
    assert packets[6].metadata["nuc_injected"] is False
    assert int(packets[6].thermal_frame[0, 0]) == 7 * 20
    # Verify natural sort order placed frame_10 at index 10 (not right after frame_1).
    assert int(packets[10].thermal_frame[0, 0]) == 11 * 20


def test_replay_source_realtime_mode_with_drop_oldest_queue(tmp_path: Path) -> None:
    thermal_dir, _ = _create_synthetic_dataset(tmp_path, count=6, with_rgb=False)
    cfg = CaptureConfig(
        fps=120.0,
        rgb_enabled=False,
        replay=ReplayConfig(
            mode="realtime",
            thermal_source=str(thermal_dir),
            loop=True,
            nuc_freeze_ranges=[(2, 3)],
        ),
    )

    out_q: DropOldestQueue[FramePacket] = DropOldestQueue(maxsize=2)
    source = ReplayFrameSource(cfg)
    source.start(out_q)
    try:
        assert source.is_running
        # Wait briefly without consuming so DropOldestQueue experiences evictions.
        deadline = time.monotonic() + 1.5
        while out_q.dropped_count < 3 and time.monotonic() < deadline:
            time.sleep(0.01)

        assert out_q.dropped_count >= 3
        first = out_q.get(timeout=0.5)
        second = out_q.get(timeout=0.5)
        assert second.frame_id > first.frame_id
        assert second.mono_ts >= first.mono_ts
        assert first.rgb_frame is None
    finally:
        source.close()

    assert not source.is_running


def test_replay_source_lifecycle_guards(tmp_path: Path) -> None:
    thermal_dir, _ = _create_synthetic_dataset(tmp_path, count=2, with_rgb=False)
    cfg = CaptureConfig(
        fps=30.0,
        replay=ReplayConfig(mode="deterministic", thermal_source=str(thermal_dir)),
    )
    source = ReplayFrameSource(cfg)

    with pytest.raises(RuntimeError, match="opened"):
        source.read()

    out_q: DropOldestQueue[FramePacket] = DropOldestQueue(maxsize=2)
    with pytest.raises(RuntimeError, match="realtime"):
        source.start(out_q)
