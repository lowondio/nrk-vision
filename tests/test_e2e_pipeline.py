"""End-to-end integration tests for the 5-stage NRK Thermal Vision pipeline."""

from __future__ import annotations

import dataclasses
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from nrk_vision.core.config import (
    AppConfig,
    CaptureConfig,
    DecisionConfig,
    PreprocessConfig,
    ReplayConfig,
    TrackingConfig,
)
from nrk_vision.core.contracts import FrameArray, FramePacket, TrackFeedback
from nrk_vision.core.enums import (
    AlertLevel,
    DetectionSource,
    SensorStatus,
    TrackState,
    WeatherMode,
)
from nrk_vision.pipeline import (
    DebugHUD,
    GeometryRoiCropperAdapter,
    PipelineOrchestrator,
    TelemetrySnapshot,
)
from nrk_vision.stage2_preprocess import CameraCalibration, Stage2Params, Stage2Preprocessor
from nrk_vision.stage3_detection import MockDetector
from nrk_vision.stage5_decisions import ConsoleNotifier


def _make_textured_thermal_bg(height: int = 512, width: int = 640, seed: int = 11) -> FrameArray:
    """Create a realistic high-contrast thermal background that stays in WeatherMode.NORMAL."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    pattern = (
        85.0
        + 28.0 * np.sin(xx / 18.0) * np.cos(yy / 20.0)
        + 18.0 * np.sin((xx + yy) / 14.0)
        + rng.normal(0.0, 4.0, size=(height, width))
    )
    frame = np.clip(pattern, 30.0, 165.0).astype(np.uint8)
    # Crisp non-saturated static landmarks ensure high Laplacian sharpness without bright blobs.
    cv2.rectangle(frame, (30, 30), (140, 120), 160, thickness=2)
    cv2.circle(frame, (520, 120), 35, 45, thickness=2)
    return frame


def _write_png_sequence(directory: Path, frames: list[FrameArray]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for idx, frame in enumerate(frames):
        ok, encoded = cv2.imencode(".png", frame)
        assert ok, f"Failed to encode synthetic frame {idx}"
        (directory / f"frame_{idx:04d}.png").write_bytes(encoded.tobytes())


def _write_test_calibration(path: Path) -> Path:
    data = {
        "K_th": [[600.0, 0.0, 320.0], [0.0, 600.0, 256.0], [0.0, 0.0, 1.0]],
        "D_th": [0.0, 0.0, 0.0, 0.0, 0.0],
        "K_rgb": [[2400.0, 0.0, 1920.0], [0.0, 2400.0, 1080.0], [0.0, 0.0, 1.0]],
        "D_rgb": [0.0, 0.0, 0.0, 0.0, 0.0],
        "H": [[6.0, 0.0, 0.0], [0.0, 4.0, 56.0], [0.0, 0.0, 1.0]],
        "rgb_width": 3840,
        "rgb_height": 2160,
        "delta_offset_ms": 0.0,
    }
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Stage 2 Config Binding Guard (All 35 Fields)
# ---------------------------------------------------------------------------


def test_stage2_params_from_config_transfers_all_35_fields(tmp_path: Path) -> None:
    """Verify all 35 supplemental PreprocessConfig fields transfer into Stage2Params."""
    cal_file = _write_test_calibration(tmp_path / "calib.yaml")

    overrides: dict[str, Any] = {
        "fire_pixel_threshold": 230,
        "fire_area_ratio_threshold": 0.025,
        "agc_clamp_min": 35,
        "agc_clamp_max": 205,
        "stabilization_shift_px_threshold": 2.25,
        "max_stabilization_shift_px": 30.0,
        "critical_shake_px_threshold": 22.0,
        "phase_corr_min_response": 0.25,
        "weather_classification_enabled": False,
        "weather_forced_mode": WeatherMode.HEAT,
        "weather_enabled_modes": {
            WeatherMode.HIGH_WIND: True,
            WeatherMode.DIRTY_LENS: False,
            WeatherMode.PRECIPITATION: False,
            WeatherMode.LOW_VISIBILITY: False,
            WeatherMode.HEAT: False,
        },
        "weather_hysteresis_frames": 5,
        "high_wind_shift_px_min": 6.5,
        "dirty_lens_laplacian_max": 22.0,
        "dirty_lens_static_spot_ratio_min": 0.04,
        "dirty_lens_static_spot_frames": 12,
        "dirty_lens_spot_dark_threshold": 30,
        "dirty_lens_spot_diff_max": 4.5,
        "heat_thermal_std_max": 16.0,
        "heat_thermal_range_max": 55.0,
        "heat_ambient_temp_c_min": 34.0,
        "precip_noise_ratio_min": 0.03,
        "precip_high_freq_diff_threshold": 26.0,
        "low_vis_contrast_max": 24.0,
        "low_vis_rgb_edge_density_max": 0.03,
        "low_vis_humidity_pct_min": 82.0,
        "mog2_detect_shadows": True,
        "mog2_learning_rate": 0.07,
        "mog2_freeze_dilate_px": 9,
        "bg_anomaly_alpha": 0.05,
        "bg_anomaly_hot_threshold": 195.0,
        "static_mask_polygons": (((0, 0), (40, 0), (40, 40)),),
        "calibration_path": str(cal_file),
        "roi_velocity_lead_sec": 0.12,
        "tensor_channels": 3,
    }

    param_fields = dataclasses.fields(Stage2Params)
    assert len(param_fields) == 35
    assert set(overrides.keys()) == {f.name for f in param_fields}

    app_cfg = AppConfig(
        preprocess=PreprocessConfig(**overrides),
        decision=DecisionConfig(storage_dir=str(tmp_path / "alerts")),
    )
    default_params = Stage2Params()
    bound_params = Stage2Params.from_config(app_cfg.preprocess)

    for field_info in param_fields:
        name = field_info.name
        actual = getattr(bound_params, name)
        expected = getattr(app_cfg.preprocess, name)
        if name == "weather_enabled_modes":
            expected = frozenset(
                mode
                for mode, is_enabled in expected.items()
                if is_enabled and mode is not WeatherMode.NORMAL
            )
        default_val = getattr(default_params, name)
        assert actual == expected, f"Field {name!r} did not transfer from PreprocessConfig"
        assert actual != default_val, f"Override for {name!r} matched default; check test setup"

    # Confirm PipelineOrchestrator wires Stage2Params.from_config(config.preprocess) into Stage 2.
    with PipelineOrchestrator(config=app_cfg) as orchestrator:
        assert orchestrator.preprocessor._params == bound_params  # noqa: SLF001
        assert orchestrator.preprocessor.geometry.is_ready is True


# ---------------------------------------------------------------------------
# 2. E2E Deterministic Full Lifecycle (MOG2 Freeze -> VERIFIED -> L2/L3 + Disk + SQLite)
# ---------------------------------------------------------------------------


def test_e2e_deterministic_full_lifecycle(tmp_path: Path) -> None:
    """Empty scene -> target arrives -> stops 40 frames -> MOG2 freeze -> VERIFIED -> L2/L3."""
    bg = _make_textured_thermal_bg(512, 640, seed=17)
    thermal_dir = tmp_path / "thermal"
    out_dir = tmp_path / "out_alerts"

    # Build 50 frames: 5 empty -> 5 moving approach -> 40 completely stationary frames.
    frames: list[FrameArray] = []
    for _ in range(5):
        frames.append(bg.copy())

    # Approach (frames 5..9): person moves from x=290 to x=306 (height=36 px -> MEDIUM sector).
    for step in range(5):
        f = bg.copy()
        x1 = 290 + step * 4
        y1 = 220
        f[y1 : y1 + 36, x1 : x1 + 18] = 235
        frames.append(f)

    # Stationary hold for 40 frames (frames 10..49) at exact fixed coordinates (306, 220, 324, 256).
    for _ in range(40):
        f = bg.copy()
        f[220:256, 306:324] = 235
        frames.append(f)

    _write_png_sequence(thermal_dir, frames)

    config = AppConfig(
        capture=CaptureConfig(
            fps=20.0,
            rgb_enabled=False,
            replay=ReplayConfig(
                mode="deterministic",
                thermal_source=str(thermal_dir),
                rgb_source=None,
            ),
        ),
        preprocess=PreprocessConfig(
            # Fast MOG2 learning + long forced_wakeup ensures ONLY selective freeze sustains
            # motion_triggered across all 40 stationary frames.
            mog2_history=25,
            mog2_var_threshold=16.0,
            mog2_min_motion_area_px=30,
            mog2_learning_rate=0.12,
            mog2_freeze_dilate_px=4,
            forced_wakeup_sec=10.0,
            original_buffer_frames=120,
        ),
        tracking=TrackingConfig(
            t1_candidate_threshold=0.35,
            t2_verified_threshold=0.65,
            confirm_frames_n=5,
            lost_hold_sec=3.0,
        ),
        decision=DecisionConfig(
            alert_min_duration_sec=1.0,
            track_cooldown_sec=30.0,
            storage_dir=str(out_dir),
            clip_pre_event_sec=2.0,
            clip_post_event_sec=1.0,
        ),
    )

    snapshots: list[TelemetrySnapshot] = []
    notifier = ConsoleNotifier(link_available=True, clip_bandwidth_available=True)

    with PipelineOrchestrator(
        config=config,
        detector_backend="mock",
        notifier=notifier,
    ) as orchestrator:
        summary = orchestrator.run_deterministic(on_snapshot=snapshots.append)

        assert summary.frames_processed == len(frames)
        assert summary.worker_errors == ()
        # Empty frames skipped the detector via MOG2 gate.
        assert summary.detector_skipped >= 4

        # Verify MOG2 selective freeze held the stationary target across all 40 stationary frames.
        stationary_snaps = snapshots[10:50]
        assert len(stationary_snaps) == 40
        for snap in stationary_snaps:
            assert snap.gate_status == "OPEN", (
                f"Expected MOG2 gate OPEN via selective freeze on stationary frame "
                f"{snap.frame_id}, got {snap.gate_status}"
            )
            assert len(snap.freeze_boxes) >= 1
            assert len(snap.tracks) >= 1

        # Track transitioned to VERIFIED and preserved a single track_id throughout stationary hold.
        verified_ids = {
            trk.track_id
            for snap in stationary_snaps
            for trk in snap.tracks
            if trk.state == TrackState.VERIFIED
        }
        assert len(verified_ids) == 1
        assert stationary_snaps[-1].tracks[0].state == TrackState.VERIFIED

        # Stage 5 emitted an L2/L3 alert, persisted metadata+clip to disk, and queued into SQLite.
        alertable_count = (
            summary.alerts_by_level[AlertLevel.L2_ALERT]
            + summary.alerts_by_level[AlertLevel.L3_URGENT]
        )
        assert alertable_count >= 1

        outbox_db = out_dir / "outbox.db"
        assert outbox_db.is_file()
        records = orchestrator.decision_engine.outbox.list_records()
        assert len(records) >= 1
        alert_record = records[0]
        assert alert_record.level in (AlertLevel.L2_ALERT, AlertLevel.L3_URGENT)

        artifacts = orchestrator.decision_engine.get_saved_artifacts(alert_record.event_id)
        assert artifacts is not None
        assert artifacts.metadata_path.is_file()
        assert artifacts.crop_path is not None and artifacts.crop_path.is_file()
        assert artifacts.clip_path is not None and artifacts.clip_path.is_file()
        assert artifacts.clip_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# 3. E2E NUC_FREEZE Direct Bypass Preserves track_id
# ---------------------------------------------------------------------------


def test_e2e_nuc_freeze_preserves_track_id(tmp_path: Path) -> None:
    """NUC_FREEZE mid-track bypasses Stages 2-3 completely and preserves track_id on resume."""
    bg = _make_textured_thermal_bg(512, 640, seed=23)
    thermal_dir = tmp_path / "thermal_nuc"
    out_dir = tmp_path / "out_nuc"

    frames: list[FrameArray] = []
    # 4 empty frames
    for _ in range(4):
        frames.append(bg.copy())
    # 36 frames with person (frames 4..39); NUC_FREEZE injected on frames 16..25 (10 frames).
    for idx in range(36):
        f = bg.copy()
        x1 = 260 + min(12, idx)
        f[210:248, x1 : x1 + 18] = 232
        frames.append(f)

    _write_png_sequence(thermal_dir, frames)

    nuc_start, nuc_end = 16, 25
    nuc_ids = set(range(nuc_start, nuc_end + 1))

    config = AppConfig(
        capture=CaptureConfig(
            fps=20.0,
            rgb_enabled=False,
            replay=ReplayConfig(
                mode="deterministic",
                thermal_source=str(thermal_dir),
                rgb_source=None,
                nuc_freeze_ranges=[(nuc_start, nuc_end)],
            ),
        ),
        preprocess=PreprocessConfig(
            mog2_history=30,
            mog2_learning_rate=0.08,
            forced_wakeup_sec=5.0,
        ),
        tracking=TrackingConfig(
            confirm_frames_n=4,
            lost_hold_sec=2.0,
            nuc_hold_extra_sec=2.0,
        ),
        decision=DecisionConfig(storage_dir=str(out_dir)),
    )

    stage2_seen_ids: list[int] = []

    class _SpyStage2(Stage2Preprocessor):
        def process(self, packet: FramePacket, feedback: TrackFeedback | None = None):  # type: ignore[override]
            stage2_seen_ids.append(packet.frame_id)
            return super().process(packet, feedback=feedback)

    spy_stage2 = _SpyStage2(config, params=Stage2Params.from_config(config.preprocess))
    mock_thermal = MockDetector(source=DetectionSource.THERMAL, conf_threshold=0.25)

    snapshots: list[TelemetrySnapshot] = []
    with PipelineOrchestrator(
        config=config,
        preprocessor=spy_stage2,
        thermal_detector=mock_thermal,
    ) as orchestrator:
        summary = orchestrator.run_deterministic(on_snapshot=snapshots.append)

    assert summary.frames_processed == len(frames)
    assert summary.nuc_freeze_frames == len(nuc_ids)

    # Stages 2 and 3 MUST NOT process any NUC_FREEZE frame_id.
    assert nuc_ids.isdisjoint(stage2_seen_ids)
    assert nuc_ids.isdisjoint(mock_thermal.called_frame_ids)

    pre_nuc_snap = snapshots[nuc_start - 1]
    during_nuc_snaps = snapshots[nuc_start : nuc_end + 1]
    post_nuc_snaps = snapshots[nuc_end + 1 :]

    assert len(pre_nuc_snap.tracks) == 1
    original_track_id = pre_nuc_snap.tracks[0].track_id

    for snap in during_nuc_snaps:
        assert snap.sensor_status == SensorStatus.NUC_FREEZE
        assert snap.gate_status == "NUC_FREEZE"
        assert len(snap.tracks) == 1
        assert snap.tracks[0].track_id == original_track_id
        assert "nuc_freeze_hold" in snap.tracks[0].flags

    assert len(post_nuc_snaps) > 5
    for snap in post_nuc_snaps:
        assert snap.sensor_status == SensorStatus.OK
        assert len(snap.tracks) == 1
        assert snap.tracks[0].track_id == original_track_id


# ---------------------------------------------------------------------------
# 4. E2E Multi-Threaded Realtime Start/Stop Without Deadlock (< 2s)
# ---------------------------------------------------------------------------


def test_e2e_realtime_multithreaded_no_deadlock(tmp_path: Path) -> None:
    """Start orchestrator in realtime mode, process frames, and stop cleanly in < 2s."""
    bg = _make_textured_thermal_bg(256, 320, seed=31)
    thermal_dir = tmp_path / "thermal_rt"
    out_dir = tmp_path / "out_rt"

    frames: list[FrameArray] = []
    for idx in range(25):
        f = bg.copy()
        if idx >= 4:
            x1 = 130 + (idx % 6)
            f[90:132, x1 : x1 + 18] = 235
        frames.append(f)
    _write_png_sequence(thermal_dir, frames)

    config = AppConfig(
        capture=CaptureConfig(
            fps=60.0,
            thermal_width=320,
            thermal_height=256,
            rgb_enabled=False,
            replay=ReplayConfig(
                mode="realtime",
                thermal_source=str(thermal_dir),
                rgb_source=None,
                loop=True,
            ),
        ),
        preprocess=PreprocessConfig(
            tensor_width=320,
            tensor_height=256,
            mog2_history=20,
            forced_wakeup_sec=1.0,
        ),
        decision=DecisionConfig(
            alert_min_duration_sec=0.2,
            storage_dir=str(out_dir),
        ),
    )

    with PipelineOrchestrator(config=config, detector_backend="mock") as orchestrator:
        orchestrator.start()
        assert orchestrator.is_running

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if orchestrator.get_summary().frames_processed >= 8:
                break
            time.sleep(0.02)

        stop_start = time.monotonic()
        summary = orchestrator.stop(timeout=2.0)
        stop_elapsed = time.monotonic() - stop_start

        assert summary.frames_processed >= 8
        assert summary.worker_errors == ()
        assert stop_elapsed < 2.0
        assert not orchestrator.is_running

        # Verify SQLite outbox remains safely readable from main thread after realtime worker exit.
        _ = orchestrator.decision_engine.outbox.count_by_status()

    lingering = [t.name for t in threading.enumerate() if t.name.startswith("nrk-stage")]
    assert lingering == []


# ---------------------------------------------------------------------------
# 5. ROI Adapter + DebugHUD Headless & MP4 Rendering Smoke Test
# ---------------------------------------------------------------------------


def test_roi_adapter_and_debug_hud_headless_video(tmp_path: Path) -> None:
    """Verify GeometryRoiCropperAdapter and 4-panel DebugHUD headless rendering + video export."""
    cal_file = _write_test_calibration(tmp_path / "calib.yaml")
    cal = CameraCalibration.from_yaml(cal_file)
    prep = Stage2Preprocessor(PreprocessConfig(roi_padding_ratio=0.30), calibration=cal)
    adapter = GeometryRoiCropperAdapter(prep.geometry)

    rgb_4k = np.full((2160, 3840, 3), 90, dtype=np.uint8)
    cv2.rectangle(rgb_4k, (1800, 800), (2000, 1200), (40, 210, 60), -1)

    projected = adapter.crop_rgb_roi(rgb_4k, (300.0, 200.0, 320.0, 240.0))
    assert projected is not None
    crop_img, roi_xyxy = projected
    assert crop_img.ndim == 3 and crop_img.size > 0
    assert all(isinstance(v, int) for v in roi_xyxy)
    assert roi_xyxy[2] > roi_xyxy[0] and roi_xyxy[3] > roi_xyxy[1]

    cached_crop, cached_box = adapter.latest_roi()
    assert cached_crop is not None
    assert cached_box == roi_xyxy

    thermal = _make_textured_thermal_bg(512, 640, seed=5)
    mog2_mask = np.zeros((512, 640), dtype=np.uint8)
    mog2_mask[200:240, 300:320] = 255

    snap_with_roi = TelemetrySnapshot(
        frame_id=12,
        mono_ts=0.4,
        wall_ts=1700000000.4,
        thermal_frame=thermal,
        rgb_frame=None,
        rgb_roi_crop=cached_crop,
        rgb_roi_box=cached_box,
        mog2_mask=mog2_mask,
        freeze_boxes=((300.0, 200.0, 320.0, 240.0),),
        gate_status="OPEN",
        weather_mode=WeatherMode.NORMAL,
        sensor_status=SensorStatus.OK,
        detections=(),
        tracks=(),
        recent_alerts=(),
        fps=30.0,
        stage_latencies_ms={
            "stage1": 0.4,
            "stage2": 2.1,
            "stage3": 0.8,
            "stage4": 0.5,
            "stage5": 0.3,
        },
        dropped_counts={
            "capture_to_preprocess": 0,
            "preprocess_to_detection": 0,
            "detection_to_tracking": 0,
            "tracking_to_decision": 0,
        },
        outbox_counts={},
        rgb_enabled=True,
        freeze_dilate_px=4,
    )
    snap_degraded = dataclasses.replace(
        snap_with_roi,
        frame_id=13,
        rgb_roi_crop=None,
        rgb_roi_box=None,
        rgb_frame=None,
        gate_status="SKIPPED",
        sensor_status=SensorStatus.DEGRADED,
    )

    video_out = tmp_path / "hud_test.mp4"
    with DebugHUD(width=1280, height=720, headless=True, save_video_path=video_out) as hud:
        canvas1 = hud.render(snap_with_roi)
        assert canvas1.shape == (720, 1280, 3)
        assert canvas1.dtype == np.uint8

        assert hud.update(snap_with_roi) is True
        assert hud.update(snap_degraded) is True
        recorded_path = hud.video_path

    assert recorded_path is not None and recorded_path.is_file()
    assert recorded_path.stat().st_size > 0


def test_e2e_baked_in_stationary_target_holds_gate_open_until_track_closes(
    tmp_path: Path,
) -> None:
    """Target stationary from frame 0 wakes on forced_wakeup, then stays TRACK_HOLD continuously."""
    bg = _make_textured_thermal_bg(512, 640, seed=42)
    static_with_person = bg.copy()
    # Stationary warm person silhouette present from frame 0 (baked into initial MOG2 model,
    # while staying below the hot-rock bg_anomaly_hot_threshold of 180).
    static_with_person[210:270, 290:320] = 175

    # 30 frames @ 10 FPS (3.0s): person present frames 0..17, then leaves on frames 18..29.
    # Forced wakeup at 0.5s (frame 5) finds the person; TRACK_HOLD must keep detector running
    # on frames 6..17 without waiting for another wakeup, reaching VERIFIED.
    thermal_dir = tmp_path / "thermal_baked_in"
    frames: list[FrameArray] = [static_with_person.copy() for _ in range(18)] + [
        bg.copy() for _ in range(12)
    ]
    _write_png_sequence(thermal_dir, frames)

    cfg = AppConfig(
        capture=CaptureConfig(
            fps=10.0,
            rgb_enabled=False,
            replay=ReplayConfig(
                mode="deterministic",
                thermal_source=str(thermal_dir),
                rgb_source=None,
            ),
        ),
        preprocess=PreprocessConfig(
            forced_wakeup_sec=0.5,
            mog2_min_motion_area_px=36,
        ),
        tracking=TrackingConfig(
            confirm_frames_n=4,
            lost_hold_sec=0.3,
        ),
        decision=DecisionConfig(storage_dir=str(tmp_path / "alerts")),
    )

    snapshots: list[TelemetrySnapshot] = []
    with PipelineOrchestrator(
        config=cfg,
        thermal_detector=MockDetector(
            source=DetectionSource.THERMAL,
            brightness_threshold=170,
            conf_threshold=0.25,
        ),
        notifier=ConsoleNotifier(),
    ) as orch:
        summary = orch.run_deterministic(on_snapshot=snapshots.append)

    assert summary.frames_processed == 30
    assert snapshots[5].gate_status == "WAKEUP"

    # Frames 6..17 must stay continuously open via TRACK_HOLD despite zero MOG2 motion.
    hold_statuses = [snapshots[i].gate_status for i in range(6, 18)]
    assert all(status == "TRACK_HOLD" for status in hold_statuses), hold_statuses

    # Track must reach VERIFIED well before a second forced_wakeup would ever have occurred.
    assert any(
        track.state is TrackState.VERIFIED
        for snap in snapshots[6:18]
        for track in snap.tracks
    )

    # Once the person leaves and the track expires, empty static frames return to SKIPPED.
    assert any(snap.gate_status == "SKIPPED" for snap in snapshots[22:])
