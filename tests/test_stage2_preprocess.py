"""Unit tests for Stage 2 Preprocessing Layer."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from nrk_vision.core.config import AppConfig, PreprocessConfig, load_config
from nrk_vision.core.contracts import FramePacket, TrackFeedback
from nrk_vision.core.enums import SensorStatus, WeatherMode
from nrk_vision.stage2_preprocess import (
    AGCStabilizer,
    CameraCalibration,
    GeometryProjector,
    MotionGate,
    OriginalRingBuffer,
    Stage2Params,
    Stage2Preprocessor,
    WeatherClassifier,
)


def _make_textured_frame(height: int = 128, width: int = 160, seed: int = 7) -> np.ndarray:
    """Create a rich, high-contrast synthetic thermal frame with smooth & sharp features."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    pattern = (
        95.0
        + 35.0 * np.sin(xx / 9.0) * np.cos(yy / 11.0)
        + 25.0 * np.sin((xx + yy) / 7.0)
        + rng.normal(0.0, 6.0, size=(height, width))
    )
    frame = np.clip(pattern, 25.0, 210.0).astype(np.uint8)
    # Add crisp geometric edges so phaseCorrelate and Laplacian have strong signal.
    cv2.rectangle(frame, (20, 20), (60, 60), 195, thickness=2)
    cv2.circle(frame, (115, 75), 18, 45, thickness=2)
    return frame


def _make_crisp_rgb(height: int = 240, width: int = 320) -> np.ndarray:
    """Create a high-edge-density synthetic RGB image."""
    img = np.full((height, width, 3), 120, dtype=np.uint8)
    for x in range(10, width - 10, 20):
        cv2.line(img, (x, 10), (x, height - 10), (230, 230, 230), 2)
    for y in range(10, height - 10, 20):
        cv2.line(img, (10, y), (width - 10, y), (30, 30, 30), 2)
    return img


def _make_test_calibration(delta_offset_ms: float = 0.0) -> CameraCalibration:
    """Create a synthetic calibration mapping 640x512 thermal onto 3840x2160 4K RGB."""
    k_th = np.array(
        [[600.0, 0.0, 320.0], [0.0, 600.0, 256.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    d_th = np.zeros(5, dtype=np.float64)
    k_rgb = np.array(
        [[2400.0, 0.0, 1920.0], [0.0, 2400.0, 1080.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    d_rgb = np.zeros(5, dtype=np.float64)
    # Scale x by 6.0 and y by 4.0 to map 640x512 roughly into 3840x2048 within 4K frame.
    homography = np.array(
        [[6.0, 0.0, 0.0], [0.0, 4.0, 56.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return CameraCalibration(
        k_th=k_th,
        d_th=d_th,
        k_rgb=k_rgb,
        d_rgb=d_rgb,
        homography=homography,
        rgb_width=3840,
        rgb_height=2160,
        delta_offset_ms=delta_offset_ms,
    )


# ---------------------------------------------------------------------------
# 1. Selective Freeze (MOG2)
# ---------------------------------------------------------------------------


def test_motion_gate_selective_freeze_preserves_stationary_target_for_over_50_frames() -> None:
    config = PreprocessConfig(
        mog2_history=30,
        mog2_var_threshold=16.0,
        mog2_min_motion_area_px=25,
        forced_wakeup_sec=10.0,  # Keep wakeup disabled during this 60-frame test.
    )
    params = Stage2Params(mog2_learning_rate=0.10, mog2_freeze_dilate_px=3)

    bg_frame = np.full((128, 160), 60, dtype=np.uint8)
    target_box = (60.0, 40.0, 84.0, 88.0)  # 24x48 stationary person silhouette
    frame_with_person = bg_frame.copy()
    frame_with_person[40:88, 60:84] = 205

    gate_frozen = MotionGate(config=config, params=params)
    gate_unfrozen = MotionGate(config=config, params=params)

    # Warm up background on empty scene.
    for i in range(5):
        ts = i * 0.05
        gate_frozen.update(bg_frame, mono_ts=ts, frame_id=i)
        gate_unfrozen.update(bg_frame, mono_ts=ts, frame_id=i)

    # Stationary person remains completely still for 60 frames (>50 frames).
    feedback = TrackFeedback(frame_id=5, active_boxes_xyxy=(target_box,))
    last_frozen = None
    last_unfrozen = None
    for step in range(60):
        ts = (5 + step) * 0.05
        fid = 5 + step
        last_frozen = gate_frozen.update(
            frame_with_person,
            mono_ts=ts,
            feedback=feedback,
            frame_id=fid,
        )
        last_unfrozen = gate_unfrozen.update(
            frame_with_person,
            mono_ts=ts,
            feedback=None,
            frame_id=fid,
        )

    assert last_frozen is not None
    assert last_unfrozen is not None

    # With selective freeze: target stays clearly visible in MOG2 fg_mask even after 60 frames.
    frozen_target_px = int(np.count_nonzero(last_frozen.fg_mask[40:88, 60:84]))
    assert frozen_target_px >= 900  # >78% of 24*48=1152 target pixels remain foreground
    assert last_frozen.motion_triggered is True
    assert last_frozen.forced_wakeup is False

    # And selective freeze prevents baking the active target into bg_anomaly_map.
    assert float(np.mean(last_frozen.bg_anomaly_map[40:88, 60:84])) < 0.05

    # Without selective freeze: MOG2 absorbs the stationary person into the background.
    unfrozen_target_px = int(np.count_nonzero(last_unfrozen.fg_mask[40:88, 60:84]))
    assert unfrozen_target_px < 50


def test_motion_gate_stays_open_for_active_thermal_track_without_mog2_motion() -> None:
    config = PreprocessConfig(
        mog2_history=30,
        mog2_var_threshold=16.0,
        mog2_min_motion_area_px=36,
        forced_wakeup_sec=10.0,
    )
    gate = MotionGate(config=config)

    # Person is already stationary on frame 0 and baked into the initial MOG2 background.
    static_frame_with_person = np.full((128, 160), 60, dtype=np.uint8)
    target_box = (60.0, 40.0, 84.0, 88.0)
    static_frame_with_person[40:88, 60:84] = 205

    gate.update(static_frame_with_person, mono_ts=0.0, frame_id=0)

    # Before any track exists, the static baked-in scene keeps the gate closed.
    res_idle = gate.update(static_frame_with_person, mono_ts=0.1, feedback=None, frame_id=1)
    assert res_idle.motion_area_px == 0
    assert res_idle.motion_triggered is False
    assert res_idle.active_track_hold is False
    assert res_idle.forced_wakeup is False

    # Once a thermal track is active, the gate stays continuously open regardless of MOG2.
    feedback = TrackFeedback(frame_id=1, active_boxes_xyxy=(target_box,))
    for step in range(2, 12):
        res_held = gate.update(
            static_frame_with_person,
            mono_ts=step * 0.1,
            feedback=feedback,
            frame_id=step,
        )
        assert res_held.motion_area_px == 0
        assert res_held.motion_triggered is True
        assert res_held.active_track_hold is True
        assert res_held.forced_wakeup is False

    # As soon as all tracks close, the gate immediately returns to energy-saving MOG2 gating.
    empty_feedback = TrackFeedback(frame_id=12, active_boxes_xyxy=())
    res_closed = gate.update(
        static_frame_with_person,
        mono_ts=1.2,
        feedback=empty_feedback,
        frame_id=12,
    )
    assert res_closed.motion_triggered is False
    assert res_closed.active_track_hold is False
    assert res_closed.forced_wakeup is False


def test_motion_gate_static_hull_mask_and_bg_anomaly_map() -> None:
    config = PreprocessConfig(mog2_min_motion_area_px=20, forced_wakeup_sec=10.0)
    params = Stage2Params(
        bg_anomaly_alpha=0.2,
        bg_anomaly_hot_threshold=180.0,
        static_mask_polygons=(((0, 100), (160, 100), (160, 128), (0, 128)),),
    )
    gate = MotionGate(config=config, params=params)

    base = np.full((128, 160), 70, dtype=np.uint8)
    # Persistent hot rock in background outside the hull mask.
    base[20:35, 20:35] = 230

    gate.update(base, mono_ts=0.0, frame_id=0)

    # Flicker pixels inside the masked NRK hull bottom strip: must NOT trigger motion.
    for i in range(1, 12):
        flicker = base.copy()
        flicker[105:125, 10:150] = 250 if i % 2 == 0 else 10
        res = gate.update(flicker, mono_ts=i * 0.1, frame_id=i)
        assert res.motion_triggered is False
        assert int(np.count_nonzero(res.fg_mask[100:128, :])) == 0

    # Persistent hot background zone should accumulate in bg_anomaly_map.
    anomaly = gate.bg_anomaly_map
    assert anomaly is not None
    assert anomaly.dtype == np.float32
    assert float(np.mean(anomaly[22:33, 22:33])) > 0.5
    assert float(np.mean(anomaly[105:125, 10:150])) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 2. Forced Wakeup Strictly via packet.mono_ts
# ---------------------------------------------------------------------------


def test_forced_wakeup_uses_mono_ts_on_static_scene() -> None:
    app_cfg = AppConfig(
        preprocess=PreprocessConfig(
            forced_wakeup_sec=1.8,
            tensor_width=640,
            tensor_height=512,
        )
    )
    preprocessor = Stage2Preprocessor(app_cfg)
    static_thermal = np.full((512, 640), 90, dtype=np.uint8)

    wakeup_timestamps: list[float] = []
    # Step 40 frames at 0.1s intervals (4.0s simulated mono_ts in milliseconds of wall time).
    for idx in range(40):
        ts = round(idx * 0.1, 4)
        pkt = FramePacket(
            frame_id=idx,
            mono_ts=ts,
            wall_ts=1700000000.0 + ts,
            thermal_frame=static_thermal,
        )
        out = preprocessor.process(pkt)
        if out.motion_triggered:
            assert out.tensor_thermal is not None
            assert out.tensor_thermal.shape == (1, 1, 512, 640)
            assert out.tensor_thermal.dtype == np.float32
            wakeup_timestamps.append(ts)
        else:
            assert out.tensor_thermal is None

    # Expected forced wakeups at 1.8s and 3.6s (strictly derived from mono_ts).
    assert wakeup_timestamps == pytest.approx([1.8, 3.6], abs=1e-6)


# ---------------------------------------------------------------------------
# 3. Geometry 4-Corner ROI Projection, Adaptive Padding, Clipping & Time Sync
# ---------------------------------------------------------------------------


def test_geometry_4_corner_projection_padding_velocity_and_4k_clipping(tmp_path: Path) -> None:
    cal = _make_test_calibration(delta_offset_ms=12.0)

    # Verify YAML round-trip loading.
    cal_file = tmp_path / "calibration.yaml"
    cal_payload = {
        "K_th": cal.k_th.tolist(),
        "D_th": cal.d_th.tolist(),
        "K_rgb": cal.k_rgb.tolist(),
        "D_rgb": cal.d_rgb.tolist(),
        "H": cal.homography.tolist(),
        "rgb_width": cal.rgb_width,
        "rgb_height": cal.rgb_height,
        "delta_offset_ms": cal.delta_offset_ms,
    }
    cal_file.write_text(yaml.safe_dump(cal_payload), encoding="utf-8")

    config = PreprocessConfig(
        rgb_sync_tolerance_ms=65.0,
        sensor_offset_ms=0.0,
        roi_padding_ratio=0.30,
    )
    projector = GeometryProjector(
        config=config,
        params=Stage2Params(calibration_path=str(cal_file), roi_velocity_lead_sec=0.1),
    )
    assert projector.is_ready is True

    # Interior thermal box: [100, 100, 150, 150] -> H maps to [600, 456, 900, 656] (W=300, H=200).
    # With +30% padding -> W_new=390 (half_pad=45), H_new=260 (half_pad=30) -> [555, 426, 945, 686].
    res = projector.project_box((100.0, 100.0, 150.0, 150.0))
    assert res.is_valid is True
    assert res.was_clipped is False
    assert res.bbox_xyxy == pytest.approx((555.0, 426.0, 945.0, 686.0), abs=1e-3)

    # Verify velocity shift moves projected ROI in the direction of motion.
    res_vel = projector.project_box(
        (100.0, 100.0, 150.0, 150.0),
        velocity_xy=(50.0, -20.0),  # +5 px in x, -2 px in y over 0.1s -> +30 px x, -8 px y in 4K
    )
    assert res_vel.bbox_xyxy == pytest.approx((585.0, 418.0, 975.0, 678.0), abs=1e-3)

    # Boundary thermal box near bottom-right corner must clip safely to 4K bounds (3840x2160).
    res_edge = projector.project_box((610.0, 495.0, 640.0, 512.0))
    assert res_edge.is_valid is True
    assert res_edge.was_clipped is True
    x1, y1, x2, y2 = res_edge.bbox_xyxy
    assert 0.0 <= x1 < x2 <= 3840.0
    assert 0.0 <= y1 < y2 <= 2160.0

    # Top-left boundary clipping + crop extraction on a scaled-down proxy or real 4K shape.
    rgb_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    rgb_4k[426:686, 555:945] = (10, 200, 30)
    crop, crop_res = projector.crop_rgb_roi(rgb_4k, (100.0, 100.0, 150.0, 150.0))
    assert crop is not None
    assert crop_res.is_valid is True
    assert crop.shape == (260, 390, 3)
    assert int(crop[100, 100, 1]) == 200

    # Time sync validation accounting for delta_offset_ms = 12.0 ms.
    synced, delta = projector.check_time_sync(thermal_mono_ts=10.000, rgb_mono_ts=10.070)
    assert synced is True
    assert delta == pytest.approx(58.0, abs=1e-6)  # 70 - 12 = 58 ms <= 65 ms

    unsynced, delta_bad = projector.check_time_sync(thermal_mono_ts=10.000, rgb_mono_ts=10.090)
    assert unsynced is False
    assert delta_bad == pytest.approx(78.0, abs=1e-6)  # 90 - 12 = 78 ms > 65 ms


# ---------------------------------------------------------------------------
# 4. Fire Detection (AGC Clamp), Stabilization & Hurricane record_only
# ---------------------------------------------------------------------------


def test_agc_fire_clamp_preserves_scene_contrast_and_detects_shake() -> None:
    params = Stage2Params(
        fire_pixel_threshold=245,
        fire_area_ratio_threshold=0.005,
        agc_clamp_min=20,
        agc_clamp_max=220,
        stabilization_shift_px_threshold=1.5,
        critical_shake_px_threshold=18.0,
    )
    stab = AGCStabilizer(params=params)

    # Construct frame with background=40, person=120, and saturated open-fire patch=255 (>1% area).
    frame = np.full((128, 160), 40, dtype=np.uint8)
    frame[50:80, 60:75] = 120  # person
    frame[10:30, 120:145] = 255  # open fire (500 px / 20480 px = 2.44%)

    res = stab.process(frame, frame_id=1)
    assert res.fire_detected is True
    assert res.agc_clamped is True
    assert res.record_only is False

    # Contrast between person and background should be preserved/amplified after clamping [20, 220].
    bg_val = float(np.mean(res.frame[90:110, 10:40]))
    person_val = float(np.mean(res.frame[52:78, 62:73]))
    fire_val = float(np.mean(res.frame[12:28, 122:143]))
    assert fire_val == pytest.approx(255.0)
    assert (person_val - bg_val) >= 95.0  # Expanded from 80 to ~102

    # Software stabilization on wind-induced shift (dx=5, dy=3).
    stab.reset()
    base = _make_textured_frame(128, 160, seed=11)
    stab.process(base, frame_id=10)

    warp_wind = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 3.0]], dtype=np.float32)
    shaken = cv2.warpAffine(base, warp_wind, (160, 128), borderMode=cv2.BORDER_REPLICATE)
    res_wind = stab.process(shaken, frame_id=11)
    assert res_wind.stabilized is True
    assert res_wind.record_only is False
    assert res_wind.shift_magnitude == pytest.approx(np.hypot(5.0, 3.0), abs=0.8)

    # Stabilized interior should match original base much closer than raw shaken frame.
    raw_mae = float(np.mean(np.abs(shaken[20:-20, 20:-20].astype(float) - base[20:-20, 20:-20])))
    stab_mae = float(
        np.mean(np.abs(res_wind.frame[20:-20, 20:-20].astype(float) - base[20:-20, 20:-20]))
    )
    assert stab_mae < raw_mae * 0.5

    # Critical hurricane shake (>= 18 px) must trigger record_only=True.
    stab.reset()
    stab.process(base, frame_id=20)
    warp_hurricane = np.array([[1.0, 0.0, 22.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    hurricane_frame = cv2.warpAffine(
        base, warp_hurricane, (160, 128), borderMode=cv2.BORDER_REPLICATE
    )
    res_hurricane = stab.process(hurricane_frame, frame_id=21)
    assert res_hurricane.record_only is True
    assert res_hurricane.stabilized is False


# ---------------------------------------------------------------------------
# 5. Weather Classifier (All 6 Modes + Hysteresis)
# ---------------------------------------------------------------------------


def test_weather_classifier_modes_and_hysteresis() -> None:
    params = Stage2Params(weather_hysteresis_frames=3, dirty_lens_static_spot_frames=4)
    clf = WeatherClassifier(params=params)

    normal_th = _make_textured_frame(128, 160, seed=3)
    crisp_rgb = _make_crisp_rgb(160, 240)

    # Normal scene stays NORMAL.
    mode, _ = clf.classify(normal_th, rgb_frame=crisp_rgb, frame_id=1)
    assert mode is WeatherMode.NORMAL

    # Single HIGH_WIND frame must NOT flip mode due to hysteresis (requires 3 consecutive frames).
    mode, _ = clf.classify(normal_th, rgb_frame=crisp_rgb, global_shift_px=7.5, frame_id=2)
    assert mode is WeatherMode.NORMAL
    mode, _ = clf.classify(normal_th, rgb_frame=crisp_rgb, global_shift_px=7.5, frame_id=3)
    assert mode is WeatherMode.NORMAL
    mode, _ = clf.classify(normal_th, rgb_frame=crisp_rgb, global_shift_px=7.5, frame_id=4)
    assert mode is WeatherMode.HIGH_WIND

    # HEAT mode: narrow thermal dynamic range with crisp RGB & warm ambient temp.
    # Feed 4 frames (1st frame absorbs scene-cut diff, next 3 satisfy hysteresis=3).
    heat_th = np.full((128, 160), 140, dtype=np.uint8)
    heat_th[::2, ::2] = 146
    for fid in range(5, 9):
        mode, _ = clf.classify(
            heat_th,
            rgb_frame=crisp_rgb,
            metadata={"ambient_temp_c": 37.0},
            frame_id=fid,
        )
    assert mode is WeatherMode.HEAT

    # LOW_VISIBILITY (fog/smoke): flat hazy RGB with near-zero edges.
    fog_rgb = np.full((160, 240, 3), 185, dtype=np.uint8)
    for fid in range(9, 13):
        mode, _ = clf.classify(
            normal_th,
            rgb_frame=fog_rgb,
            metadata={"humidity_pct": 95.0},
            frame_id=fid,
        )
    assert mode is WeatherMode.LOW_VISIBILITY

    # PRECIPITATION (rain/snow): dense fine moving random speckles across consecutive frames.
    rng = np.random.default_rng(42)
    for fid in range(13, 18):
        precip_th = normal_th.copy()
        speckle_mask = rng.random(precip_th.shape) < 0.06
        precip_th[speckle_mask] = 235
        mode, _ = clf.classify(precip_th, rgb_frame=crisp_rgb, frame_id=fid)
    assert mode is WeatherMode.PRECIPITATION

    # DIRTY_LENS (heavily defocused optics preserving macro contrast but crushing Laplacian).
    blurred_th = cv2.GaussianBlur(normal_th, (21, 21), sigmaX=7.0)
    for fid in range(18, 22):
        mode, _ = clf.classify(blurred_th, rgb_frame=crisp_rgb, frame_id=fid)
    assert mode is WeatherMode.DIRTY_LENS

    # DIRTY_LENS via persistent static dark spots on optics.
    clf.reset(WeatherMode.NORMAL)
    spotted_th = normal_th.copy()
    spotted_th[10:40, 10:40] = 5  # 900 / 20480 = 4.4% static dark smudge
    for fid in range(20, 29):
        mode, _ = clf.classify(spotted_th, rgb_frame=crisp_rgb, frame_id=fid)
    assert mode is WeatherMode.DIRTY_LENS


def test_weather_classifier_global_disable_always_returns_normal() -> None:
    params = Stage2Params(
        weather_classification_enabled=False,
        weather_hysteresis_frames=1,
    )
    clf = WeatherClassifier(params=params, initial_mode=WeatherMode.HIGH_WIND)
    assert clf.current_mode is WeatherMode.NORMAL
    assert clf.enabled is False

    heat_th = np.full((128, 160), 140, dtype=np.uint8)
    fog_rgb = np.full((160, 240, 3), 185, dtype=np.uint8)

    for fid in range(5):
        mode, metrics = clf.classify(
            heat_th,
            rgb_frame=fog_rgb,
            global_shift_px=12.0,
            metadata={"ambient_temp_c": 42.0, "humidity_pct": 98.0},
            frame_id=fid,
        )
        assert mode is WeatherMode.NORMAL
        assert metrics.thermal_contrast_std == 0.0
        assert metrics.sharpness_laplacian == 0.0
        assert metrics.rgb_edge_density is None
        assert metrics.global_shift_px == pytest.approx(12.0)


def test_weather_classifier_selective_modes_high_wind_only() -> None:
    cfg = PreprocessConfig(
        weather_classification_enabled=True,
        weather_enabled_modes={
            WeatherMode.HIGH_WIND: True,
            WeatherMode.DIRTY_LENS: False,
            WeatherMode.PRECIPITATION: False,
            WeatherMode.LOW_VISIBILITY: False,
            WeatherMode.HEAT: False,
        },
        weather_hysteresis_frames=2,
    )
    params = Stage2Params.from_config(cfg)
    clf = WeatherClassifier(params=params)
    assert clf.enabled_modes == frozenset({WeatherMode.HIGH_WIND})

    normal_th = _make_textured_frame(128, 160, seed=9)
    crisp_rgb = _make_crisp_rgb(160, 240)
    heat_th = np.full((128, 160), 140, dtype=np.uint8)
    fog_rgb = np.full((160, 240, 3), 185, dtype=np.uint8)
    blurred_th = cv2.GaussianBlur(normal_th, (21, 21), sigmaX=7.0)

    # Disabled modes (HEAT, LOW_VISIBILITY, DIRTY_LENS, PRECIPITATION) must stay NORMAL
    # and skip expensive image statistics when only HIGH_WIND is enabled.
    for fid in range(4):
        mode, metrics = clf.classify(
            heat_th,
            rgb_frame=fog_rgb,
            metadata={"ambient_temp_c": 40.0, "humidity_pct": 97.0},
            frame_id=fid,
        )
        assert mode is WeatherMode.NORMAL
        assert metrics.thermal_contrast_std == 0.0
        assert metrics.rgb_edge_density is None

    for fid in range(4, 8):
        mode, metrics = clf.classify(blurred_th, rgb_frame=crisp_rgb, frame_id=fid)
        assert mode is WeatherMode.NORMAL
        assert metrics.sharpness_laplacian == 0.0

    # HIGH_WIND is enabled and activates after hysteresis=2 consecutive frames.
    mode, _ = clf.classify(normal_th, rgb_frame=crisp_rgb, global_shift_px=6.5, frame_id=10)
    assert mode is WeatherMode.NORMAL
    mode, _ = clf.classify(normal_th, rgb_frame=crisp_rgb, global_shift_px=6.5, frame_id=11)
    assert mode is WeatherMode.HIGH_WIND

    # Disabling HIGH_WIND at runtime immediately resets active mode back to NORMAL.
    clf.set_mode_enabled(WeatherMode.HIGH_WIND, False)
    assert clf.current_mode is WeatherMode.NORMAL
    mode, _ = clf.classify(normal_th, rgb_frame=crisp_rgb, global_shift_px=9.0, frame_id=12)
    assert mode is WeatherMode.NORMAL

    with pytest.raises(ValueError, match="NORMAL"):
        clf.set_mode_enabled(WeatherMode.NORMAL, False)


def test_weather_config_default_yaml_and_profile_merge(tmp_path: Path) -> None:
    default_yaml = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    cfg = load_config(default_yaml)

    assert cfg.preprocess.weather_classification_enabled is True
    assert cfg.preprocess.weather_forced_mode is None
    assert cfg.preprocess.weather_enabled_modes[WeatherMode.HIGH_WIND] is True
    assert cfg.preprocess.weather_enabled_modes[WeatherMode.DIRTY_LENS] is False
    assert cfg.preprocess.weather_enabled_modes[WeatherMode.PRECIPITATION] is False
    assert cfg.preprocess.weather_enabled_modes[WeatherMode.LOW_VISIBILITY] is False
    assert cfg.preprocess.weather_enabled_modes[WeatherMode.HEAT] is False

    # Partial profile override merges cleanly without losing other entries.
    profile_path = tmp_path / "override.yaml"
    profile_path.write_text(
        yaml.safe_dump(
            {
                "preprocess": {
                    "weather_forced_mode": "LOW_VISIBILITY",
                    "weather_enabled_modes": {"HEAT": True},
                }
            }
        ),
        encoding="utf-8",
    )
    merged_cfg = load_config(default_yaml, profile_path=profile_path)
    assert merged_cfg.preprocess.weather_forced_mode is WeatherMode.LOW_VISIBILITY
    assert merged_cfg.preprocess.weather_enabled_modes[WeatherMode.HIGH_WIND] is True
    assert merged_cfg.preprocess.weather_enabled_modes[WeatherMode.HEAT] is True
    assert merged_cfg.preprocess.weather_enabled_modes[WeatherMode.PRECIPITATION] is False

    with pytest.raises(ValidationError):
        PreprocessConfig(weather_enabled_modes={WeatherMode.NORMAL: False})

    with pytest.raises(ValidationError):
        PreprocessConfig(weather_forced_mode="INVALID_WEATHER")  # type: ignore[arg-type]


def test_weather_classifier_forced_mode_overrides_auto_and_runtime_toggle() -> None:
    cfg = PreprocessConfig(
        weather_classification_enabled=False,
        weather_forced_mode=WeatherMode.HEAT,
        weather_enabled_modes={
            WeatherMode.HIGH_WIND: True,
            WeatherMode.DIRTY_LENS: False,
            WeatherMode.PRECIPITATION: False,
            WeatherMode.LOW_VISIBILITY: False,
            WeatherMode.HEAT: False,
        },
        weather_hysteresis_frames=2,
    )
    clf = WeatherClassifier(params=Stage2Params.from_config(cfg))
    assert clf.forced_mode is WeatherMode.HEAT
    assert clf.current_mode is WeatherMode.HEAT

    normal_th = _make_textured_frame(128, 160, seed=13)
    crisp_rgb = _make_crisp_rgb(160, 240)

    # Forced mode wins even when auto-classification is disabled and HIGH_WIND shift is high.
    mode, metrics = clf.classify(
        normal_th,
        rgb_frame=crisp_rgb,
        global_shift_px=10.0,
        frame_id=1,
    )
    assert mode is WeatherMode.HEAT
    assert metrics.thermal_contrast_std == 0.0
    assert metrics.rgb_edge_density is None

    # Switching forced mode at runtime takes effect immediately without hysteresis.
    clf.set_forced_mode(WeatherMode.LOW_VISIBILITY)
    assert clf.forced_mode is WeatherMode.LOW_VISIBILITY
    assert clf.current_mode is WeatherMode.LOW_VISIBILITY
    mode, _ = clf.classify(normal_th, rgb_frame=crisp_rgb, global_shift_px=10.0, frame_id=2)
    assert mode is WeatherMode.LOW_VISIBILITY

    # Releasing forced mode returns to NORMAL and resumes configured auto-classification.
    clf.set_enabled(True)
    clf.set_forced_mode(None)
    assert clf.forced_mode is None
    assert clf.current_mode is WeatherMode.NORMAL
    mode, _ = clf.classify(normal_th, rgb_frame=crisp_rgb, global_shift_px=8.0, frame_id=3)
    assert mode is WeatherMode.NORMAL
    mode, _ = clf.classify(normal_th, rgb_frame=crisp_rgb, global_shift_px=8.0, frame_id=4)
    assert mode is WeatherMode.HIGH_WIND


# ---------------------------------------------------------------------------
# 6. Original Ring Buffer
# ---------------------------------------------------------------------------


def test_ring_buffer_access_eviction_time_window_and_thread_safety() -> None:
    buf = OriginalRingBuffer(capacity=5)
    ref_ids: list[int] = []

    for i in range(8):
        th = np.full((32, 40), i * 20, dtype=np.uint8)
        rgb = np.full((48, 64, 3), i * 15, dtype=np.uint8)
        pkt = FramePacket(
            frame_id=i,
            mono_ts=float(i) * 0.5,
            wall_ts=1700000000.0 + float(i) * 0.5,
            thermal_frame=th,
            rgb_frame=rgb,
        )
        ref_id = buf.push(pkt)
        ref_ids.append(ref_id)
        # Mutate original array after push to verify deep copy isolation.
        th[:] = 0
        rgb[:] = 0

    assert len(buf) == 5
    # First 3 entries (0, 1, 2) must be evicted.
    for old_id in ref_ids[:3]:
        assert buf.get(old_id) is None

    # Remaining entries (3..7) must be intact with unmutated pixel values.
    rec5 = buf.get(ref_ids[5])
    assert rec5 is not None
    assert rec5.frame_id == 5
    assert int(rec5.thermal_frame[0, 0]) == 100
    assert rec5.rgb_frame is not None
    assert int(rec5.rgb_frame[0, 0, 0]) == 75

    # Window query [2.0, 3.0] -> frames 4 (2.0s), 5 (2.5s), 6 (3.0s).
    window = buf.get_window(2.0, 3.0)
    assert [r.frame_id for r in window] == [4, 5, 6]
    assert buf.get_window(5.0, 1.0) == []

    latest = buf.latest()
    assert latest is not None
    assert latest.frame_id == 7

    # Multi-threaded concurrent push and read safety check.
    errors: list[Exception] = []

    def writer() -> None:
        try:
            for k in range(100):
                p = FramePacket(
                    frame_id=100 + k,
                    mono_ts=10.0 + k * 0.03,
                    wall_ts=1700000100.0 + k * 0.03,
                    thermal_frame=np.full((16, 16), k % 255, dtype=np.uint8),
                )
                buf.push(p)
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(100):
                _ = buf.get_window(10.0, 13.0)
                rec = buf.latest()
                if rec is not None:
                    _ = buf.get(rec.original_ref_id)
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


# ---------------------------------------------------------------------------
# 7. Stage2Preprocessor Integration (NUC_FREEZE, Sync Drop, record_only)
# ---------------------------------------------------------------------------


def test_stage2_preprocessor_nuc_freeze_sync_drop_and_record_only() -> None:
    cfg = AppConfig(
        preprocess=PreprocessConfig(
            rgb_sync_tolerance_ms=60.0,
            forced_wakeup_sec=2.0,
            tensor_width=640,
            tensor_height=512,
        )
    )
    cal = _make_test_calibration()
    params = Stage2Params(critical_shake_px_threshold=15.0)
    prep = Stage2Preprocessor(cfg, params=params, calibration=cal)

    base = _make_textured_frame(512, 640, seed=5)
    rgb = _make_crisp_rgb(120, 160)

    # Frame 0: normal seed frame with unsynchronized RGB (delta = 120ms > 60ms).
    pkt0 = FramePacket(
        frame_id=0,
        mono_ts=0.0,
        wall_ts=1700000000.0,
        thermal_frame=base,
        rgb_frame=rgb,
        metadata={"rgb_mono_ts": 0.120},
    )
    out0 = prep.process(pkt0)
    assert out0.roi_projector_ready is True
    assert out0.rgb_frame is None  # Dropped because out of sync tolerance
    assert out0.original_ref_id is not None
    assert prep.ring_buffer.get(out0.original_ref_id) is not None

    # Frame 1: NUC_FREEZE skips Stage 2 compute cleanly.
    pkt1 = FramePacket(
        frame_id=1,
        mono_ts=0.05,
        wall_ts=1700000000.05,
        thermal_frame=base,
        rgb_frame=rgb,
        sensor_status=SensorStatus.NUC_FREEZE,
    )
    out1 = prep.process(pkt1)
    assert out1.motion_triggered is False
    assert out1.tensor_thermal is None
    assert out1.original_ref_id is not None

    # Frame 2: extreme hurricane shift -> record_only skips inference but keeps original buffered.
    warp_extreme = np.array([[1.0, 0.0, 22.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    extreme = cv2.warpAffine(base, warp_extreme, (640, 512), borderMode=cv2.BORDER_REPLICATE)
    pkt2 = FramePacket(
        frame_id=2,
        mono_ts=0.10,
        wall_ts=1700000000.10,
        thermal_frame=extreme,
        rgb_frame=rgb,
        metadata={"rgb_mono_ts": 0.110},
    )
    out2 = prep.process(pkt2)
    assert prep.last_record_only is True
    assert out2.motion_triggered is False
    assert out2.tensor_thermal is None
    assert out2.rgb_frame is not None  # Within 10ms sync tolerance
    assert out2.original_ref_id is not None
    assert prep.ring_buffer.get(out2.original_ref_id) is not None
