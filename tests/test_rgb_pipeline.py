"""Comprehensive unit and E2E tests for the updated 3-mode RGB pipeline (Stages 1-5)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from nrk_vision.core.config import (
    AppConfig,
    CaptureConfig,
    DecisionConfig,
    DetectionConfig,
    IlluminationConfig,
    PreprocessConfig,
    ReplayConfig,
    RgbPipelineConfig,
    TrackingConfig,
    load_config_with_rollback,
)
from nrk_vision.core.contracts import (
    Detection,
    DetectionBatch,
    FrameArray,
    FramePacket,
    PreprocessOutput,
    TrackEvent,
)
from nrk_vision.core.enums import (
    AlertLevel,
    CoordSpace,
    DaylightPhase,
    DetectionSource,
    DetectionZone,
    DistanceSector,
    SensorStatus,
    TileMergeMethod,
    TilingMode,
    TrackState,
    WeatherMode,
)
from nrk_vision.pipeline import DebugHUD, PipelineOrchestrator, TelemetrySnapshot
from nrk_vision.stage1_capture import (
    BaseFrameSource,
    DaylightController,
    IlluminationHookProtocol,
    ReplayFrameSource,
    compute_solar_elevation_deg,
)
from nrk_vision.stage2_preprocess import (
    CameraCalibration,
    GeometryProjector,
    ModularRgbTiler,
)
from nrk_vision.stage3_detection import (
    MockDetector,
    Stage3Detector,
    fuse_boxes_nms,
    fuse_boxes_wbf,
)
from nrk_vision.stage4_tracking import SpatialAnalyzer, Stage4TrackerService
from nrk_vision.stage5_decisions import ConsoleNotifier, Stage5DecisionEngine

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def _utc_ts(year: int, month: int, day: int, hour: int, minute: int = 0) -> float:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp()


def _make_realistic_calibration() -> CameraCalibration:
    """Calibration mapping 640x512 thermal onto central ~46.2 deg portion of 3840x2160 4K RGB."""
    k_th = np.array(
        [[750.0, 0.0, 320.0], [0.0, 750.0, 256.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    k_rgb = np.array(
        [[2059.0, 0.0, 1920.0], [0.0, 2059.0, 1080.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    scale = 2059.0 / 750.0
    tx = 1920.0 - 320.0 * scale
    ty = 1080.0 - 256.0 * scale
    homography = np.array(
        [[scale, 0.0, tx], [0.0, scale, ty], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return CameraCalibration(
        k_th=k_th,
        d_th=np.zeros(5, dtype=np.float64),
        k_rgb=k_rgb,
        d_rgb=np.zeros(5, dtype=np.float64),
        homography=homography,
        rgb_width=3840,
        rgb_height=2160,
        delta_offset_ms=0.0,
    )


def _make_textured_thermal_bg(height: int = 512, width: int = 640, seed: int = 19) -> FrameArray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    pattern = (
        85.0
        + 26.0 * np.sin(xx / 18.0) * np.cos(yy / 20.0)
        + 16.0 * np.sin((xx + yy) / 14.0)
        + rng.normal(0.0, 3.0, size=(height, width))
    )
    frame = np.clip(pattern, 30.0, 165.0).astype(np.uint8)
    cv2.rectangle(frame, (30, 30), (140, 120), 160, thickness=2)
    cv2.circle(frame, (520, 120), 35, 45, thickness=2)
    return frame


# ---------------------------------------------------------------------------
# 1. Config Validation & Automatic Rollback
# ---------------------------------------------------------------------------


def test_rgb_pipeline_config_validation_and_rollback(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        RgbPipelineConfig(tile_size_px=640, tile_overlap_px=640)
    with pytest.raises(ValidationError):
        RgbPipelineConfig(flank_score_weight=0.0)
    with pytest.raises(ValidationError):
        RgbPipelineConfig(center_zone_x_bounds_norm=(0.8, 0.2))
    with pytest.raises(ValidationError):
        IlluminationConfig(day_start_hour=20.0, day_end_hour=6.0)

    backup_file = tmp_path / "last_known_good.yaml"
    cfg, rolled_back = load_config_with_rollback(
        DEFAULT_CONFIG_PATH,
        backup_path=backup_file,
    )
    assert rolled_back is False
    assert backup_file.is_file()
    assert cfg.rgb_pipeline.tiling_mode is TilingMode.TWO_TILES_640
    assert cfg.rgb_pipeline.illumination.mode == "astronomical"
    assert cfg.rgb_pipeline.illumination.latitude_deg == pytest.approx(47.8388)
    assert cfg.rgb_pipeline.illumination.longitude_deg == pytest.approx(35.1396)

    # Corrupt override YAML -> automatic rollback to last-known-good snapshot.
    bad_profile = tmp_path / "bad_profile.yaml"
    bad_profile.write_text("rgb_pipeline:\n  flank_score_weight: -5.0\n", encoding="utf-8")
    recovered, rolled_back_2 = load_config_with_rollback(
        DEFAULT_CONFIG_PATH,
        profile_path=bad_profile,
        backup_path=backup_file,
    )
    assert rolled_back_2 is True
    assert recovered.rgb_pipeline.flank_score_weight == cfg.rgb_pipeline.flank_score_weight


# ---------------------------------------------------------------------------
# 2. Stage 1 Daylight Controller (RTC, Astronomical Config, EW Immunity, Brightness Hook)
# ---------------------------------------------------------------------------


def test_daylight_controller_rtc_astronomical_and_brightness_hook() -> None:
    # RTC schedule mode
    rtc_ctrl = DaylightController(
        IlluminationConfig(
            mode="rtc_schedule",
            day_start_hour=7.0,
            day_end_hour=19.0,
            twilight_margin_hours=1.0,
            sleep_rgb_at_night=True,
        )
    )
    d_day = rtc_ctrl.evaluate(_utc_ts(2026, 6, 15, 12, 0))
    d_dawn = rtc_ctrl.evaluate(_utc_ts(2026, 6, 15, 6, 30))
    d_dusk = rtc_ctrl.evaluate(_utc_ts(2026, 6, 15, 19, 30))
    d_night = rtc_ctrl.evaluate(_utc_ts(2026, 6, 15, 2, 0))
    assert d_day.phase is DaylightPhase.DAY and d_day.rgb_should_sleep is False
    assert d_dawn.phase is DaylightPhase.TWILIGHT and d_dawn.rgb_should_sleep is False
    assert d_dusk.phase is DaylightPhase.TWILIGHT and d_dusk.rgb_should_sleep is False
    assert d_night.phase is DaylightPhase.NIGHT and d_night.rgb_should_sleep is True

    # Astronomical solar elevation for Kyiv (50.45 N, 30.52 E) in summer
    noon_elev = compute_solar_elevation_deg(_utc_ts(2026, 6, 21, 10, 0), 50.45, 30.52)
    midnight_elev = compute_solar_elevation_deg(_utc_ts(2026, 6, 21, 22, 0), 50.45, 30.52)
    assert noon_elev > 45.0
    assert midnight_elev < -10.0

    astro_ctrl = DaylightController(
        IlluminationConfig(mode="astronomical", latitude_deg=50.45, longitude_deg=30.52)
    )
    assert astro_ctrl.evaluate(_utc_ts(2026, 6, 21, 10, 0)).phase is DaylightPhase.DAY
    night_dec = astro_ctrl.evaluate(_utc_ts(2026, 6, 21, 22, 0))
    assert night_dec.phase is DaylightPhase.NIGHT
    assert night_dec.rgb_should_sleep is True
    assert night_dec.source == "astronomical"

    # Default config uses Zaporizhzhia astronomical mode and tracks summer/winter seasons
    default_ctrl = DaylightController()
    assert default_ctrl.config.mode == "astronomical"
    assert default_ctrl.config.latitude_deg == pytest.approx(47.8388)
    assert default_ctrl.config.longitude_deg == pytest.approx(35.1396)

    # 14:30 UTC (16:30 EET in winter / 17:30 EEST in summer) in Zaporizhzhia:
    # Dec 23 -> NIGHT (sleep RGB), Jun 21 -> DAY (keep RGB active).
    winter_1430 = default_ctrl.evaluate(_utc_ts(2026, 12, 23, 14, 30))
    summer_1430 = default_ctrl.evaluate(_utc_ts(2026, 6, 21, 14, 30))
    assert winter_1430.phase is DaylightPhase.NIGHT and winter_1430.rgb_should_sleep is True
    assert summer_1430.phase is DaylightPhase.DAY and summer_1430.rgb_should_sleep is False

    # EW / GPS spoofing immunity: frame metadata coordinates MUST be ignored.
    spoofed_meta = {
        "gps_lat": -33.8688,
        "gps_lon": 151.2093,
        "latitude_deg": 0.0,
        "longitude_deg": -120.0,
    }
    clean_dec = default_ctrl.evaluate(_utc_ts(2026, 12, 23, 10, 0))
    spoofed_dec = default_ctrl.evaluate(_utc_ts(2026, 12, 23, 10, 0), metadata=spoofed_meta)
    assert clean_dec.phase is DaylightPhase.DAY
    assert spoofed_dec == clean_dec

    # Reserved brightness hook override
    class _DarkCloudHook:
        def evaluate(self, wall_ts, rgb_frame=None, *, base_phase, metadata=None):
            del wall_ts, rgb_frame, base_phase, metadata
            return DaylightPhase.TWILIGHT

    hook = _DarkCloudHook()
    assert isinstance(hook, IlluminationHookProtocol)
    hook_ctrl = DaylightController(
        IlluminationConfig(mode="rtc_schedule", brightness_hook_enabled=True),
        brightness_hook=hook,
    )
    res = hook_ctrl.evaluate(_utc_ts(2026, 6, 15, 12, 0))
    assert res.phase is DaylightPhase.TWILIGHT
    assert "brightness_hook" in res.source


def test_replay_source_sleeps_rgb_at_night_and_wakes_at_dawn(tmp_path: Path) -> None:
    thermal_dir = tmp_path / "thermal"
    rgb_dir = tmp_path / "rgb"
    thermal_dir.mkdir()
    rgb_dir.mkdir()

    for idx in range(4):
        th = np.full((64, 80), 80 + idx * 10, dtype=np.uint8)
        rgb = np.full((64, 80, 3), 100 + idx * 10, dtype=np.uint8)
        _, enc_th = cv2.imencode(".png", th)
        _, enc_rgb = cv2.imencode(".png", rgb)
        (thermal_dir / f"f_{idx}.png").write_bytes(enc_th.tobytes())
        (rgb_dir / f"r_{idx}.png").write_bytes(enc_rgb.tobytes())

    # 1 frame per hour across night -> dawn -> day boundary (04:00, 05:00, 06:00, 07:00 UTC).
    app_cfg = AppConfig(
        capture=CaptureConfig(
            fps=1.0 / 3600.0,
            rgb_enabled=True,
            replay=ReplayConfig(
                mode="deterministic",
                thermal_source=str(thermal_dir),
                rgb_source=str(rgb_dir),
                start_wall_ts=_utc_ts(2026, 6, 15, 4, 0),
            ),
        ),
        rgb_pipeline=RgbPipelineConfig(
            illumination=IlluminationConfig(
                mode="rtc_schedule",
                day_start_hour=6.5,
                day_end_hour=19.5,
                twilight_margin_hours=1.0,  # dawn = 05:30..06:30
                sleep_rgb_at_night=True,
            )
        ),
    )

    with ReplayFrameSource.from_app_config(app_cfg) as src:
        pkts = list(src)

    assert len(pkts) == 4
    # 04:00 & 05:00 -> NIGHT, RGB asleep, USB bus released (rgb_frame is None).
    assert pkts[0].daylight_phase is DaylightPhase.NIGHT
    assert pkts[0].rgb_sleeping is True
    assert pkts[0].rgb_frame is None
    assert pkts[1].daylight_phase is DaylightPhase.NIGHT
    assert pkts[1].rgb_sleeping is True
    assert pkts[1].rgb_frame is None
    # 06:00 -> TWILIGHT (dawn): RGB wakes up!
    assert pkts[2].daylight_phase is DaylightPhase.TWILIGHT
    assert pkts[2].rgb_sleeping is False
    assert pkts[2].rgb_frame is not None
    # 07:00 -> DAY: RGB stays active.
    assert pkts[3].daylight_phase is DaylightPhase.DAY
    assert pkts[3].rgb_sleeping is False
    assert pkts[3].rgb_frame is not None


# ---------------------------------------------------------------------------
# 3. Stage 2 Modular Tiler, Native Square ROI, H_inf^-1 & Static FOV Zone Mask
# ---------------------------------------------------------------------------


def test_modular_rgb_tiler_modes_and_exact_4k_remap() -> None:
    rgb_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)

    # Default: 2_tiles_640 -> 1138x640 -> 2 square 640x640 tiles with ~142 px overlap.
    tiler_2 = ModularRgbTiler(RgbPipelineConfig(tiling_mode=TilingMode.TWO_TILES_640))
    tiles_2 = tiler_2.tile(rgb_4k)
    assert len(tiles_2) == 2
    assert tiles_2[0].image.shape == (640, 640, 3)
    assert tiles_2[1].image.shape == (640, 640, 3)
    # Overlap in resized space is 640 * 2 - 1138 = 142 px -> positive source overlap in 4K.
    overlap_4k = tiles_2[0].src_box_xyxy[2] - tiles_2[1].src_box_xyxy[0]
    assert overlap_4k > 450.0  # ~142 / (1138/3840) ~= 479 px in 4K

    # Remap box from right tile back to 4K right edge.
    mapped = tiles_2[1].map_box_to_rgb((540.0, 200.0, 640.0, 400.0), clip_shape=(2160, 3840))
    assert mapped[2] == pytest.approx(3840.0, abs=1.0)
    assert mapped[0] > 3400.0

    # Config switch to grid_4 and grid_8 without changing pipeline logic.
    tiles_4 = ModularRgbTiler(RgbPipelineConfig(tiling_mode=TilingMode.GRID_4)).tile(rgb_4k)
    tiles_8 = ModularRgbTiler(RgbPipelineConfig(tiling_mode=TilingMode.GRID_8)).tile(rgb_4k)
    assert len(tiles_4) == 4
    assert len(tiles_8) == 8
    assert all(t.image.shape == (640, 640, 3) for t in tiles_4)
    assert all(t.image.shape == (640, 640, 3) for t in tiles_8)


def test_geometry_native_square_roi_no_upscale_inverse_h_and_zone_mask() -> None:
    cal = _make_realistic_calibration()
    proj = GeometryProjector(
        PreprocessConfig(roi_padding_ratio=0.30),
        calibration=cal,
        capture_config=CaptureConfig(),
        rgb_config=RgbPipelineConfig(mode1_roi_window_px=640),
    )

    rgb_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    # 1) Small distant thermal person (14 px tall) -> native 640x640 window with NO upscaling!
    small_th_box = (316.0, 249.0, 324.0, 263.0)
    tile_small, res_small = proj.crop_native_rgb_roi(rgb_4k, small_th_box, window_size=640)
    assert tile_small is not None and res_small.is_valid
    assert tile_small.image.shape == (640, 640, 3)
    assert tile_small.scale_x == pytest.approx(1.0)
    assert tile_small.scale_y == pytest.approx(1.0)

    # 2) Huge close thermal box (280x280 -> ~1000 px padded in 4K) -> downscaled to 640x640.
    huge_th_box = (180.0, 120.0, 460.0, 400.0)
    tile_huge, res_huge = proj.crop_native_rgb_roi(rgb_4k, huge_th_box, window_size=640)
    assert tile_huge is not None and res_huge.is_valid
    assert tile_huge.image.shape == (640, 640, 3)
    assert tile_huge.scale_x < 1.0 and tile_huge.scale_y < 1.0

    # 3) Forward -> Inverse H_inf^-1 round-trip accuracy.
    fwd = proj.project_box((200.0, 180.0, 240.0, 260.0), padding_ratio=0.0)
    inv = proj.project_rgb_box_to_thermal(fwd.bbox_xyxy, rgb_shape=(2160, 3840))
    assert inv.is_valid
    assert inv.bbox_xyxy == pytest.approx((200.0, 180.0, 240.0, 260.0), abs=1e-2)

    # 4) Static zone mask: center 46.2 deg vs left/right 86 deg flanks.
    assert (
        proj.classify_rgb_zone((1850.0, 950.0, 1980.0, 1200.0), (2160, 3840))
        is DetectionZone.CENTER
    )
    assert (
        proj.classify_rgb_zone((100.0, 950.0, 220.0, 1200.0), (2160, 3840))
        is DetectionZone.FLANK
    )
    assert (
        proj.classify_rgb_zone((3550.0, 950.0, 3700.0, 1200.0), (2160, 3840))
        is DetectionZone.FLANK
    )

    # 5) Uncalibrated pinhole fallback still classifies CENTER vs FLANK and inverse-projects.
    uncal_proj = GeometryProjector(
        PreprocessConfig(),
        calibration=None,
        capture_config=CaptureConfig(),
        rgb_config=RgbPipelineConfig(),
    )
    assert uncal_proj.is_ready is False
    assert (
        uncal_proj.classify_rgb_zone((1850.0, 950.0, 1980.0, 1200.0), (2160, 3840))
        is DetectionZone.CENTER
    )
    assert (
        uncal_proj.classify_rgb_zone((100.0, 950.0, 220.0, 1200.0), (2160, 3840))
        is DetectionZone.FLANK
    )
    inv_fb = uncal_proj.project_rgb_box_to_thermal(
        (1850.0, 950.0, 1980.0, 1200.0),
        rgb_shape=(2160, 3840),
    )
    assert inv_fb.is_valid
    assert 260.0 < inv_fb.bbox_xyxy[0] < 360.0


# ---------------------------------------------------------------------------
# 4. Stage 3 NMS/WBF Tile Fusion, 3 RGB Modes & Local 2-3 FPS ROI Burst
# ---------------------------------------------------------------------------


def test_tile_overlap_fusion_nms_and_wbf() -> None:
    d1 = Detection(
        (1900.0, 900.0, 2000.0, 1100.0),
        0.90,
        DetectionSource.RGB,
        zone=DetectionZone.CENTER,
        coord_space=CoordSpace.RGB_4K,
    )
    d2 = Detection(
        (1910.0, 905.0, 2010.0, 1105.0),
        0.70,
        DetectionSource.RGB,
        zone=DetectionZone.CENTER,
        coord_space=CoordSpace.RGB_4K,
    )
    d_far = Detection(
        (200.0, 900.0, 300.0, 1100.0),
        0.85,
        DetectionSource.RGB,
        zone=DetectionZone.FLANK,
        coord_space=CoordSpace.RGB_4K,
    )

    nms_out = fuse_boxes_nms([d1, d2, d_far], iou_threshold=0.50)
    assert len(nms_out) == 2
    assert nms_out[0].bbox_xyxy == d1.bbox_xyxy

    wbf_out = fuse_boxes_wbf([d1, d2, d_far], iou_threshold=0.50)
    assert len(wbf_out) == 2
    # Weighted center between 1900 (w=0.9) and 1910 (w=0.7) -> 1904.375
    fused_center = next(d for d in wbf_out if d.zone is DetectionZone.CENTER)
    assert fused_center.bbox_xyxy[0] == pytest.approx((0.9 * 1900.0 + 0.7 * 1910.0) / 1.6, abs=1e-4)
    assert fused_center.confidence == pytest.approx(0.80, abs=1e-4)


def test_stage3_mode3_tiled_scan_triggers_local_4k_burst_and_night_skips_rgb() -> None:
    cal = _make_realistic_calibration()
    rgb_cfg = RgbPipelineConfig(
        tiling_mode=TilingMode.TWO_TILES_640,
        merge_method=TileMergeMethod.WBF,
        periodic_scan_sec=10.0,
        burst_fps=2.5,  # 0.4s period
        burst_confirm_frames=4,
        flanks_enabled=True,
    )
    proj = GeometryProjector(PreprocessConfig(), calibration=cal, rgb_config=rgb_cfg)
    tiler = ModularRgbTiler(rgb_cfg)

    # Synthetic 4K frame with a bright person in the LEFT FLANK (x=200..260, y=900..1080).
    rgb_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    rgb_4k[900:1080, 200:260] = 245

    thermal_det = MockDetector(source=DetectionSource.THERMAL, scripted_detections={})
    rgb_det = MockDetector(
        source=DetectionSource.RGB,
        detect_bright_blobs=True,
        brightness_threshold=200,
        min_blob_area_px=15,
        conf_threshold=0.35,
    )

    stage3 = Stage3Detector(
        DetectionConfig(),
        thermal_det,
        rgb_det,
        rgb_config=rgb_cfg,
        tracking_config=TrackingConfig(),
        rgb_tiler=tiler,
        zone_classifier=proj,
    )

    # t=0.0 -> baseline timer init, no RGB run.
    b0 = stage3.process(
        PreprocessOutput(
            frame_id=0,
            mono_ts=0.0,
            tensor_thermal=None,
            motion_triggered=False,
            weather_mode=WeatherMode.NORMAL,
            rgb_frame=rgb_4k,
            roi_projector_ready=True,
        )
    )
    assert b0.detections == ()
    assert b0.rgb_ran is False

    # t=10.0 -> Mode 3 periodic tiled scan fires (2 tiles), detects FLANK person & schedules burst!
    b1 = stage3.process(
        PreprocessOutput(
            frame_id=1,
            mono_ts=10.0,
            tensor_thermal=None,
            motion_triggered=False,
            weather_mode=WeatherMode.NORMAL,
            rgb_frame=rgb_4k,
            roi_projector_ready=True,
        )
    )
    assert b1.rgb_ran is True
    assert b1.rgb_flank_ran is True
    assert len(b1.detections) == 1
    assert b1.detections[0].zone is DetectionZone.FLANK
    assert b1.detections[0].coord_space is CoordSpace.RGB_4K
    assert stage3.active_burst_count == 1

    # t=10.2 -> before next 0.4s burst tick: no RGB run.
    b2 = stage3.process(
        PreprocessOutput(
            frame_id=2,
            mono_ts=10.2,
            tensor_thermal=None,
            motion_triggered=False,
            weather_mode=WeatherMode.NORMAL,
            rgb_frame=rgb_4k,
            roi_projector_ready=True,
        )
    )
    assert b2.rgb_ran is False
    assert b2.rgb_flank_ran is False

    # t=10.4 -> Burst #1 runs native 4K ROI crop around flank target!
    b3 = stage3.process(
        PreprocessOutput(
            frame_id=3,
            mono_ts=10.4,
            tensor_thermal=None,
            motion_triggered=False,
            weather_mode=WeatherMode.NORMAL,
            rgb_frame=rgb_4k,
            roi_projector_ready=True,
        )
    )
    assert b3.rgb_ran is True
    assert b3.rgb_flank_ran is True
    assert len(b3.detections) == 1
    assert b3.detections[0].zone is DetectionZone.FLANK

    # Night sleep -> RGB skipped, sensor_status remains OK (NOT DEGRADED), bursts cleared.
    b_night = stage3.process(
        PreprocessOutput(
            frame_id=4,
            mono_ts=10.8,
            tensor_thermal=None,
            motion_triggered=False,
            weather_mode=WeatherMode.NORMAL,
            rgb_frame=None,
            roi_projector_ready=True,
            daylight_phase=DaylightPhase.NIGHT,
            rgb_sleeping=True,
        )
    )
    assert b_night.sensor_status is SensorStatus.OK
    assert b_night.rgb_ran is False
    assert stage3.active_burst_count == 0


def test_stage3_mode1_weak_thermal_candidate_and_bg_anomaly_and_mode2_heat_budget() -> None:
    cal = _make_realistic_calibration()
    rgb_cfg = RgbPipelineConfig(
        heat_scan_interval_sec=1.0,
        mode1_bg_anomaly_threshold=0.50,
    )
    proj = GeometryProjector(PreprocessConfig(), calibration=cal, rgb_config=rgb_cfg)
    tiler = ModularRgbTiler(rgb_cfg)

    rgb_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    weak_det = Detection(
        (280.0, 200.0, 340.0, 290.0),
        0.50,
        DetectionSource.THERMAL,
    )  # T1 <= 0.50 < T2
    strong_det = Detection(
        (100.0, 100.0, 160.0, 200.0),
        0.90,
        DetectionSource.THERMAL,
    )  # >= T2, large

    thermal_det = MockDetector(
        source=DetectionSource.THERMAL,
        scripted_detections={1: [weak_det], 2: [strong_det], 3: [strong_det]},
    )
    rgb_det = MockDetector(
        source=DetectionSource.RGB,
        scripted_detections={
            1: [Detection((10.0, 10.0, 60.0, 110.0), 0.88, DetectionSource.RGB)],
            3: [Detection((10.0, 10.0, 60.0, 110.0), 0.82, DetectionSource.RGB)],
        },
    )

    class _StubCropper:
        def __init__(self) -> None:
            self.calls: list[tuple[float, float, float, float]] = []

        def crop_rgb_roi(self, rgb_frame, thermal_bbox_xyxy, velocity_xy=None):
            del velocity_xy
            self.calls.append(thermal_bbox_xyxy)
            return rgb_frame[:100, :100].copy(), (0, 0, 100, 100)

    cropper = _StubCropper()
    stage3 = Stage3Detector(
        DetectionConfig(),
        thermal_det,
        rgb_det,
        cropper,
        rgb_config=rgb_cfg,
        tracking_config=TrackingConfig(t1_candidate_threshold=0.35, t2_verified_threshold=0.65),
        rgb_tiler=tiler,
        zone_classifier=proj,
    )

    # Frame 1: Weak thermal detection (T1 <= 0.50 < T2) triggers Mode 1 ROI even though tall!
    b1 = stage3.process(
        PreprocessOutput(
            frame_id=1,
            mono_ts=0.1,
            tensor_thermal=np.zeros((1, 1, 512, 640), dtype=np.float32),
            motion_triggered=True,
            weather_mode=WeatherMode.NORMAL,
            rgb_frame=rgb_4k,
            roi_projector_ready=True,
        )
    )
    assert cropper.calls == [weak_det.bbox_xyxy]
    assert any(d.source is DetectionSource.RGB for d in b1.detections)

    # Frame 2: Strong large detection without candidate/bg_anomaly -> NO Mode 1 RGB.
    cropper.calls.clear()
    stage3.process(
        PreprocessOutput(
            frame_id=2,
            mono_ts=0.2,
            tensor_thermal=np.zeros((1, 1, 512, 640), dtype=np.float32),
            motion_triggered=True,
            weather_mode=WeatherMode.NORMAL,
            rgb_frame=rgb_4k,
            roi_projector_ready=True,
        )
    )
    assert cropper.calls == []

    # Frame 3: Strong large detection inside hot bg_anomaly_map -> triggers Mode 1 ROI!
    bg_map = np.zeros((512, 640), dtype=np.float32)
    bg_map[100:200, 100:160] = 0.85
    stage3.process(
        PreprocessOutput(
            frame_id=3,
            mono_ts=0.3,
            tensor_thermal=np.zeros((1, 1, 512, 640), dtype=np.float32),
            motion_triggered=True,
            weather_mode=WeatherMode.NORMAL,
            bg_anomaly_map=bg_map,
            rgb_frame=rgb_4k,
            roi_projector_ready=True,
        )
    )
    assert cropper.calls == [strong_det.bbox_xyxy]

    # Mode 2 (HEAT) tiled scan rate-limited by heat_scan_interval_sec=1.0s.
    b_heat_1 = stage3.process(
        PreprocessOutput(
            frame_id=4,
            mono_ts=1.0,
            tensor_thermal=None,
            motion_triggered=False,
            weather_mode=WeatherMode.HEAT,
            rgb_frame=rgb_4k,
            roi_projector_ready=True,
        )
    )
    assert b_heat_1.rgb_ran is True
    assert stage3.last_heat_scan_mono_ts == pytest.approx(1.0)

    b_heat_2 = stage3.process(
        PreprocessOutput(
            frame_id=5,
            mono_ts=1.4,  # 0.4s < 1.0s budget -> skipped
            tensor_thermal=None,
            motion_triggered=False,
            weather_mode=WeatherMode.HEAT,
            rgb_frame=rgb_4k,
            roi_projector_ready=True,
        )
    )
    assert b_heat_2.rgb_ran is False

    b_heat_3 = stage3.process(
        PreprocessOutput(
            frame_id=6,
            mono_ts=2.1,  # 1.1s >= 1.0s -> runs again
            tensor_thermal=None,
            motion_triggered=False,
            weather_mode=WeatherMode.HEAT,
            rgb_frame=rgb_4k,
            roi_projector_ready=True,
        )
    )
    assert b_heat_3.rgb_ran is True


# ---------------------------------------------------------------------------
# 5. Stage 4 Dual-Zone Tracking: H_inf^-1 Central Fusion, Event-Driven Flank, k_flank & Physics
# ---------------------------------------------------------------------------


def test_stage4_center_rgb_inverse_homography_fuses_into_unified_track() -> None:
    cal = _make_realistic_calibration()
    cfg = AppConfig()
    proj = GeometryProjector(cfg.preprocess, calibration=cal, capture_config=cfg.capture)
    svc = Stage4TrackerService(cfg, rgb_to_thermal_projector=proj)

    th_box = (300.0, 210.0, 336.0, 280.0)
    rgb_4k_box = proj.project_box(th_box, padding_ratio=0.0).bbox_xyxy

    events = []
    for fid in range(6):
        batch = DetectionBatch(
            frame_id=fid,
            mono_ts=fid * 0.1,
            detections=(
                Detection(th_box, 0.85, DetectionSource.THERMAL),
                Detection(
                    rgb_4k_box,
                    0.90,
                    DetectionSource.RGB,
                    zone=DetectionZone.CENTER,
                    coord_space=CoordSpace.RGB_4K,
                ),
            ),
            weather_mode=WeatherMode.HEAT,
            rgb_ran=True,
        )
        events, feedback = svc.process(batch, SensorStatus.OK, rgb_shape=(2160, 3840))

    # Single unified track (no duplicate IDs), fused THERMAL+RGB, verified even in HEAT!
    assert len(events) == 1
    assert events[0].source is DetectionSource.FUSED
    assert events[0].zone is DetectionZone.CENTER
    assert events[0].coord_space is CoordSpace.THERMAL
    assert events[0].state is TrackState.VERIFIED
    assert len(feedback.active_boxes_xyxy) == 1


def test_stage4_flank_tracker_event_driven_k_flank_and_scaled_distance() -> None:
    cfg = AppConfig(
        tracking=TrackingConfig(
            t1_candidate_threshold=0.35,
            t2_verified_threshold=0.65,
            confirm_frames_n=5,
            close_height_px=48,
            medium_height_px=22,
        ),
        rgb_pipeline=RgbPipelineConfig(
            flanks_enabled=True,
            flank_score_weight=0.75,
            burst_confirm_frames=5,
        ),
    )
    spatial = SpatialAnalyzer(cfg)
    # 100 m person on 4K flank (~46 px tall) MUST be FAR, NOT CLOSE (thermal close=48 px)!
    far_flank_box = (200.0, 1000.0, 224.0, 1046.0)
    assert (
        spatial.estimate_distance_sector(far_flank_box, coord_space=CoordSpace.RGB_4K)
        is DistanceSector.FAR
    )
    flank_az = spatial.compute_azimuth_deg(far_flank_box, coord_space=CoordSpace.RGB_4K)
    assert flank_az < -35.0  # Left periphery of 86 deg FOV (-43..+43 deg)

    svc = Stage4TrackerService(cfg)

    # Part A: Medium confidence flank (0.72 * 0.75 = 0.54 < T2=0.65) stays below VERIFIED!
    mid_box = (3550.0, 950.0, 3580.0, 1010.0)
    for step in range(6):
        t = step * 0.4
        evs, _ = svc.process(
            DetectionBatch(
                frame_id=step * 12,
                mono_ts=t,
                detections=(
                    Detection(
                        mid_box,
                        0.72,
                        DetectionSource.RGB,
                        zone=DetectionZone.FLANK,
                        coord_space=CoordSpace.RGB_4K,
                    ),
                ),
                weather_mode=WeatherMode.NORMAL,
                rgb_ran=True,
                rgb_flank_ran=True,
            ),
            rgb_shape=(2160, 3840),
        )
    assert len(evs) == 1
    assert evs[0].state is not TrackState.VERIFIED
    assert evs[0].integral_score == pytest.approx(0.72 * 0.75, abs=1e-3)

    # Part B: High confidence flank (0.95 * 0.75 = 0.7125 >= T2=0.65) with 30 FPS idle frames
    # in between 2.5 FPS burst ticks -> survives idle frames & verifies on hit 5!
    svc2 = Stage4TrackerService(cfg)
    burst_hits = {0, 12, 24, 36, 48}  # Every 0.4s at 30 FPS
    last_evs: list[TrackEvent] = []
    last_fb = None
    for fid in range(49):
        t = fid / 30.0
        is_burst = fid in burst_hits
        dets = (
            (
                Detection(
                    far_flank_box,
                    0.95,
                    DetectionSource.RGB,
                    zone=DetectionZone.FLANK,
                    coord_space=CoordSpace.RGB_4K,
                ),
            )
            if is_burst
            else ()
        )
        last_evs, last_fb = svc2.process(
            DetectionBatch(
                frame_id=fid,
                mono_ts=t,
                detections=dets,
                weather_mode=WeatherMode.NORMAL,
                rgb_ran=is_burst,
                rgb_flank_ran=is_burst,
            ),
            rgb_shape=(2160, 3840),
        )

    assert len(last_evs) == 1
    flank_ev = last_evs[0]
    assert flank_ev.state is TrackState.VERIFIED
    assert flank_ev.zone is DetectionZone.FLANK
    assert flank_ev.coord_space is CoordSpace.RGB_4K
    assert flank_ev.distance_sector is DistanceSector.FAR
    assert flank_ev.azimuth_deg < -35.0
    assert "rgb_only_flank" in flank_ev.flags
    # Flank 4K box MUST NOT leak into thermal MOG2 feedback!
    assert last_fb is not None
    assert last_fb.active_boxes_xyxy == ()


# ---------------------------------------------------------------------------
# 6. Stage 5 Flank 4K Crop, Boundary Handover & Night E2E
# ---------------------------------------------------------------------------


def test_stage5_flank_4k_crop_and_flank_center_boundary_handover(tmp_path: Path) -> None:
    cfg = AppConfig(
        decision=DecisionConfig(
            alert_min_duration_sec=1.5,
            track_cooldown_sec=30.0,
            storage_dir=str(tmp_path / "alerts"),
        ),
        rgb_pipeline=RgbPipelineConfig(
            flank_handover_azimuth_deg=5.0,
            flank_handover_window_sec=5.0,
        ),
    )
    notifier = ConsoleNotifier(link_available=True)
    thermal_frame = np.full((512, 640), 90, dtype=np.uint8)
    rgb_4k = np.full((2160, 3840, 3), 40, dtype=np.uint8)
    rgb_4k[950:1010, 3100:3160] = (10, 220, 30)  # Bright green flank target

    with Stage5DecisionEngine(config=cfg, notifier=notifier) as engine:
        # 1) Verified FAR flank track (height 60 px in 4K -> FAR/MEDIUM, NOT thermal CLOSE L3!).
        flank_ev = TrackEvent(
            track_id=10,
            state=TrackState.VERIFIED,
            bbox_xyxy=(3100.0, 950.0, 3160.0, 1010.0),
            integral_score=0.72,
            source=DetectionSource.RGB,
            azimuth_deg=25.0,
            distance_sector=DistanceSector.FAR,
            duration_sec=2.0,
            flags=("rgb_only_flank",),
            zone=DetectionZone.FLANK,
            coord_space=CoordSpace.RGB_4K,
        )
        pkt_flank = engine.process_event(
            event=flank_ev,
            mono_ts=10.0,
            wall_ts=1700049610.0,
            source_frame=thermal_frame,
            rgb_frame=rgb_4k,
            frame_id=100,
        )
        assert pkt_flank is not None
        assert pkt_flank.level is AlertLevel.L2_ALERT
        assert "rgb_only_flank" in pkt_flank.weather_flags
        # Native 4K crop extracted from rgb_4k (60x60x3 green), NOT empty thermal clip!
        assert pkt_flank.crop_image is not None
        assert pkt_flank.crop_image.shape == (60, 60, 3)
        assert int(pkt_flank.crop_image[30, 30, 1]) == 220

        # 2) Same person walks across boundary into CENTER thermal FOV 1.5s later at az=22.5 deg
        # (within 5 deg handover tolerance) -> cooldown transfers, NO duplicate L2 alert!
        center_ev = TrackEvent(
            track_id=11,
            state=TrackState.VERIFIED,
            bbox_xyxy=(610.0, 220.0, 635.0, 255.0),
            integral_score=0.86,
            source=DetectionSource.THERMAL,
            azimuth_deg=22.5,
            distance_sector=DistanceSector.MEDIUM,
            duration_sec=2.0,
            zone=DetectionZone.CENTER,
            coord_space=CoordSpace.THERMAL,
        )
        pkt_dup = engine.process_event(
            event=center_ev,
            mono_ts=11.5,
            wall_ts=1700049611.5,
            source_frame=thermal_frame,
            rgb_frame=rgb_4k,
            frame_id=145,
        )
        assert pkt_dup is None
        assert len(notifier.sent_light_packets) == 1


def test_e2e_night_rgb_sleep_does_not_degrade_thermal_alerts(tmp_path: Path) -> None:
    """At NIGHT with rgb_enabled=True, RGB sleeps cleanly and thermal person still fires L2/L3."""
    bg = _make_textured_thermal_bg(512, 640, seed=77)
    thermal_dir = tmp_path / "thermal_night"
    rgb_dir = tmp_path / "rgb_night"
    thermal_dir.mkdir()
    rgb_dir.mkdir()

    for idx in range(45):
        f = bg.copy()
        if idx >= 4:
            x1 = 290 + min(12, idx - 4)
            f[220:258, x1 : x1 + 18] = 238
        _, enc_th = cv2.imencode(".png", f)
        (thermal_dir / f"th_{idx:03d}.png").write_bytes(enc_th.tobytes())
        # RGB files exist on disk, but at 02:00 UTC night controller must put RGB to sleep.
        _, enc_rgb = cv2.imencode(".png", np.zeros((108, 192, 3), dtype=np.uint8))
        (rgb_dir / f"rgb_{idx:03d}.png").write_bytes(enc_rgb.tobytes())

    cfg = AppConfig(
        capture=CaptureConfig(
            fps=20.0,
            rgb_enabled=True,
            replay=ReplayConfig(
                mode="deterministic",
                thermal_source=str(thermal_dir),
                rgb_source=str(rgb_dir),
                start_wall_ts=_utc_ts(2026, 6, 15, 2, 0),  # 02:00 UTC -> NIGHT
            ),
        ),
        preprocess=PreprocessConfig(
            mog2_history=25,
            mog2_learning_rate=0.10,
            forced_wakeup_sec=2.0,
        ),
        tracking=TrackingConfig(confirm_frames_n=5),
        decision=DecisionConfig(
            alert_min_duration_sec=1.0,
            storage_dir=str(tmp_path / "night_alerts"),
        ),
        rgb_pipeline=RgbPipelineConfig(
            illumination=IlluminationConfig(mode="rtc_schedule", sleep_rgb_at_night=True)
        ),
    )

    snaps: list[TelemetrySnapshot] = []
    notifier = ConsoleNotifier(link_available=True)
    with PipelineOrchestrator(config=cfg, detector_backend="mock", notifier=notifier) as orch:
        summary = orch.run_deterministic(on_snapshot=snaps.append)

    assert summary.frames_processed == 45
    assert summary.worker_errors == ()
    assert all(s.daylight_phase is DaylightPhase.NIGHT for s in snaps)
    assert all(s.rgb_sleeping is True for s in snaps)
    assert all(s.rgb_frame is None for s in snaps)
    assert all(s.sensor_status is SensorStatus.OK for s in snaps)
    # Thermal alerts MUST fire normally at night (L2/L3 >= 1, NOT capped to L1!).
    assert (
        summary.alerts_by_level[AlertLevel.L2_ALERT]
        + summary.alerts_by_level[AlertLevel.L3_URGENT]
    ) >= 1

    # Smoke-test DebugHUD rendering during RGB night sleep.
    with DebugHUD(headless=True) as hud:
        canvas = hud.render(snaps[-1])
        assert canvas.shape == (720, 1280, 3)


def test_e2e_daytime_flank_mode3_periodic_scan_and_burst_alert(tmp_path: Path) -> None:
    """Static thermal scene + daytime person in 4K RGB flank -> Mode 3 scan -> burst -> L2 alert."""
    bg = _make_textured_thermal_bg(512, 640, seed=91)
    # Daytime textured RGB scene (intensity 45..135 keeps WeatherClassifier in NORMAL
    # while remaining below MockDetector's 200 brightness threshold).
    rgb_4k_flank = np.full((2160, 3840, 3), 65, dtype=np.uint8)
    for x in range(40, 3800, 80):
        cv2.line(rgb_4k_flank, (x, 20), (x, 2140), (125, 125, 125), 3)
    for y in range(40, 2120, 80):
        cv2.line(rgb_4k_flank, (20, y), (3820, y), (45, 45, 45), 3)
    # Right flank person (x=3480..3530, y=950..1070 -> h=120 px in 4K -> MEDIUM, az ~ +37 deg).
    rgb_4k_flank[950:1070, 3480:3530] = 248

    class _InMemoryFlankSource(BaseFrameSource):
        def __init__(self, total: int = 80, fps: float = 5.0) -> None:
            self._total = total
            self._fps = fps
            self._idx = 0

        def open(self) -> None:
            self._idx = 0

        def read(self) -> FramePacket | None:
            if self._idx >= self._total:
                return None
            fid = self._idx
            self._idx += 1
            mono_ts = fid / self._fps
            return FramePacket(
                frame_id=fid,
                mono_ts=mono_ts,
                wall_ts=_utc_ts(2026, 6, 15, 12, 0) + mono_ts,
                thermal_frame=bg,
                rgb_frame=rgb_4k_flank,
                sensor_status=SensorStatus.OK,
                daylight_phase=DaylightPhase.DAY,
                rgb_sleeping=False,
            )

        def close(self) -> None:
            pass

    cfg = AppConfig(
        capture=CaptureConfig(fps=5.0, rgb_enabled=True),
        preprocess=PreprocessConfig(forced_wakeup_sec=30.0),
        tracking=TrackingConfig(
            t1_candidate_threshold=0.35,
            t2_verified_threshold=0.65,
            confirm_frames_n=5,
        ),
        decision=DecisionConfig(
            alert_min_duration_sec=1.2,
            storage_dir=str(tmp_path / "flank_alerts"),
        ),
        rgb_pipeline=RgbPipelineConfig(
            tiling_mode=TilingMode.TWO_TILES_640,
            merge_method=TileMergeMethod.WBF,
            periodic_scan_sec=2.0,
            burst_fps=2.5,
            burst_confirm_frames=5,
            flanks_enabled=True,
            flank_score_weight=0.75,
        ),
    )

    notifier = ConsoleNotifier(link_available=True)
    snaps: list[TelemetrySnapshot] = []
    with PipelineOrchestrator(
        config=cfg,
        source=_InMemoryFlankSource(total=30, fps=5.0),  # 0.0s .. 5.8s
        detector_backend="mock",
        notifier=notifier,
    ) as orch:
        summary = orch.run_deterministic(on_snapshot=snaps.append)

    assert summary.worker_errors == ()
    assert summary.alerts_by_level[AlertLevel.L2_ALERT] >= 1
    assert len(notifier.sent_light_packets) >= 1
    flank_alert = notifier.sent_light_packets[0]
    assert flank_alert.level is AlertLevel.L2_ALERT
    assert "rgb_only_flank" in flank_alert.weather_flags
    assert flank_alert.track_events[0].zone is DetectionZone.FLANK
    assert flank_alert.track_events[0].coord_space is CoordSpace.RGB_4K
    assert flank_alert.track_events[0].azimuth_deg > 30.0
    assert flank_alert.crop_image is not None
    assert flank_alert.crop_image.ndim == 3 and flank_alert.crop_image.shape[2] == 3
