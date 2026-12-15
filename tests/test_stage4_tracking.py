"""Unit tests for Stage 4: tracking, verification, FP filtering, fusion, and spatial binding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nrk_vision.core.config import AppConfig, load_config
from nrk_vision.core.contracts import BBoxXYXY, Detection, DetectionBatch
from nrk_vision.core.enums import (
    DetectionSource,
    DistanceSector,
    SensorStatus,
    TrackState,
    WeatherMode,
)
from nrk_vision.stage4_tracking import (
    FalsePositiveFilter,
    SensorFusionScorer,
    SpatialAnalyzer,
    Stage4TrackerService,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def _load_default_config() -> AppConfig:
    return load_config(DEFAULT_CONFIG_PATH)


def _make_batch(
    frame_id: int,
    mono_ts: float,
    detections: list[Detection] | tuple[Detection, ...] = (),
    weather_mode: WeatherMode = WeatherMode.NORMAL,
    sensor_status: SensorStatus = SensorStatus.OK,
) -> DetectionBatch:
    return DetectionBatch(
        frame_id=frame_id,
        mono_ts=mono_ts,
        detections=tuple(detections),
        weather_mode=weather_mode,
        sensor_status=sensor_status,
    )


def _boxes_close(box_a: BBoxXYXY, box_b: BBoxXYXY, tol: float = 3.0) -> bool:
    return all(abs(a - b) <= tol for a, b in zip(box_a, box_b, strict=True))


def test_stationary_person_100_frames_keeps_id_reaches_verified_and_feedback() -> None:
    """Stationary person motionless for 100 frames keeps ID, verifies, and emits feedback."""
    config = _load_default_config()
    service = Stage4TrackerService(config)
    dt = 1.0 / config.capture.fps
    person_box: BBoxXYXY = (300.0, 200.0, 336.0, 272.0)

    seen_ids: set[int] = set()
    final_events = []
    final_feedback = None

    for frame_id in range(100):
        batch = _make_batch(
            frame_id=frame_id,
            mono_ts=frame_id * dt,
            detections=[
                Detection(
                    bbox_xyxy=person_box,
                    confidence=0.86,
                    source=DetectionSource.THERMAL,
                    class_name="person",
                )
            ],
        )
        events, feedback = service.process(batch, SensorStatus.OK)
        assert len(events) == 1
        seen_ids.add(events[0].track_id)
        assert feedback.frame_id == frame_id
        assert len(feedback.active_boxes_xyxy) == 1
        assert _boxes_close(feedback.active_boxes_xyxy[0], person_box, tol=2.0)
        final_events = events
        final_feedback = feedback

    assert len(seen_ids) == 1
    assert final_events[0].state == TrackState.VERIFIED
    assert final_events[0].integral_score >= config.tracking.t2_verified_threshold
    assert final_events[0].duration_sec == pytest.approx(99 * dt, abs=1e-6)
    assert final_feedback is not None
    assert len(final_feedback.active_boxes_xyxy) == 1


def test_nuc_freeze_15_frames_preserves_track_id_after_resume() -> None:
    """15-frame NUC_FREEZE pause holds track without losing ID when detections return."""
    config = _load_default_config()
    service = Stage4TrackerService(config)
    dt = 1.0 / config.capture.fps
    person_box: BBoxXYXY = (260.0, 210.0, 290.0, 268.0)

    initial_track_id: int | None = None
    # Warm up and verify track over 10 frames.
    for frame_id in range(10):
        batch = _make_batch(
            frame_id=frame_id,
            mono_ts=frame_id * dt,
            detections=[
                Detection(
                    bbox_xyxy=person_box,
                    confidence=0.88,
                    source=DetectionSource.THERMAL,
                )
            ],
        )
        events, _ = service.process(batch, SensorStatus.OK)
        assert len(events) == 1
        initial_track_id = events[0].track_id

    assert initial_track_id is not None

    # 15-frame NUC_FREEZE pause with no detections.
    for frame_id in range(10, 25):
        freeze_batch = _make_batch(
            frame_id=frame_id,
            mono_ts=frame_id * dt,
            detections=[],
            sensor_status=SensorStatus.NUC_FREEZE,
        )
        events, feedback = service.process(freeze_batch, SensorStatus.NUC_FREEZE)
        assert len(events) == 1
        assert events[0].track_id == initial_track_id
        assert "nuc_freeze_hold" in events[0].flags
        assert len(feedback.active_boxes_xyxy) == 1

    # Resume normal detections slightly shifted (realistic minor target movement).
    resumed_box: BBoxXYXY = (263.0, 210.0, 293.0, 268.0)
    for frame_id in range(25, 30):
        resume_batch = _make_batch(
            frame_id=frame_id,
            mono_ts=frame_id * dt,
            detections=[
                Detection(
                    bbox_xyxy=resumed_box,
                    confidence=0.87,
                    source=DetectionSource.THERMAL,
                )
            ],
        )
        events, _ = service.process(resume_batch, SensorStatus.OK)
        assert len(events) == 1
        assert events[0].track_id == initial_track_id
        assert events[0].state == TrackState.VERIFIED


def test_nuc_freeze_does_not_penalize_lost_age_even_longer_than_lost_hold() -> None:
    """Long NUC_FREEZE exceeding lost_hold_sec still preserves active track ID."""
    config = _load_default_config()
    service = Stage4TrackerService(config)
    person_box: BBoxXYXY = (300.0, 200.0, 330.0, 260.0)

    track_id = -1
    for i in range(6):
        events, _ = service.process(
            _make_batch(
                frame_id=i,
                mono_ts=i * 0.1,
                detections=[Detection(person_box, 0.85, DetectionSource.THERMAL)],
            ),
            SensorStatus.OK,
        )
        track_id = events[0].track_id

    # Freeze for 4.5 seconds (> lost_hold_sec = 3.0s).
    for step in range(1, 16):
        t = 0.5 + step * 0.3
        events, _ = service.process(
            _make_batch(frame_id=5 + step, mono_ts=t, detections=[]),
            SensorStatus.NUC_FREEZE,
        )
        assert len(events) == 1
        assert events[0].track_id == track_id

    events, _ = service.process(
        _make_batch(
            frame_id=25,
            mono_ts=5.1,
            detections=[Detection(person_box, 0.86, DetectionSource.THERMAL)],
        ),
        SensorStatus.OK,
    )
    assert len(events) == 1
    assert events[0].track_id == track_id
    assert events[0].state == TrackState.VERIFIED


def test_fp_filter_snow_flash_and_static_bg_anomaly_without_rgb_never_verify() -> None:
    """1-2 frame snow flashes and static bg_anomaly_map targets without RGB never reach VERIFIED."""
    config = _load_default_config()
    service = Stage4TrackerService(config)
    dt = 1.0 / config.capture.fps

    # Part A: 1-2 frame snow flash in PRECIPITATION.
    snow_box: BBoxXYXY = (120.0, 140.0, 124.0, 144.0)
    for frame_id in range(2):
        events, _ = service.process(
            _make_batch(
                frame_id=frame_id,
                mono_ts=frame_id * dt,
                detections=[Detection(snow_box, 0.82, DetectionSource.THERMAL)],
                weather_mode=WeatherMode.PRECIPITATION,
            ),
            SensorStatus.OK,
        )
        for ev in events:
            assert ev.state != TrackState.VERIFIED

    # Even a normal-sized 2-frame transient flash must not reach VERIFIED.
    flash_box: BBoxXYXY = (400.0, 200.0, 424.0, 250.0)
    for frame_id in range(2, 4):
        events, _ = service.process(
            _make_batch(
                frame_id=frame_id,
                mono_ts=frame_id * dt,
                detections=[Detection(flash_box, 0.90, DetectionSource.THERMAL)],
                weather_mode=WeatherMode.PRECIPITATION,
            ),
            SensorStatus.OK,
        )
        for ev in events:
            assert ev.state != TrackState.VERIFIED

    # Part B: Static hotspot inside bg_anomaly_map without RGB for 20 frames.
    service_bg = Stage4TrackerService(config)
    bg_map = np.zeros(
        (config.capture.thermal_height, config.capture.thermal_width),
        dtype=np.float32,
    )
    hotspot_box: BBoxXYXY = (200.0, 180.0, 232.0, 244.0)
    bg_map[170:255, 190:245] = 0.92

    for frame_id in range(20):
        events, _ = service_bg.process(
            _make_batch(
                frame_id=frame_id,
                mono_ts=frame_id * dt,
                detections=[Detection(hotspot_box, 0.88, DetectionSource.THERMAL)],
            ),
            SensorStatus.OK,
            bg_anomaly_map=bg_map,
        )
        for ev in events:
            assert ev.state != TrackState.VERIFIED
            assert "static_bg_heat" in ev.flags

    # Part C: Same zone WITH RGB confirmation DOES reach VERIFIED.
    service_bg_rgb = Stage4TrackerService(config)
    final_events = []
    for frame_id in range(10):
        events, _ = service_bg_rgb.process(
            _make_batch(
                frame_id=frame_id,
                mono_ts=frame_id * dt,
                detections=[
                    Detection(hotspot_box, 0.88, DetectionSource.THERMAL),
                    Detection(hotspot_box, 0.85, DetectionSource.RGB),
                ],
            ),
            SensorStatus.OK,
            bg_anomaly_map=bg_map,
        )
        final_events = events

    assert len(final_events) == 1
    assert final_events[0].state == TrackState.VERIFIED
    assert final_events[0].source == DetectionSource.FUSED


def test_fp_filter_oscillatory_branch_vehicle_and_dynamic_confirm_window() -> None:
    """Oscillating branches and wide vehicles are filtered; confirm N adapts to weather/speed."""
    config = _load_default_config()
    fp_filter = FalsePositiveFilter(config)

    # Dynamic N: longer in PRECIPITATION and LOW_VISIBILITY, shorter for fast close targets.
    n_normal = fp_filter.required_confirm_frames(WeatherMode.NORMAL, DistanceSector.MEDIUM, 10.0)
    n_precip = fp_filter.required_confirm_frames(
        WeatherMode.PRECIPITATION, DistanceSector.MEDIUM, 10.0
    )
    n_low_vis = fp_filter.required_confirm_frames(
        WeatherMode.LOW_VISIBILITY, DistanceSector.MEDIUM, 10.0
    )
    n_fast_close = fp_filter.required_confirm_frames(
        WeatherMode.NORMAL, DistanceSector.CLOSE, 80.0
    )
    assert n_precip > n_normal
    assert n_low_vis > n_normal
    assert n_fast_close < n_normal

    # Rhythmic branch oscillation (large path length, near-zero net displacement, reversals).
    service = Stage4TrackerService(config)
    dt = 1.0 / config.capture.fps
    osc_offsets = [0.0, 12.0, 0.0, 12.0, 0.0, 12.0, 0.0, 12.0, 0.0, 12.0]
    for frame_id, dx in enumerate(osc_offsets):
        box: BBoxXYXY = (300.0 + dx, 200.0, 328.0 + dx, 256.0)
        events, _ = service.process(
            _make_batch(
                frame_id=frame_id,
                mono_ts=frame_id * dt,
                detections=[Detection(box, 0.85, DetectionSource.THERMAL)],
                weather_mode=WeatherMode.HIGH_WIND,
            ),
            SensorStatus.OK,
        )
    assert len(events) == 1
    assert events[0].state != TrackState.VERIFIED
    assert "oscillatory_motion" in events[0].flags

    # Wide vehicle proportions without RGB confirmation do not verify.
    service_veh = Stage4TrackerService(config)
    vehicle_box: BBoxXYXY = (100.0, 200.0, 260.0, 250.0)  # aspect = 3.2, area = 8000
    for frame_id in range(10):
        events, _ = service_veh.process(
            _make_batch(
                frame_id=frame_id,
                mono_ts=frame_id * dt,
                detections=[Detection(vehicle_box, 0.90, DetectionSource.THERMAL)],
            ),
            SensorStatus.OK,
        )
    for ev in events:
        assert ev.state != TrackState.VERIFIED


def test_heat_mode_without_rgb_caps_track_at_candidate_and_below_t2() -> None:
    """In HEAT without RGB, score stays below T2 and track never rises above CANDIDATE (L1)."""
    config = _load_default_config()
    service = Stage4TrackerService(config)
    scorer = SensorFusionScorer(config)
    _, heat_t2 = scorer.effective_thresholds(WeatherMode.HEAT)

    dt = 1.0 / config.capture.fps
    person_box: BBoxXYXY = (310.0, 210.0, 342.0, 274.0)

    # 20 frames of high-confidence thermal-only detections in HEAT.
    last_events = []
    for frame_id in range(20):
        events, _ = service.process(
            _make_batch(
                frame_id=frame_id,
                mono_ts=frame_id * dt,
                detections=[Detection(person_box, 0.95, DetectionSource.THERMAL)],
                weather_mode=WeatherMode.HEAT,
            ),
            SensorStatus.OK,
        )
        assert len(events) == 1
        assert events[0].state == TrackState.CANDIDATE
        assert events[0].integral_score < heat_t2
        assert "low_contrast" in events[0].flags
        last_events = events

    track_id = last_events[0].track_id

    # Once RGB confirmation arrives, the same track_id fuses and upgrades to VERIFIED.
    events_rgb, _ = service.process(
        _make_batch(
            frame_id=20,
            mono_ts=20 * dt,
            detections=[
                Detection(person_box, 0.90, DetectionSource.THERMAL),
                Detection(person_box, 0.88, DetectionSource.RGB),
            ],
            weather_mode=WeatherMode.HEAT,
        ),
        SensorStatus.OK,
    )
    assert len(events_rgb) == 1
    assert events_rgb[0].track_id == track_id
    assert events_rgb[0].source == DetectionSource.FUSED
    assert events_rgb[0].integral_score >= heat_t2
    assert events_rgb[0].state == TrackState.VERIFIED


def test_low_visibility_reduces_rgb_weight_while_allowing_thermal_verification() -> None:
    """LOW_VISIBILITY downweights RGB-only scores while permitting thermal verification."""
    config = _load_default_config()
    scorer = SensorFusionScorer(config)

    rgb_only_low_vis = scorer.score(
        thermal_conf=None,
        rgb_conf=0.90,
        weather_mode=WeatherMode.LOW_VISIBILITY,
        sensor_status=SensorStatus.OK,
        class_name="person",
    )
    assert rgb_only_low_vis.integral_score < rgb_only_low_vis.effective_t2
    assert not rgb_only_low_vis.can_verify

    thermal_low_vis = scorer.score(
        thermal_conf=0.85,
        rgb_conf=None,
        weather_mode=WeatherMode.LOW_VISIBILITY,
        sensor_status=SensorStatus.OK,
        class_name="person",
    )
    assert thermal_low_vis.integral_score >= thermal_low_vis.effective_t2
    assert thermal_low_vis.can_verify
    assert "reduced_range" in thermal_low_vis.flags


def test_azimuth_calculation_center_left_and_right_edges() -> None:
    """Azimuth maps frame center -> 0 deg, left edge -> -23.1 deg, right edge -> +23.1 deg."""
    config = _load_default_config()
    spatial = SpatialAnalyzer(config)

    # Center box: cx = 320.0 -> 0.0 deg
    center_az = spatial.compute_azimuth_deg((310.0, 200.0, 330.0, 260.0))
    assert center_az == pytest.approx(0.0, abs=1e-6)

    # Left edge box: cx = 0.0 -> -23.1 deg
    left_az = spatial.compute_azimuth_deg((0.0, 200.0, 0.0, 260.0))
    assert left_az == pytest.approx(-23.1, abs=1e-3)

    # Right edge box: cx = 640.0 -> +23.1 deg
    right_az = spatial.compute_azimuth_deg((640.0, 200.0, 640.0, 260.0))
    assert right_az == pytest.approx(23.1, abs=1e-3)

    # Symmetry check
    left_quarter = spatial.compute_azimuth_deg((150.0, 200.0, 170.0, 260.0))
    right_quarter = spatial.compute_azimuth_deg((470.0, 200.0, 490.0, 260.0))
    assert left_quarter == pytest.approx(-right_quarter, abs=1e-6)


def test_distance_sector_and_group_size_clustering() -> None:
    """Distance sectors follow configured pixel heights and nearby tracks cluster into groups."""
    config = _load_default_config()
    spatial = SpatialAnalyzer(config)

    assert spatial.estimate_distance_sector((100.0, 100.0, 130.0, 160.0)) == DistanceSector.CLOSE
    assert spatial.estimate_distance_sector((100.0, 100.0, 118.0, 130.0)) == DistanceSector.MEDIUM
    assert spatial.estimate_distance_sector((100.0, 100.0, 108.0, 114.0)) == DistanceSector.FAR

    group_sizes = spatial.compute_group_sizes(
        {
            1: (100.0, 200.0, 124.0, 250.0),
            2: (140.0, 202.0, 164.0, 252.0),
            3: (180.0, 204.0, 204.0, 254.0),
            4: (520.0, 200.0, 544.0, 250.0),
        }
    )
    assert group_sizes == {1: 3, 2: 3, 3: 3, 4: 1}


def test_lost_window_expiration_byte_stage2_and_gmc_shift() -> None:
    """Verify LOST recovery/timeout via mono_ts, Byte low-conf matching, and GMC shift."""
    config = _load_default_config()
    service = Stage4TrackerService(config)
    box: BBoxXYXY = (200.0, 200.0, 230.0, 260.0)

    # Confirm track over 6 frames (t = 0.0 .. 0.5s).
    tid = -1
    for i in range(6):
        events, _ = service.process(
            _make_batch(i, i * 0.1, [Detection(box, 0.85, DetectionSource.THERMAL)]),
            SensorStatus.OK,
        )
        tid = events[0].track_id
    assert events[0].state == TrackState.VERIFIED

    # Byte Stage 2: low-confidence detection (below T1=0.35, above low_conf=0.15) keeps track alive.
    events, _ = service.process(
        _make_batch(6, 0.6, [Detection(box, 0.22, DetectionSource.THERMAL)]),
        SensorStatus.OK,
    )
    assert len(events) == 1
    assert events[0].track_id == tid

    # GMC global camera shift of +25px in X keeps the same track_id.
    shifted_box: BBoxXYXY = (225.0, 200.0, 255.0, 260.0)
    events, _ = service.process(
        _make_batch(7, 0.7, [Detection(shifted_box, 0.86, DetectionSource.THERMAL)]),
        SensorStatus.OK,
        gmc_shift=(25.0, 0.0),
    )
    assert len(events) == 1
    assert events[0].track_id == tid

    # Target temporarily occluded -> enters LOST, stays alive for 2.0s (< lost_hold_sec=3.0s).
    events, _ = service.process(_make_batch(8, 1.0, []), SensorStatus.OK)
    assert len(events) == 1
    assert events[0].state == TrackState.LOST

    events, _ = service.process(_make_batch(9, 2.8, []), SensorStatus.OK)
    assert len(events) == 1
    assert events[0].state == TrackState.LOST
    assert events[0].track_id == tid

    # Target returns within lost_hold_sec -> resumes same track_id and VERIFIED state.
    events, _ = service.process(
        _make_batch(10, 3.0, [Detection(shifted_box, 0.88, DetectionSource.THERMAL)]),
        SensorStatus.OK,
    )
    assert len(events) == 1
    assert events[0].track_id == tid
    assert events[0].state == TrackState.VERIFIED

    # Target leaves frame completely -> expires after lost_hold_sec (3.0s).
    events, _ = service.process(_make_batch(11, 3.5, []), SensorStatus.OK)
    assert len(events) == 1
    assert events[0].state == TrackState.LOST

    events, feedback = service.process(_make_batch(12, 6.6, []), SensorStatus.OK)
    assert events == []
    assert feedback.active_boxes_xyxy == ()
