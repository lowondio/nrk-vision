"""Unit tests for Stage 3 detection layer (thermal, RGB ROI, MockDetector, Stage3Detector)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from nrk_vision.core.config import DetectionConfig
from nrk_vision.core.contracts import (
    BBoxXYXY,
    Detection,
    DetectionBatch,
    FrameArray,
    PreprocessOutput,
)
from nrk_vision.core.enums import DetectionSource, SensorStatus, WeatherMode
from nrk_vision.stage3_detection import (
    BaseDetector,
    MockDetector,
    RgbRoiDetector,
    RoiCropperProtocol,
    Stage3Detector,
    ThermalYoloDetector,
)

# ---------------------------------------------------------------------------
# Helpers & Test Doubles
# ---------------------------------------------------------------------------


def _make_thermal_tensor(height: int = 512, width: int = 640) -> np.ndarray:
    return np.zeros((1, 1, height, width), dtype=np.float32)


def _make_rgb_frame(height: int = 216, width: int = 384) -> FrameArray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def _make_preprocess_output(
    *,
    frame_id: int = 1,
    mono_ts: float = 0.0,
    motion_triggered: bool = True,
    with_tensor: bool = True,
    weather_mode: WeatherMode = WeatherMode.NORMAL,
    with_rgb: bool = True,
    roi_projector_ready: bool = True,
) -> PreprocessOutput:
    return PreprocessOutput(
        frame_id=frame_id,
        mono_ts=mono_ts,
        tensor_thermal=_make_thermal_tensor() if with_tensor else None,
        motion_triggered=motion_triggered,
        weather_mode=weather_mode,
        rgb_frame=_make_rgb_frame() if with_rgb else None,
        roi_projector_ready=roi_projector_ready,
    )


class StubRoiCropper:
    """Deterministic DI RoiCropperProtocol double."""

    def __init__(self, *, return_none: bool = False) -> None:
        self.return_none = return_none
        self.calls: list[BBoxXYXY] = []

    def crop_rgb_roi(
        self,
        rgb_frame: FrameArray,
        thermal_bbox_xyxy: BBoxXYXY,
        velocity_xy: tuple[float, float] | None = None,
    ) -> tuple[FrameArray, tuple[int, int, int, int]] | None:
        del velocity_xy
        self.calls.append(thermal_bbox_xyxy)
        if self.return_none:
            return None
        roi_box = (40, 30, 120, 110)
        crop = rgb_frame[roi_box[1] : roi_box[3], roi_box[0] : roi_box[2]].copy()
        return crop, roi_box


@dataclass
class _FakeBoxes:
    xyxy: np.ndarray
    conf: np.ndarray
    cls: np.ndarray


@dataclass
class _FakeResult:
    boxes: _FakeBoxes | None


class _FakeYoloBackend:
    """In-memory stand-in for ultralytics.YOLO for deterministic unit tests."""

    def __init__(self, outputs_per_image: list[_FakeResult]) -> None:
        self.outputs_per_image = outputs_per_image
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    def predict(self, source: Any, **kwargs: Any) -> list[_FakeResult]:
        self.calls.append((source, kwargs))
        if isinstance(source, list):
            return self.outputs_per_image[: len(source)]
        return [self.outputs_per_image[0]] if self.outputs_per_image else []


# ---------------------------------------------------------------------------
# Stage3Detector: Motion Gate & Degraded Mode
# ---------------------------------------------------------------------------


def test_motion_triggered_false_skips_thermal_detector() -> None:
    cfg = DetectionConfig(rgb_periodic_check_sec=10.0)
    thermal_det = MockDetector(
        source=DetectionSource.THERMAL,
        scripted_detections={
            1: [Detection((100.0, 100.0, 140.0, 180.0), 0.9, DetectionSource.THERMAL)]
        },
    )
    rgb_det = MockDetector(source=DetectionSource.RGB, scripted_detections={})
    service = Stage3Detector(cfg, thermal_det, rgb_det, StubRoiCropper())

    batch = service.process(
        _make_preprocess_output(frame_id=1, mono_ts=1.0, motion_triggered=False)
    )

    assert isinstance(batch, DetectionBatch)
    assert batch.frame_id == 1
    assert batch.mono_ts == pytest.approx(1.0)
    assert batch.detections == ()
    assert batch.sensor_status is SensorStatus.OK
    assert thermal_det.call_count == 0
    assert rgb_det.call_count == 0


def test_tensor_thermal_none_skips_thermal_detector() -> None:
    cfg = DetectionConfig(rgb_periodic_check_sec=10.0)
    thermal_det = MockDetector(source=DetectionSource.THERMAL, scripted_detections={})
    service = Stage3Detector(cfg, thermal_det)

    batch = service.process(
        _make_preprocess_output(
            frame_id=2,
            mono_ts=2.0,
            motion_triggered=True,
            with_tensor=False,
        )
    )

    assert batch.detections == ()
    assert thermal_det.call_count == 0


def test_degraded_mode_when_rgb_frame_is_none() -> None:
    cfg = DetectionConfig(rgb_roi_trigger_max_height_px=22, rgb_periodic_check_sec=10.0)
    small_thermal = Detection(
        bbox_xyxy=(200.0, 150.0, 210.0, 164.0),  # height 14 px -> would trigger RGB if available
        confidence=0.78,
        source=DetectionSource.THERMAL,
    )
    thermal_det = MockDetector(
        source=DetectionSource.THERMAL,
        scripted_detections={10: [small_thermal], 11: [small_thermal]},
    )
    rgb_det = MockDetector(
        source=DetectionSource.RGB,
        scripted_detections={
            10: [Detection((0.0, 0.0, 10.0, 20.0), 0.9, DetectionSource.RGB)],
            11: [Detection((0.0, 0.0, 10.0, 20.0), 0.9, DetectionSource.RGB)],
        },
    )
    cropper = StubRoiCropper()
    service = Stage3Detector(cfg, thermal_det, rgb_det, cropper)

    # Frame 10: HEAT + small bbox + rgb_frame=None -> must not crash, must emit DEGRADED.
    batch1 = service.process(
        _make_preprocess_output(
            frame_id=10,
            mono_ts=0.0,
            motion_triggered=True,
            weather_mode=WeatherMode.HEAT,
            with_rgb=False,
        )
    )
    # Frame 11: 15s later (periodic timer due) + rgb_frame=None -> still no crash.
    batch2 = service.process(
        _make_preprocess_output(
            frame_id=11,
            mono_ts=15.0,
            motion_triggered=False,
            weather_mode=WeatherMode.NORMAL,
            with_rgb=False,
        )
    )

    assert batch1.sensor_status is SensorStatus.DEGRADED
    assert batch1.detections == (small_thermal,)
    assert batch2.sensor_status is SensorStatus.DEGRADED
    assert batch2.detections == ()
    assert thermal_det.call_count == 1
    assert rgb_det.call_count == 0
    assert cropper.calls == []


# ---------------------------------------------------------------------------
# Stage3Detector: 3 PRD RGB Trigger Rules
# ---------------------------------------------------------------------------


def test_rgb_trigger_rule_a_small_distant_thermal_box_only() -> None:
    cfg = DetectionConfig(rgb_roi_trigger_max_height_px=22, rgb_periodic_check_sec=10.0)
    large_det = Detection(
        bbox_xyxy=(100.0, 100.0, 140.0, 160.0),  # height = 60 px > 22 px
        confidence=0.88,
        source=DetectionSource.THERMAL,
    )
    small_det = Detection(
        bbox_xyxy=(300.0, 200.0, 308.0, 214.0),  # height = 14 px <= 22 px (100m person)
        confidence=0.62,
        source=DetectionSource.THERMAL,
    )
    rgb_confirm = Detection(
        bbox_xyxy=(10.0, 10.0, 35.0, 56.0),
        confidence=0.91,
        source=DetectionSource.RGB,
    )

    thermal_det = MockDetector(
        source=DetectionSource.THERMAL,
        scripted_detections={1: [large_det], 2: [small_det]},
    )
    rgb_det = MockDetector(
        source=DetectionSource.RGB,
        scripted_detections={2: [rgb_confirm]},
    )
    cropper = StubRoiCropper()
    assert isinstance(cropper, RoiCropperProtocol)

    service = Stage3Detector(cfg, thermal_det, rgb_det, cropper)

    # Frame 1: Large box in NORMAL weather -> RGB must NOT run.
    batch1 = service.process(
        _make_preprocess_output(frame_id=1, mono_ts=1.0, weather_mode=WeatherMode.NORMAL)
    )
    assert batch1.detections == (large_det,)
    assert rgb_det.call_count == 0
    assert cropper.calls == []

    # Frame 2: Small 14 px box in NORMAL weather -> Rule (a) triggers ROI crop + RGB.
    batch2 = service.process(
        _make_preprocess_output(frame_id=2, mono_ts=2.0, weather_mode=WeatherMode.NORMAL)
    )
    assert rgb_det.call_count == 1
    assert cropper.calls == [small_det.bbox_xyxy]
    assert len(batch2.detections) == 2
    assert batch2.detections[0] == small_det
    assert batch2.detections[1].source is DetectionSource.RGB
    assert batch2.detections[1].bbox_xyxy == small_det.bbox_xyxy
    assert batch2.detections[1].confidence == pytest.approx(0.91)
    assert batch2.detections[1].class_name == "person"


@pytest.mark.parametrize("weather", [WeatherMode.HEAT, WeatherMode.PRECIPITATION])
def test_rgb_trigger_rule_b_adverse_weather_confirms_large_box(weather: WeatherMode) -> None:
    cfg = DetectionConfig(rgb_roi_trigger_max_height_px=22, rgb_periodic_check_sec=10.0)
    large_det = Detection(
        bbox_xyxy=(50.0, 60.0, 110.0, 180.0),  # height = 120 px (> 22 px)
        confidence=0.71,
        source=DetectionSource.THERMAL,
    )
    rgb_confirm = Detection(
        bbox_xyxy=(12.0, 14.0, 60.0, 75.0),
        confidence=0.84,
        source=DetectionSource.RGB,
    )

    thermal_det = MockDetector(
        source=DetectionSource.THERMAL,
        scripted_detections={5: [large_det]},
    )
    rgb_det = MockDetector(
        source=DetectionSource.RGB,
        scripted_detections={5: [rgb_confirm]},
    )
    cropper = StubRoiCropper()
    service = Stage3Detector(cfg, thermal_det, rgb_det, cropper)

    batch = service.process(
        _make_preprocess_output(frame_id=5, mono_ts=1.0, weather_mode=weather)
    )

    assert batch.weather_mode is weather
    assert cropper.calls == [large_det.bbox_xyxy]
    assert rgb_det.call_count == 1
    sources = [det.source for det in batch.detections]
    assert sources == [DetectionSource.THERMAL, DetectionSource.RGB]


def test_rgb_trigger_rule_c_periodic_10s_timer_uses_mono_ts_even_without_motion() -> None:
    cfg = DetectionConfig(rgb_periodic_check_sec=10.0)
    overview_person = Detection(
        bbox_xyxy=(120.0, 80.0, 165.0, 170.0),
        confidence=0.87,
        source=DetectionSource.RGB,
    )
    thermal_det = MockDetector(source=DetectionSource.THERMAL, scripted_detections={})
    rgb_det = MockDetector(
        source=DetectionSource.RGB,
        scripted_detections={3: [overview_person], 5: [overview_person]},
    )
    service = Stage3Detector(cfg, thermal_det, rgb_det, StubRoiCropper())

    # t=100.0: initializes periodic baseline, no RGB run yet.
    b1 = service.process(
        _make_preprocess_output(frame_id=1, mono_ts=100.0, motion_triggered=False)
    )
    assert b1.detections == ()
    assert rgb_det.call_count == 0

    # t=109.9: elapsed 9.9s < 10.0s -> still no RGB run.
    b2 = service.process(
        _make_preprocess_output(frame_id=2, mono_ts=109.9, motion_triggered=False)
    )
    assert b2.detections == ()
    assert rgb_det.call_count == 0

    # t=110.0: elapsed 10.0s >= 10.0s -> periodic overview RGB check runs despite no motion!
    b3 = service.process(
        _make_preprocess_output(frame_id=3, mono_ts=110.0, motion_triggered=False)
    )
    assert thermal_det.call_count == 0
    assert rgb_det.call_count == 1
    assert b3.detections == (overview_person,)
    assert service.last_rgb_check_mono_ts == pytest.approx(110.0)

    # t=115.0: elapsed 5.0s since last check -> no RGB run.
    b4 = service.process(
        _make_preprocess_output(frame_id=4, mono_ts=115.0, motion_triggered=False)
    )
    assert b4.detections == ()
    assert rgb_det.call_count == 1

    # t=120.5: elapsed 10.5s >= 10.0s -> periodic check triggers again.
    b5 = service.process(
        _make_preprocess_output(frame_id=5, mono_ts=120.5, motion_triggered=False)
    )
    assert rgb_det.call_count == 2
    assert b5.detections == (overview_person,)
    assert service.last_rgb_check_mono_ts == pytest.approx(120.5)


# ---------------------------------------------------------------------------
# MockDetector: Scripted & Synthetic Bright Blobs
# ---------------------------------------------------------------------------


def test_mock_detector_scripted_and_bright_blob_modes() -> None:
    # 1) Synthetic bright blob mode on a float32 [0, 1] 4D thermal tensor.
    blob_detector = MockDetector(
        source=DetectionSource.THERMAL,
        brightness_threshold=200,
        min_blob_area_px=20,
        conf_threshold=0.5,
    )
    assert isinstance(blob_detector, BaseDetector)
    with blob_detector:
        assert blob_detector.warmed_up is True
        tensor = np.zeros((1, 1, 128, 160), dtype=np.float32)
        tensor[0, 0, 20:40, 30:45] = 0.95  # 20x15 bright blob -> area=300
        tensor[0, 0, 80:83, 100:103] = 1.0  # 3x3 small noise -> area=9 < min_blob_area_px
        dets = blob_detector.detect(tensor, frame_id=7)

    assert blob_detector.closed is True
    assert len(dets) == 1
    assert dets[0].bbox_xyxy == (30.0, 20.0, 45.0, 40.0)
    assert dets[0].source is DetectionSource.THERMAL
    assert dets[0].class_name == "person"
    assert 0.90 <= dets[0].confidence <= 0.99

    # 2) Scripted mode respects conf_threshold and records call history.
    high_det = Detection((10.0, 10.0, 30.0, 50.0), 0.85, DetectionSource.RGB)
    low_det = Detection((60.0, 10.0, 80.0, 50.0), 0.15, DetectionSource.RGB)
    scripted = MockDetector(
        source=DetectionSource.RGB,
        scripted_detections={42: [high_det, low_det]},
        conf_threshold=0.35,
    )
    out = scripted.detect(_make_rgb_frame(), frame_id=42)
    assert out == [high_det]
    assert scripted.called_frame_ids == [42]


# ---------------------------------------------------------------------------
# ThermalYoloDetector & RgbRoiDetector (lazy import + stubbed YOLO backend)
# ---------------------------------------------------------------------------


def test_thermal_yolo_detector_native_640x512_and_strict_person_filtering() -> None:
    cfg = DetectionConfig(
        thermal_model_path="models/thermal_person.engine",
        thermal_conf_threshold=0.30,
        nms_iou_threshold=0.45,
        device="cuda:0",
        precision="fp16",
    )
    fake_result = _FakeResult(
        boxes=_FakeBoxes(
            xyxy=np.array(
                [
                    [100.0, 120.0, 130.0, 180.0],  # person, conf=0.82 -> keep
                    [200.0, 100.0, 250.0, 190.0],  # class 2 (car) -> filter out
                    [300.0, 200.0, 315.0, 220.0],  # person, conf=0.20 < 0.30 -> filter out
                ],
                dtype=np.float32,
            ),
            conf=np.array([0.82, 0.95, 0.20], dtype=np.float32),
            cls=np.array([0, 2, 0], dtype=np.float32),
        )
    )
    fake_backend = _FakeYoloBackend([fake_result])
    loaded_paths: list[str] = []

    def factory(path: str) -> _FakeYoloBackend:
        loaded_paths.append(path)
        return fake_backend

    detector = ThermalYoloDetector(cfg, person_class_id=0, model_factory=factory)
    # Lazy loading: model must not be loaded upon __init__.
    assert detector.is_loaded is False
    assert loaded_paths == []

    detector.warmup()
    assert detector.is_loaded is True
    assert loaded_paths == ["models/thermal_person.engine"]

    dets = detector.detect(_make_thermal_tensor(512, 640), frame_id=9)
    assert len(dets) == 1
    assert dets[0].bbox_xyxy == (100.0, 120.0, 130.0, 180.0)
    assert dets[0].confidence == pytest.approx(0.82, abs=1e-5)
    assert dets[0].source is DetectionSource.THERMAL
    assert dets[0].class_name == "person"

    # Verify native 640x512 without letterbox arguments passed to backend.
    last_img, last_kwargs = fake_backend.calls[-1]
    assert last_img.shape == (512, 640, 3)
    assert last_kwargs["imgsz"] == (512, 640)
    assert last_kwargs["rect"] is False
    assert last_kwargs["classes"] == [0]
    assert last_kwargs["conf"] == pytest.approx(0.30)
    assert last_kwargs["half"] is True

    detector.close()
    assert detector.is_loaded is False


def test_rgb_roi_detector_batch_coord_remapping_and_thermal_anchoring() -> None:
    cfg = DetectionConfig(
        rgb_model_path="models/rgb_person.onnx",
        rgb_conf_threshold=0.35,
        device="cpu",
        precision="fp32",
    )
    res0 = _FakeResult(
        boxes=_FakeBoxes(
            xyxy=np.array([[10.0, 20.0, 50.0, 80.0]], dtype=np.float32),
            conf=np.array([0.76], dtype=np.float32),
            cls=np.array([0], dtype=np.float32),
        )
    )
    res1 = _FakeResult(
        boxes=_FakeBoxes(
            xyxy=np.array(
                [
                    [5.0, 6.0, 25.0, 46.0],
                    [15.0, 16.0, 35.0, 56.0],
                ],
                dtype=np.float32,
            ),
            conf=np.array([0.65, 0.92], dtype=np.float32),
            cls=np.array([0, 0], dtype=np.float32),
        )
    )
    fake_backend = _FakeYoloBackend([res0, res1])
    detector = RgbRoiDetector(cfg, model_factory=lambda _p: fake_backend)

    crops = [
        np.zeros((100, 100, 3), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.uint8),
    ]
    roi_boxes = [(1000, 500, 1100, 600), (2000, 800, 2100, 900)]
    thermal_boxes: list[BBoxXYXY] = [
        (120.0, 100.0, 130.0, 114.0),
        (400.0, 200.0, 412.0, 216.0),
    ]

    # 1) Global 4K RGB coordinate remapping.
    global_dets = detector.detect_rois(crops, roi_boxes, frame_id=3)
    assert len(global_dets) == 3
    assert global_dets[0].bbox_xyxy == (1010.0, 520.0, 1050.0, 580.0)
    assert global_dets[1].bbox_xyxy == (2005.0, 806.0, 2025.0, 846.0)
    assert global_dets[2].bbox_xyxy == (2015.0, 816.0, 2035.0, 856.0)
    assert all(d.source is DetectionSource.RGB for d in global_dets)

    # 2) Anchored to originating thermal candidate bboxes (highest confidence per ROI).
    anchored_dets = detector.detect_rois(
        crops,
        roi_boxes,
        thermal_candidates_xyxy=thermal_boxes,
        frame_id=4,
    )
    assert len(anchored_dets) == 2
    assert anchored_dets[0].bbox_xyxy == thermal_boxes[0]
    assert anchored_dets[0].confidence == pytest.approx(0.76, abs=1e-5)
    assert anchored_dets[1].bbox_xyxy == thermal_boxes[1]
    assert anchored_dets[1].confidence == pytest.approx(0.92, abs=1e-5)
    assert all(d.source is DetectionSource.RGB for d in anchored_dets)


def test_yolo_detectors_reject_unsupported_model_suffix() -> None:
    bad_cfg = DetectionConfig(thermal_model_path="models/weights.txt")
    with pytest.raises(ValueError, match="Unsupported YOLO model format"):
        ThermalYoloDetector(bad_cfg)


def test_stage3_with_rgb_roi_detector_batch_and_lifecycle() -> None:
    cfg = DetectionConfig(
        rgb_model_path="models/rgb_person.pt",
        rgb_conf_threshold=0.35,
        rgb_roi_trigger_max_height_px=22,
        rgb_periodic_check_sec=10.0,
    )
    small_a = Detection((100.0, 100.0, 108.0, 114.0), 0.65, DetectionSource.THERMAL)
    small_b = Detection((250.0, 180.0, 259.0, 196.0), 0.70, DetectionSource.THERMAL)
    thermal_det = MockDetector(
        source=DetectionSource.THERMAL,
        scripted_detections={1: [small_a, small_b]},
    )

    res_a = _FakeResult(
        boxes=_FakeBoxes(
            xyxy=np.array([[10.0, 12.0, 40.0, 62.0]], dtype=np.float32),
            conf=np.array([0.88], dtype=np.float32),
            cls=np.array([0], dtype=np.float32),
        )
    )
    res_b = _FakeResult(
        boxes=_FakeBoxes(
            xyxy=np.array([[5.0, 8.0, 35.0, 58.0]], dtype=np.float32),
            conf=np.array([0.93], dtype=np.float32),
            cls=np.array([0], dtype=np.float32),
        )
    )
    fake_backend = _FakeYoloBackend([res_a, res_b])
    rgb_det = RgbRoiDetector(cfg, model_factory=lambda _p: fake_backend)
    cropper = StubRoiCropper()

    with Stage3Detector(
        cfg,
        thermal_det,
        rgb_det,
        cropper,
        anchor_roi_to_thermal=False,
    ) as service:
        assert thermal_det.warmed_up is True
        assert rgb_det.is_loaded is True
        batch = service.process(_make_preprocess_output(frame_id=1, mono_ts=0.0))

    assert thermal_det.closed is True
    assert rgb_det.is_loaded is False
    assert len(cropper.calls) == 2
    # Warmup call + 1 batched predict call with 2 crops.
    assert len(fake_backend.calls) == 2
    assert isinstance(fake_backend.calls[1][0], list)
    assert len(fake_backend.calls[1][0]) == 2

    thermal_out = [d for d in batch.detections if d.source is DetectionSource.THERMAL]
    rgb_out = [d for d in batch.detections if d.source is DetectionSource.RGB]
    assert thermal_out == [small_a, small_b]
    assert len(rgb_out) == 2
    # Remapped with StubRoiCropper offset (40, 30, 120, 110).
    assert rgb_out[0].bbox_xyxy == (50.0, 42.0, 80.0, 92.0)
    assert rgb_out[1].bbox_xyxy == (45.0, 38.0, 75.0, 88.0)
