"""Frozen inter-stage data contracts for NRK Thermal Vision."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nrk_vision.core.enums import (
    AlertLevel,
    CoordSpace,
    DaylightPhase,
    DetectionSource,
    DetectionZone,
    DistanceSector,
    SensorStatus,
    TrackState,
    WeatherMode,
)

BBoxXYXY = tuple[float, float, float, float]
FrameArray = NDArray[np.uint8]
TensorArray = NDArray[np.floating[Any]]
AnomalyMap = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class FramePacket:
    """Synchronized frame bundle emitted by Stage 1 capture sources."""

    frame_id: int
    mono_ts: float
    wall_ts: float
    thermal_frame: FrameArray
    rgb_frame: FrameArray | None = None
    sensor_status: SensorStatus = SensorStatus.OK
    metadata: dict[str, Any] = field(default_factory=dict)
    daylight_phase: DaylightPhase = DaylightPhase.DAY
    rgb_sleeping: bool = False


@dataclass(frozen=True, slots=True)
class PreprocessOutput:
    """Prepared inference tensor and scene context emitted by Stage 2."""

    frame_id: int
    mono_ts: float
    tensor_thermal: TensorArray | None
    motion_triggered: bool
    weather_mode: WeatherMode
    bg_anomaly_map: AnomalyMap | None = None
    rgb_frame: FrameArray | None = None
    roi_projector_ready: bool = False
    original_ref_id: int | None = None
    daylight_phase: DaylightPhase = DaylightPhase.DAY
    rgb_sleeping: bool = False
    fire_detected: bool = False
    candidate_boxes_xyxy: tuple[BBoxXYXY, ...] = ()


@dataclass(frozen=True, slots=True)
class Detection:
    """Single candidate bounding box emitted by Stage 3."""

    bbox_xyxy: BBoxXYXY
    confidence: float
    source: DetectionSource
    class_name: str = "person"
    zone: DetectionZone = DetectionZone.CENTER
    coord_space: CoordSpace = CoordSpace.THERMAL


@dataclass(frozen=True, slots=True)
class DetectionBatch:
    """Per-frame batch of detections forwarded from Stage 3 to Stage 4."""

    frame_id: int
    mono_ts: float
    detections: tuple[Detection, ...]
    weather_mode: WeatherMode
    sensor_status: SensorStatus = SensorStatus.OK
    rgb_ran: bool = False
    rgb_flank_ran: bool = False
    daylight_phase: DaylightPhase = DaylightPhase.DAY
    rgb_sleeping: bool = False


@dataclass(frozen=True, slots=True)
class TrackFeedback:
    """Feedback from Stage 4 to Stage 2 (MOG2 freeze) and Stage 3 (Mode 1 candidates)."""

    frame_id: int
    active_boxes_xyxy: tuple[BBoxXYXY, ...]
    candidate_boxes_xyxy: tuple[BBoxXYXY, ...] = ()


@dataclass(frozen=True, slots=True)
class TrackEvent:
    """Verified or candidate target state emitted by Stage 4."""

    track_id: int
    state: TrackState
    bbox_xyxy: BBoxXYXY
    integral_score: float
    source: DetectionSource
    azimuth_deg: float
    distance_sector: DistanceSector
    duration_sec: float
    group_size: int = 1
    flags: tuple[str, ...] = ()
    zone: DetectionZone = DetectionZone.CENTER
    coord_space: CoordSpace = CoordSpace.THERMAL


@dataclass(frozen=True, slots=True)
class AlertPacket:
    """Prioritized operator alert / archive record emitted by Stage 5."""

    event_id: str
    level: AlertLevel
    track_events: tuple[TrackEvent, ...]
    mono_ts: float
    wall_ts: float
    crop_image: FrameArray | None = None
    clip_path: str | None = None
    weather_flags: tuple[str, ...] = ()
