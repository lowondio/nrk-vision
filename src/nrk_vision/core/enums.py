"""Core enumerations shared across all NRK Thermal Vision pipeline stages."""

from __future__ import annotations

from enum import Enum


class SensorStatus(str, Enum):
    """Health and operational state of the capture sensors."""

    OK = "OK"
    NUC_FREEZE = "NUC_FREEZE"
    DEGRADED = "DEGRADED"
    STREAM_FROZEN = "STREAM_FROZEN"


class WeatherMode(str, Enum):
    """Automatically classified environmental / optics operating mode."""

    NORMAL = "NORMAL"
    LOW_VISIBILITY = "LOW_VISIBILITY"
    PRECIPITATION = "PRECIPITATION"
    HIGH_WIND = "HIGH_WIND"
    HEAT = "HEAT"
    DIRTY_LENS = "DIRTY_LENS"


class TrackState(str, Enum):
    """Lifecycle state of a tracked target in Stage 4."""

    MONITORING = "MONITORING"
    CANDIDATE = "CANDIDATE"
    TRACKING = "TRACKING"
    LOST = "LOST"
    VERIFIED = "VERIFIED"


class AlertLevel(str, Enum):
    """Event severity level assigned by Stage 5 decision engine."""

    L0_LOG = "L0_LOG"
    L1_SILENT = "L1_SILENT"
    L2_ALERT = "L2_ALERT"
    L3_URGENT = "L3_URGENT"


class DistanceSector(str, Enum):
    """Estimated target distance band derived from thermal geometry."""

    CLOSE = "CLOSE"
    MEDIUM = "MEDIUM"
    FAR = "FAR"


class DetectionSource(str, Enum):
    """Optical channel(s) that produced or confirmed a detection/track."""

    THERMAL = "THERMAL"
    RGB = "RGB"
    FUSED = "FUSED"


class DaylightPhase(str, Enum):
    """Illumination phase determined by the Stage 1 RTC/GPS daylight controller."""

    DAY = "DAY"
    TWILIGHT = "TWILIGHT"
    NIGHT = "NIGHT"


class DetectionZone(str, Enum):
    """Field-of-view zone classifying a detection/track relative to thermal overlap."""

    CENTER = "CENTER"
    FLANK = "FLANK"


class CoordSpace(str, Enum):
    """Pixel coordinate frame of a bounding box."""

    THERMAL = "THERMAL"
    RGB_4K = "RGB_4K"


class TilingMode(str, Enum):
    """Configurable full-frame 4K RGB tiling strategy."""

    TWO_TILES_640 = "2_tiles_640"
    GRID_4 = "grid_4"
    GRID_8 = "grid_8"
    NATIVE_ZOOM = "native_zoom"


class TileMergeMethod(str, Enum):
    """Duplicate suppression algorithm for overlapping RGB tile detections."""

    NMS = "nms"
    WBF = "wbf"
