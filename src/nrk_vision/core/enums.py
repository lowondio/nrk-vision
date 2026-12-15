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
