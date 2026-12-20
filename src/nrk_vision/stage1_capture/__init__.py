"""Stage 1: Sensor capture abstractions, daylight RGB controller, and offline replay source."""

from nrk_vision.stage1_capture.base import BaseFrameSource
from nrk_vision.stage1_capture.daylight import (
    DaylightController,
    DaylightDecision,
    IlluminationHookProtocol,
    compute_solar_elevation_deg,
)
from nrk_vision.stage1_capture.replay_source import ReplayFrameSource

__all__ = [
    "BaseFrameSource",
    "DaylightController",
    "DaylightDecision",
    "IlluminationHookProtocol",
    "ReplayFrameSource",
    "compute_solar_elevation_deg",
]
