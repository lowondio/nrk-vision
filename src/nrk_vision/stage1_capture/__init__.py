"""Stage 1: Sensor capture abstractions and offline replay source."""

from nrk_vision.stage1_capture.base import BaseFrameSource
from nrk_vision.stage1_capture.replay_source import ReplayFrameSource

__all__ = ["BaseFrameSource", "ReplayFrameSource"]
