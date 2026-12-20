"""Stage 2: Preprocessing, weather mode classification, and energy-saving gate."""

from nrk_vision.stage2_preprocess.agc_stabilizer import AGCStabilizer, AGCStabilizeResult
from nrk_vision.stage2_preprocess.geometry import (
    CameraCalibration,
    GeometryProjector,
    ROIProjectionResult,
)
from nrk_vision.stage2_preprocess.motion_gate import MotionGate, MotionGateResult
from nrk_vision.stage2_preprocess.params import Stage2Params
from nrk_vision.stage2_preprocess.processor import Stage2Preprocessor
from nrk_vision.stage2_preprocess.rgb_tiler import (
    ModularRgbTiler,
    RgbTile,
    RgbTilerProtocol,
    crop_native_square_window,
)
from nrk_vision.stage2_preprocess.ring_buffer import BufferedFrameRecord, OriginalRingBuffer
from nrk_vision.stage2_preprocess.weather import WeatherClassifier, WeatherMetrics

__all__ = [
    "AGCStabilizeResult",
    "AGCStabilizer",
    "BufferedFrameRecord",
    "CameraCalibration",
    "GeometryProjector",
    "ModularRgbTiler",
    "MotionGate",
    "MotionGateResult",
    "OriginalRingBuffer",
    "ROIProjectionResult",
    "RgbTile",
    "RgbTilerProtocol",
    "Stage2Params",
    "Stage2Preprocessor",
    "WeatherClassifier",
    "WeatherMetrics",
    "crop_native_square_window",
]
