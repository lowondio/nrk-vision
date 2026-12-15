"""Stage 3: Thermal and auxiliary 4K RGB ROI detection."""

from nrk_vision.stage3_detection.base import BaseDetector, RoiCropperProtocol
from nrk_vision.stage3_detection.detector_service import Stage3Detector
from nrk_vision.stage3_detection.mock_detector import MockDetector
from nrk_vision.stage3_detection.yolo_rgb import RgbRoiDetector
from nrk_vision.stage3_detection.yolo_thermal import ThermalYoloDetector

__all__ = [
    "BaseDetector",
    "MockDetector",
    "RgbRoiDetector",
    "RoiCropperProtocol",
    "Stage3Detector",
    "ThermalYoloDetector",
]
