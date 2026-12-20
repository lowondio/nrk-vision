"""Stage 3: Thermal and 3-mode auxiliary 4K RGB detection with NMS/WBF tile fusion."""

from nrk_vision.stage3_detection.base import (
    BaseDetector,
    RgbTileProtocol,
    RgbTilerProtocol,
    RgbZoneClassifierProtocol,
    RoiCropperProtocol,
)
from nrk_vision.stage3_detection.detector_service import Stage3Detector
from nrk_vision.stage3_detection.mock_detector import MockDetector
from nrk_vision.stage3_detection.tile_fusion import (
    compute_iou,
    crop_4k_native_window,
    fuse_boxes_nms,
    fuse_boxes_wbf,
    map_window_detection_to_4k,
    merge_tile_detections,
)
from nrk_vision.stage3_detection.yolo_rgb import RgbRoiDetector
from nrk_vision.stage3_detection.yolo_thermal import ThermalYoloDetector

__all__ = [
    "BaseDetector",
    "MockDetector",
    "RgbRoiDetector",
    "RgbTileProtocol",
    "RgbTilerProtocol",
    "RgbZoneClassifierProtocol",
    "RoiCropperProtocol",
    "Stage3Detector",
    "ThermalYoloDetector",
    "compute_iou",
    "crop_4k_native_window",
    "fuse_boxes_nms",
    "fuse_boxes_wbf",
    "map_window_detection_to_4k",
    "merge_tile_detections",
]
