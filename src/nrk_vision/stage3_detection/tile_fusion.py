"""Tile overlap fusion (NMS / WBF) and native 4K burst window helpers for Stage 3."""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np

from nrk_vision.core.contracts import BBoxXYXY, Detection, FrameArray
from nrk_vision.core.enums import CoordSpace, DetectionSource, DetectionZone, TileMergeMethod


def compute_iou(box_a: BBoxXYXY, box_b: BBoxXYXY) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) bounding boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def fuse_boxes_nms(
    detections: Sequence[Detection],
    iou_threshold: float = 0.50,
) -> list[Detection]:
    """Suppress duplicate overlapping detections across RGB tiles via greedy NMS."""
    if len(detections) <= 1:
        return list(detections)

    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    for candidate in ordered:
        if all(
            compute_iou(candidate.bbox_xyxy, existing.bbox_xyxy) < iou_threshold
            for existing in kept
        ):
            kept.append(candidate)
    return kept


def fuse_boxes_wbf(
    detections: Sequence[Detection],
    iou_threshold: float = 0.50,
) -> list[Detection]:
    """Fuse overlapping detections across RGB tiles via Weighted Boxes Fusion (WBF).

    Coordinates are confidence-weighted averages within each overlapping cluster;
    cluster confidence is the arithmetic mean of member confidences so single-tile
    detections outside overlap regions are not artificially penalized.
    """
    if len(detections) <= 1:
        return list(detections)

    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    clusters: list[list[Detection]] = []
    cluster_boxes: list[BBoxXYXY] = []

    for det in ordered:
        best_idx = -1
        best_iou = -1.0
        for idx, fused_box in enumerate(cluster_boxes):
            iou = compute_iou(det.bbox_xyxy, fused_box)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx < 0:
            clusters.append([det])
            cluster_boxes.append(det.bbox_xyxy)
        else:
            members = clusters[best_idx]
            members.append(det)
            w_sum = sum(max(m.confidence, 1e-6) for m in members)
            wx1 = sum(max(m.confidence, 1e-6) * m.bbox_xyxy[0] for m in members) / w_sum
            wy1 = sum(max(m.confidence, 1e-6) * m.bbox_xyxy[1] for m in members) / w_sum
            wx2 = sum(max(m.confidence, 1e-6) * m.bbox_xyxy[2] for m in members) / w_sum
            wy2 = sum(max(m.confidence, 1e-6) * m.bbox_xyxy[3] for m in members) / w_sum
            cluster_boxes[best_idx] = (wx1, wy1, wx2, wy2)

    fused: list[Detection] = []
    for members, fused_box in zip(clusters, cluster_boxes, strict=True):
        lead = members[0]
        mean_conf = min(1.0, sum(m.confidence for m in members) / float(len(members)))
        zone = (
            DetectionZone.CENTER
            if any(m.zone == DetectionZone.CENTER for m in members)
            else lead.zone
        )
        fused.append(
            Detection(
                bbox_xyxy=fused_box,
                confidence=mean_conf,
                source=lead.source,
                class_name=lead.class_name,
                zone=zone,
                coord_space=lead.coord_space,
            )
        )

    fused.sort(key=lambda d: d.confidence, reverse=True)
    return fused


def merge_tile_detections(
    detections: Sequence[Detection],
    *,
    method: TileMergeMethod = TileMergeMethod.NMS,
    iou_threshold: float = 0.50,
) -> list[Detection]:
    """Merge duplicate detections in tile overlap regions using NMS or WBF."""
    if method == TileMergeMethod.WBF:
        return fuse_boxes_wbf(detections, iou_threshold=iou_threshold)
    return fuse_boxes_nms(detections, iou_threshold=iou_threshold)


def crop_4k_native_window(
    rgb_frame: FrameArray,
    target_box_xyxy: BBoxXYXY,
    *,
    window_size: int = 640,
    padding_ratio: float = 0.35,
) -> tuple[FrameArray, BBoxXYXY, float, float] | None:
    """Cut a native square 4K ROI window for Mode 3 bursts without upscaling small targets.

    Returns ``(crop_image, src_box_xyxy, scale_x, scale_y)`` or ``None`` if invalid.
    """
    if rgb_frame.size == 0 or rgb_frame.ndim < 2:
        return None
    rgb_h, rgb_w = rgb_frame.shape[:2]
    x1, y1, x2, y2 = target_box_xyxy
    if x2 <= x1 or y2 <= y1:
        return None

    bw = x2 - x1
    bh = y2 - y1
    pad_x = 0.5 * bw * max(0.0, padding_ratio)
    pad_y = 0.5 * bh * max(0.0, padding_ratio)
    pw = bw + 2.0 * pad_x
    ph = bh + 2.0 * pad_y
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    desired_side = max(int(window_size), int(math.ceil(max(pw, ph))))
    side = min(desired_side, min(rgb_w, rgb_h))
    if side < 1:
        return None

    wx1 = max(0, min(rgb_w - side, int(round(cx - 0.5 * side))))
    wy1 = max(0, min(rgb_h - side, int(round(cy - 0.5 * side))))
    wx2 = wx1 + side
    wy2 = wy1 + side

    crop = rgb_frame[wy1:wy2, wx1:wx2]
    ch, cw = crop.shape[:2]
    if cw <= 0 or ch <= 0:
        return None

    if cw > window_size or ch > window_size:
        resized = cv2.resize(crop, (window_size, window_size), interpolation=cv2.INTER_AREA)
        return (
            np.ascontiguousarray(resized),
            (float(wx1), float(wy1), float(wx2), float(wy2)),
            float(window_size) / float(cw),
            float(window_size) / float(ch),
        )

    return (
        np.ascontiguousarray(crop.copy()),
        (float(wx1), float(wy1), float(wx2), float(wy2)),
        1.0,
        1.0,
    )


def map_window_detection_to_4k(
    det: Detection,
    *,
    src_box_xyxy: BBoxXYXY,
    scale_x: float,
    scale_y: float,
    rgb_shape: tuple[int, int],
    zone: DetectionZone = DetectionZone.CENTER,
) -> Detection:
    """Remap a local native-window detection back into full 4K RGB pixel coordinates."""
    rgb_h, rgb_w = rgb_shape
    inv_sx = 1.0 / max(scale_x, 1e-9)
    inv_sy = 1.0 / max(scale_y, 1e-9)
    sx1, sy1, _, _ = src_box_xyxy
    lx1, ly1, lx2, ly2 = det.bbox_xyxy

    gx1 = max(0.0, min(float(rgb_w), sx1 + lx1 * inv_sx))
    gy1 = max(0.0, min(float(rgb_h), sy1 + ly1 * inv_sy))
    gx2 = max(0.0, min(float(rgb_w), sx1 + lx2 * inv_sx))
    gy2 = max(0.0, min(float(rgb_h), sy1 + ly2 * inv_sy))

    return Detection(
        bbox_xyxy=(gx1, gy1, gx2, gy2),
        confidence=det.confidence,
        source=DetectionSource.RGB,
        class_name=det.class_name,
        zone=zone,
        coord_space=CoordSpace.RGB_4K,
    )
