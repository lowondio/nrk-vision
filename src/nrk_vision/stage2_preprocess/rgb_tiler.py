"""Modular 4K RGB tiling strategies and native square ROI window extraction for Stage 2."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from nrk_vision.core.config import RgbPipelineConfig
from nrk_vision.core.contracts import BBoxXYXY, FrameArray
from nrk_vision.core.enums import TilingMode


@dataclass(frozen=True, slots=True)
class RgbTile:
    """Single tile or native ROI crop with exact affine mapping back to full 4K RGB space."""

    image: FrameArray
    src_box_xyxy: BBoxXYXY
    scale_x: float
    scale_y: float
    tile_index: int = 0

    def map_box_to_rgb(
        self,
        local_bbox_xyxy: BBoxXYXY,
        *,
        clip_shape: tuple[int, int] | None = None,
    ) -> BBoxXYXY:
        """Map a bounding box from tile pixel coordinates back to full RGB frame coordinates."""
        lx1, ly1, lx2, ly2 = local_bbox_xyxy
        sx1, sy1, _, _ = self.src_box_xyxy
        inv_sx = 1.0 / max(self.scale_x, 1e-9)
        inv_sy = 1.0 / max(self.scale_y, 1e-9)

        gx1 = sx1 + lx1 * inv_sx
        gy1 = sy1 + ly1 * inv_sy
        gx2 = sx1 + lx2 * inv_sx
        gy2 = sy1 + ly2 * inv_sy

        if clip_shape is not None:
            rgb_h, rgb_w = clip_shape
            gx1 = max(0.0, min(float(rgb_w), gx1))
            gy1 = max(0.0, min(float(rgb_h), gy1))
            gx2 = max(0.0, min(float(rgb_w), gx2))
            gy2 = max(0.0, min(float(rgb_h), gy2))

        return (gx1, gy1, gx2, gy2)


@runtime_checkable
class RgbTilerProtocol(Protocol):
    """Configurable full-frame RGB tiling interface for Stage 3 Modes 2 and 3."""

    def tile(self, rgb_frame: FrameArray) -> list[RgbTile]:
        """Split a full RGB frame into tiles ready for inference."""
        ...


def crop_native_square_window(
    rgb_frame: FrameArray,
    target_box_xyxy: BBoxXYXY,
    *,
    window_size: int = 640,
    padding_ratio: float = 0.0,
) -> RgbTile | None:
    """Extract a native square window around ``target_box_xyxy`` without upscaling small targets.

    Downscales to ``(window_size, window_size)`` ONLY when the padded target box exceeds
    ``window_size``; otherwise preserves native 1:1 4K pixel resolution.
    """
    if rgb_frame.size == 0 or rgb_frame.ndim < 2:
        return None
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}.")

    rgb_h, rgb_w = rgb_frame.shape[:2]
    x1, y1, x2, y2 = target_box_xyxy
    if x2 <= x1 or y2 <= y1:
        return None

    bw = x2 - x1
    bh = y2 - y1
    half_pad_x = 0.5 * bw * max(0.0, padding_ratio)
    half_pad_y = 0.5 * bh * max(0.0, padding_ratio)
    px1 = x1 - half_pad_x
    py1 = y1 - half_pad_y
    px2 = x2 + half_pad_x
    py2 = y2 + half_pad_y

    padded_w = px2 - px1
    padded_h = py2 - py1
    cx = 0.5 * (px1 + px2)
    cy = 0.5 * (py1 + py2)

    desired_side = max(int(window_size), int(math.ceil(max(padded_w, padded_h))))
    max_square = min(rgb_w, rgb_h)
    side = min(desired_side, max_square)
    if side < 1:
        return None

    half_side = side * 0.5
    wx1 = int(round(cx - half_side))
    wy1 = int(round(cy - half_side))

    wx1 = max(0, min(rgb_w - side, wx1))
    wy1 = max(0, min(rgb_h - side, wy1))
    wx2 = wx1 + side
    wy2 = wy1 + side

    crop = rgb_frame[wy1:wy2, wx1:wx2]
    crop_h, crop_w = crop.shape[:2]
    if crop_w <= 0 or crop_h <= 0:
        return None

    # Strictly no upscaling of small targets; downscale only if crop exceeds window_size.
    if crop_w > window_size or crop_h > window_size:
        resized = cv2.resize(crop, (window_size, window_size), interpolation=cv2.INTER_AREA)
        scale_x = float(window_size) / float(crop_w)
        scale_y = float(window_size) / float(crop_h)
        image = np.ascontiguousarray(resized)
    else:
        scale_x = 1.0
        scale_y = 1.0
        image = np.ascontiguousarray(crop.copy())

    return RgbTile(
        image=image,
        src_box_xyxy=(float(wx1), float(wy1), float(wx2), float(wy2)),
        scale_x=scale_x,
        scale_y=scale_y,
        tile_index=0,
    )


def _grid_axis_slices(length: int, count: int, overlap: int) -> list[tuple[int, int]]:
    """Compute ``count`` overlapping intervals covering [0, length] uniformly."""
    if count <= 1 or length <= 1:
        return [(0, length)]

    eff_overlap = max(0, min(overlap, length // max(count, 2)))
    span = int(math.ceil((length + eff_overlap * (count - 1)) / float(count)))
    span = max(1, min(length, span))

    if count == 2:
        return [(0, span), (max(0, length - span), length)]

    step = (length - span) / float(count - 1) if length > span else 0.0
    slices: list[tuple[int, int]] = []
    for idx in range(count):
        start = int(round(idx * step))
        end = min(length, start + span)
        start = max(0, end - span)
        slices.append((start, end))
    return slices


class ModularRgbTiler(RgbTilerProtocol):
    """Config-driven 4K RGB tiler supporting 2_tiles_640, grid_4, grid_8, and native_zoom."""

    def __init__(self, config: RgbPipelineConfig | None = None) -> None:
        self._config = config or RgbPipelineConfig()

    @property
    def config(self) -> RgbPipelineConfig:
        """Bound RgbPipelineConfig."""
        return self._config

    @property
    def tiling_mode(self) -> TilingMode:
        """Configured tiling strategy."""
        return self._config.tiling_mode

    def tile(self, rgb_frame: FrameArray) -> list[RgbTile]:
        """Partition ``rgb_frame`` according to ``config.tiling_mode``."""
        if rgb_frame.size == 0 or rgb_frame.ndim < 2:
            return []

        mode = self._config.tiling_mode
        if mode == TilingMode.TWO_TILES_640:
            return self._tile_two_squares(rgb_frame)
        if mode == TilingMode.GRID_4:
            return self._tile_grid(rgb_frame, cols=2, rows=2)
        if mode == TilingMode.GRID_8:
            return self._tile_grid(rgb_frame, cols=4, rows=2)
        if mode == TilingMode.NATIVE_ZOOM:
            return self._tile_native_grid(rgb_frame)
        raise ValueError(f"Unsupported tiling_mode: {mode!r}")

    def _tile_two_squares(self, rgb_frame: FrameArray) -> list[RgbTile]:
        """Default PRD strategy: resize shorter side to tile_size_px, slice 2 overlapping tiles.

        For 3840x2160 with tile_size_px=640: resizes to 1138x640 (no letterbox) and slices
        left [0:640] and right [498:1138] square tiles with natural ~142 px center overlap.
        """
        orig_h, orig_w = rgb_frame.shape[:2]
        tile_sz = self._config.tile_size_px
        short_side = min(orig_h, orig_w)

        if short_side > tile_sz:
            scale = float(tile_sz) / float(short_side)
            resized_w = max(1, int(round(orig_w * scale)))
            resized_h = max(1, int(round(orig_h * scale)))
            resized = cv2.resize(rgb_frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
        else:
            resized = rgb_frame
            resized_h, resized_w = orig_h, orig_w

        eff_scale_x = float(resized_w) / float(orig_w)
        eff_scale_y = float(resized_h) / float(orig_h)

        # Landscape (standard 16:9 4K -> 1138x640): two horizontal square tiles.
        if resized_w > resized_h and resized_w > tile_sz:
            tile_w = min(tile_sz, resized_w)
            tile_h = min(tile_sz, resized_h)
            x_intervals = [(0, tile_w), (resized_w - tile_w, resized_w)]
            tiles: list[RgbTile] = []
            for idx, (rx1, rx2) in enumerate(x_intervals):
                crop = np.ascontiguousarray(resized[0:tile_h, rx1:rx2].copy())
                src_box = (
                    float(rx1) / eff_scale_x,
                    0.0,
                    float(rx2) / eff_scale_x,
                    float(tile_h) / eff_scale_y,
                )
                tiles.append(
                    RgbTile(
                        image=crop,
                        src_box_xyxy=src_box,
                        scale_x=eff_scale_x,
                        scale_y=eff_scale_y,
                        tile_index=idx,
                    )
                )
            return tiles

        # Portrait fallback if height dominates.
        if resized_h > resized_w and resized_h > tile_sz:
            tile_w = min(tile_sz, resized_w)
            tile_h = min(tile_sz, resized_h)
            y_intervals = [(0, tile_h), (resized_h - tile_h, resized_h)]
            tiles = []
            for idx, (ry1, ry2) in enumerate(y_intervals):
                crop = np.ascontiguousarray(resized[ry1:ry2, 0:tile_w].copy())
                src_box = (
                    0.0,
                    float(ry1) / eff_scale_y,
                    float(tile_w) / eff_scale_x,
                    float(ry2) / eff_scale_y,
                )
                tiles.append(
                    RgbTile(
                        image=crop,
                        src_box_xyxy=src_box,
                        scale_x=eff_scale_x,
                        scale_y=eff_scale_y,
                        tile_index=idx,
                    )
                )
            return tiles

        # Small or square frame fits in a single tile without letterbox.
        return [
            RgbTile(
                image=np.ascontiguousarray(resized.copy()),
                src_box_xyxy=(0.0, 0.0, float(orig_w), float(orig_h)),
                scale_x=eff_scale_x,
                scale_y=eff_scale_y,
                tile_index=0,
            )
        ]

    def _tile_grid(self, rgb_frame: FrameArray, *, cols: int, rows: int) -> list[RgbTile]:
        """Slice full RGB frame into a ``cols x rows`` overlapping grid."""
        orig_h, orig_w = rgb_frame.shape[:2]
        tile_sz = self._config.tile_size_px
        overlap_ratio = float(self._config.tile_overlap_px) / float(max(1, tile_sz))

        overlap_x = int(round((orig_w / float(cols)) * overlap_ratio))
        overlap_y = int(round((orig_h / float(rows)) * overlap_ratio))
        x_slices = _grid_axis_slices(orig_w, cols, overlap_x)
        y_slices = _grid_axis_slices(orig_h, rows, overlap_y)

        tiles: list[RgbTile] = []
        idx = 0
        for sy1, sy2 in y_slices:
            for sx1, sx2 in x_slices:
                crop = rgb_frame[sy1:sy2, sx1:sx2]
                ch, cw = crop.shape[:2]
                if cw <= 0 or ch <= 0:
                    continue
                if cw > tile_sz or ch > tile_sz:
                    out_w = min(tile_sz, cw)
                    out_h = min(tile_sz, ch)
                    resized = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
                    img = np.ascontiguousarray(resized)
                    sx = float(out_w) / float(cw)
                    sy = float(out_h) / float(ch)
                else:
                    img = np.ascontiguousarray(crop.copy())
                    sx = 1.0
                    sy = 1.0
                tiles.append(
                    RgbTile(
                        image=img,
                        src_box_xyxy=(float(sx1), float(sy1), float(sx2), float(sy2)),
                        scale_x=sx,
                        scale_y=sy,
                        tile_index=idx,
                    )
                )
                idx += 1
        return tiles

    def _tile_native_grid(self, rgb_frame: FrameArray) -> list[RgbTile]:
        """Slice native-resolution ``tile_size_px`` windows with configured overlap."""
        orig_h, orig_w = rgb_frame.shape[:2]
        tile_sz = self._config.tile_size_px
        step = max(1, tile_sz - self._config.tile_overlap_px)

        xs = list(range(0, max(1, orig_w - tile_sz + 1), step))
        if not xs or xs[-1] + tile_sz < orig_w:
            xs.append(max(0, orig_w - tile_sz))
        ys = list(range(0, max(1, orig_h - tile_sz + 1), step))
        if not ys or ys[-1] + tile_sz < orig_h:
            ys.append(max(0, orig_h - tile_sz))

        # Deduplicate preserving order.
        xs = list(dict.fromkeys(xs))
        ys = list(dict.fromkeys(ys))

        tiles: list[RgbTile] = []
        idx = 0
        for sy1 in ys:
            sy2 = min(orig_h, sy1 + tile_sz)
            for sx1 in xs:
                sx2 = min(orig_w, sx1 + tile_sz)
                crop = np.ascontiguousarray(rgb_frame[sy1:sy2, sx1:sx2].copy())
                tiles.append(
                    RgbTile(
                        image=crop,
                        src_box_xyxy=(float(sx1), float(sy1), float(sx2), float(sy2)),
                        scale_x=1.0,
                        scale_y=1.0,
                        tile_index=idx,
                    )
                )
                idx += 1
        return tiles
