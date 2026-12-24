"""Four-panel engineering DebugHUD rendered strictly on the main thread."""

from __future__ import annotations

import contextlib
import logging
import threading
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np

from nrk_vision.core.contracts import AlertPacket, FrameArray
from nrk_vision.core.enums import (
    AlertLevel,
    CoordSpace,
    DetectionZone,
    SensorStatus,
    TrackState,
    WeatherMode,
)
from nrk_vision.pipeline.orchestrator import TelemetrySnapshot
from nrk_vision.stage5_decisions import OutboxStatus

logger = logging.getLogger(__name__)

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_BG_COLOR = (20, 22, 26)
_HEADER_BG = (32, 36, 44)
_BORDER_COLOR = (70, 76, 88)
_TEXT_PRIMARY = (235, 238, 242)
_TEXT_MUTED = (160, 168, 180)

_TRACK_STATE_COLORS: dict[TrackState, tuple[int, int, int]] = {
    TrackState.VERIFIED: (60, 230, 90),
    TrackState.TRACKING: (0, 220, 255),
    TrackState.CANDIDATE: (0, 170, 255),
    TrackState.LOST: (90, 90, 255),
    TrackState.MONITORING: (160, 160, 160),
}

_ALERT_LEVEL_COLORS: dict[AlertLevel, tuple[int, int, int]] = {
    AlertLevel.L3_URGENT: (70, 70, 255),
    AlertLevel.L2_ALERT: (0, 180, 255),
    AlertLevel.L1_SILENT: (230, 210, 80),
    AlertLevel.L0_LOG: (170, 175, 185),
}

_GATE_BADGE_COLORS: dict[str, tuple[int, int, int]] = {
    "OPEN": (50, 190, 70),
    "TRACK_HOLD": (220, 175, 0),
    "WAKEUP": (0, 190, 240),
    "SKIPPED": (105, 112, 125),
    "NUC_FREEZE": (0, 120, 255),
    "RECORD_ONLY": (60, 60, 230),
}


def _to_bgr(image: FrameArray) -> FrameArray:
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return arr.copy()


def _fit_into_region(
    image_bgr: FrameArray,
    region_w: int,
    region_h: int,
) -> tuple[FrameArray, float, int, int]:
    """Letterbox-fit an image into (region_w, region_h) and return (canvas, scale, ox, oy)."""
    canvas = np.full((region_h, region_w, 3), _BG_COLOR, dtype=np.uint8)
    src_h, src_w = image_bgr.shape[:2]
    if src_h <= 0 or src_w <= 0 or region_w <= 0 or region_h <= 0:
        return canvas, 1.0, 0, 0

    scale = min(region_w / float(src_w), region_h / float(src_h))
    dst_w = max(1, min(region_w, int(round(src_w * scale))))
    dst_h = max(1, min(region_h, int(round(src_h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image_bgr, (dst_w, dst_h), interpolation=interp)

    ox = (region_w - dst_w) // 2
    oy = (region_h - dst_h) // 2
    canvas[oy : oy + dst_h, ox : ox + dst_w] = resized
    return canvas, scale, ox, oy


def _draw_header(panel: FrameArray, title: str, header_h: int = 26) -> None:
    w = panel.shape[1]
    cv2.rectangle(panel, (0, 0), (w, header_h), _HEADER_BG, thickness=-1)
    cv2.putText(
        panel,
        title,
        (8, header_h - 8),
        _FONT,
        0.48,
        _TEXT_PRIMARY,
        1,
        cv2.LINE_AA,
    )


def _draw_badge(
    panel: FrameArray,
    text: str,
    color: tuple[int, int, int],
    *,
    right_margin: int = 8,
    top_y: int = 4,
) -> None:
    (tw, th), _ = cv2.getTextSize(text, _FONT, 0.45, 1)
    pad_x = 7
    box_w = tw + 2 * pad_x
    box_h = th + 8
    x2 = panel.shape[1] - right_margin
    x1 = max(0, x2 - box_w)
    y1 = top_y
    y2 = y1 + box_h
    cv2.rectangle(panel, (x1, y1), (x2, y2), color, thickness=-1)
    cv2.putText(
        panel,
        text,
        (x1 + pad_x, y2 - 5),
        _FONT,
        0.45,
        (15, 15, 15),
        1,
        cv2.LINE_AA,
    )


class DebugHUD:
    """Renders a 4-panel 1280x720 (or scaled) engineering HUD with MP4 & headless support."""

    def __init__(
        self,
        *,
        width: int = 1280,
        height: int = 720,
        window_name: str = "NRK Thermal Vision - Debug HUD",
        headless: bool = False,
        save_video_path: str | Path | None = None,
        video_fps: float = 30.0,
    ) -> None:
        if width < 320 or height < 240:
            raise ValueError(f"DebugHUD dimensions must be >= 320x240, got {width}x{height}.")
        if video_fps <= 0.0:
            raise ValueError(f"video_fps must be > 0, got {video_fps}.")

        # Ensure even dimensions for 2x2 grid and H.264/MP4 video codecs.
        self._width = width - (width % 2)
        self._height = height - (height % 2)
        self._panel_w = self._width // 2
        self._panel_h = self._height // 2
        self._header_h = 26

        self._window_name = window_name
        self._headless = headless
        self._save_video_path = Path(save_video_path) if save_video_path is not None else None
        self._video_fps = video_fps

        self._writer: cv2.VideoWriter | None = None
        self._actual_video_path: Path | None = None
        self._window_opened = False
        self._frames_rendered = 0
        self._closed = False

    @property
    def size(self) -> tuple[int, int]:
        """Output HUD canvas dimensions as (width, height)."""
        return (self._width, self._height)

    @property
    def headless(self) -> bool:
        """Whether GUI window display via cv2.imshow is suppressed."""
        return self._headless

    @property
    def video_path(self) -> Path | None:
        """Path to the recorded HUD video file, if initialized."""
        return self._actual_video_path

    @property
    def frames_rendered(self) -> int:
        """Total number of HUD frames rendered."""
        return self._frames_rendered

    # ------------------------------------------------------------------
    # Panel renderers
    # ------------------------------------------------------------------

    def _render_thermal_panel(self, snapshot: TelemetrySnapshot) -> FrameArray:
        panel = np.full((self._panel_h, self._panel_w, 3), _BG_COLOR, dtype=np.uint8)
        body_h = self._panel_h - self._header_h

        if snapshot.thermal_frame is not None and snapshot.thermal_frame.size > 0:
            thermal_bgr = _to_bgr(snapshot.thermal_frame)
            fitted, scale, ox, oy = _fit_into_region(thermal_bgr, self._panel_w, body_h)

            # Raw Stage 3 detections in thermal space (thin cyan boxes).
            for det in snapshot.detections:
                if det.coord_space is not CoordSpace.THERMAL:
                    continue
                x1, y1, x2, y2 = det.bbox_xyxy
                px1 = int(round(ox + x1 * scale))
                py1 = int(round(oy + y1 * scale))
                px2 = int(round(ox + x2 * scale))
                py2 = int(round(oy + y2 * scale))
                cv2.rectangle(fitted, (px1, py1), (px2, py2), (210, 210, 70), 1)

            # Stage 4 thermal-space tracks with ID, state, score, azimuth, and distance sector.
            for track in snapshot.tracks:
                if track.coord_space is not CoordSpace.THERMAL:
                    continue
                x1, y1, x2, y2 = track.bbox_xyxy
                px1 = max(0, min(self._panel_w - 1, int(round(ox + x1 * scale))))
                py1 = max(0, min(body_h - 1, int(round(oy + y1 * scale))))
                px2 = max(0, min(self._panel_w - 1, int(round(ox + x2 * scale))))
                py2 = max(0, min(body_h - 1, int(round(oy + y2 * scale))))
                color = _TRACK_STATE_COLORS.get(track.state, (200, 200, 200))
                cv2.rectangle(fitted, (px1, py1), (px2, py2), color, 2)

                label = (
                    f"ID{track.track_id} {track.state.value[:4]} "
                    f"s={track.integral_score:.2f} "
                    f"az={track.azimuth_deg:+.1f}d {track.distance_sector.value}"
                )
                (tw, th), _ = cv2.getTextSize(label, _FONT, 0.38, 1)
                lbl_y = max(th + 4, py1 - 4)
                lbl_x2 = min(self._panel_w - 1, px1 + tw + 6)
                cv2.rectangle(
                    fitted,
                    (px1, lbl_y - th - 4),
                    (lbl_x2, lbl_y + 2),
                    (15, 18, 22),
                    thickness=-1,
                )
                cv2.putText(
                    fitted,
                    label,
                    (px1 + 3, lbl_y - 2),
                    _FONT,
                    0.38,
                    color,
                    1,
                    cv2.LINE_AA,
                )

            panel[self._header_h :, :] = fitted
        else:
            self._draw_centered_placeholder(panel, "NO THERMAL FRAME", subtext=None)

        title = (
            f"1. THERMAL | f={snapshot.frame_id} t={snapshot.mono_ts:.2f}s | "
            f"det={len(snapshot.detections)} trk={len(snapshot.tracks)}"
        )
        _draw_header(panel, title, self._header_h)
        return panel

    def _render_mog2_panel(self, snapshot: TelemetrySnapshot) -> FrameArray:
        panel = np.full((self._panel_h, self._panel_w, 3), _BG_COLOR, dtype=np.uint8)
        body_h = self._panel_h - self._header_h

        if snapshot.mog2_mask is not None and snapshot.mog2_mask.size > 0:
            mask_u8 = np.asarray(snapshot.mog2_mask, dtype=np.uint8)
            mask_bgr = np.zeros((mask_u8.shape[0], mask_u8.shape[1], 3), dtype=np.uint8)
            fg = mask_u8 > 0
            mask_bgr[fg] = (110, 240, 140)
            fitted, scale, ox, oy = _fit_into_region(mask_bgr, self._panel_w, body_h)

            if snapshot.freeze_boxes:
                overlay = fitted.copy()
                dilate = float(snapshot.freeze_dilate_px)
                for x1, y1, x2, y2 in snapshot.freeze_boxes:
                    px1 = max(0, min(self._panel_w - 1, int(round(ox + (x1 - dilate) * scale))))
                    py1 = max(0, min(body_h - 1, int(round(oy + (y1 - dilate) * scale))))
                    px2 = max(0, min(self._panel_w - 1, int(round(ox + (x2 + dilate) * scale))))
                    py2 = max(0, min(body_h - 1, int(round(oy + (y2 + dilate) * scale))))
                    if px2 > px1 and py2 > py1:
                        cv2.rectangle(overlay, (px1, py1), (px2, py2), (255, 160, 40), -1)
                        cv2.rectangle(fitted, (px1, py1), (px2, py2), (255, 200, 60), 2)
                        cv2.putText(
                            fitted,
                            "FREEZE",
                            (px1 + 2, max(12, py1 - 3)),
                            _FONT,
                            0.36,
                            (255, 210, 90),
                            1,
                            cv2.LINE_AA,
                        )
                cv2.addWeighted(overlay, 0.30, fitted, 0.70, 0.0, dst=fitted)

            panel[self._header_h :, :] = fitted
        else:
            reason = (
                "BYPASSED (NUC_FREEZE)"
                if snapshot.gate_status == "NUC_FREEZE"
                else "MOG2 MASK UNAVAILABLE"
            )
            self._draw_centered_placeholder(panel, reason, subtext=None)

        title = f"2. MOG2 & FREEZE | zones={len(snapshot.freeze_boxes)}"
        _draw_header(panel, title, self._header_h)
        badge_color = _GATE_BADGE_COLORS.get(snapshot.gate_status, (140, 140, 140))
        _draw_badge(panel, snapshot.gate_status, badge_color)
        return panel

    def _render_rgb_panel(self, snapshot: TelemetrySnapshot) -> FrameArray:
        panel = np.full((self._panel_h, self._panel_w, 3), _BG_COLOR, dtype=np.uint8)
        body_h = self._panel_h - self._header_h
        flank_tracks = [t for t in snapshot.tracks if t.coord_space is CoordSpace.RGB_4K]

        if snapshot.rgb_sleeping:
            self._draw_centered_placeholder(
                panel,
                "RGB SLEEP (NIGHT)",
                subtext=f"Phase={snapshot.daylight_phase.value} | USB 2.0 bus released",
            )
            title = f"3. RGB CHANNEL | SLEEP ({snapshot.daylight_phase.value})"
        elif snapshot.rgb_frame is not None and snapshot.rgb_frame.size > 0 and flank_tracks:
            rgb_bgr = _to_bgr(snapshot.rgb_frame)
            fitted, scale, ox, oy = _fit_into_region(rgb_bgr, self._panel_w, body_h)
            for track in flank_tracks:
                x1, y1, x2, y2 = track.bbox_xyxy
                px1 = max(0, min(self._panel_w - 1, int(round(ox + x1 * scale))))
                py1 = max(0, min(body_h - 1, int(round(oy + y1 * scale))))
                px2 = max(0, min(self._panel_w - 1, int(round(ox + x2 * scale))))
                py2 = max(0, min(body_h - 1, int(round(oy + y2 * scale))))
                color = _TRACK_STATE_COLORS.get(track.state, (200, 200, 200))
                cv2.rectangle(fitted, (px1, py1), (px2, py2), color, 2)
                zone_tag = "FLK" if track.zone is DetectionZone.FLANK else "CTR"
                label = (
                    f"ID{track.track_id} {zone_tag} "
                    f"s={track.integral_score:.2f} az={track.azimuth_deg:+.1f}d"
                )
                cv2.putText(
                    fitted,
                    label,
                    (px1 + 2, max(14, py1 - 4)),
                    _FONT,
                    0.38,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            panel[self._header_h :, :] = fitted
            rh, rw = rgb_bgr.shape[:2]
            title = f"3. RGB 4K FLANK | {rw}x{rh} trk={len(flank_tracks)}"
        elif snapshot.rgb_roi_crop is not None and snapshot.rgb_roi_crop.size > 0:
            crop_bgr = _to_bgr(snapshot.rgb_roi_crop)
            fitted, _, _, _ = _fit_into_region(crop_bgr, self._panel_w, body_h)
            panel[self._header_h :, :] = fitted
            ch, cw = crop_bgr.shape[:2]
            roi_info = f"box={snapshot.rgb_roi_box}" if snapshot.rgb_roi_box else ""
            title = f"3. RGB 4K ROI | {cw}x{ch} {roi_info}".strip()
        elif snapshot.rgb_frame is not None and snapshot.rgb_frame.size > 0:
            rgb_bgr = _to_bgr(snapshot.rgb_frame)
            fitted, _, _, _ = _fit_into_region(rgb_bgr, self._panel_w, body_h)
            panel[self._header_h :, :] = fitted
            rh, rw = rgb_bgr.shape[:2]
            title = f"3. RGB OVERVIEW | {rw}x{rh}"
        else:
            subtext = (
                "RGB disabled in config"
                if not snapshot.rgb_enabled
                else "No synchronized RGB frame"
            )
            self._draw_centered_placeholder(panel, "RGB OFF / DEGRADED", subtext=subtext)
            title = "3. RGB ROI | UNAVAILABLE"

        _draw_header(panel, title, self._header_h)
        return panel

    def _render_telemetry_panel(self, snapshot: TelemetrySnapshot) -> FrameArray:
        panel = np.full((self._panel_h, self._panel_w, 3), _BG_COLOR, dtype=np.uint8)
        _draw_header(panel, "4. TELEMETRY & STORE-AND-FORWARD", self._header_h)

        y = self._header_h + 22
        line_h = 20

        # Weather & Sensor status + FPS
        weather_color = (
            (70, 220, 95) if snapshot.weather_mode == WeatherMode.NORMAL else (0, 185, 255)
        )
        sensor_color = (
            (70, 220, 95)
            if snapshot.sensor_status == SensorStatus.OK
            else (70, 110, 255)
        )
        cv2.putText(
            panel,
            f"Weather: {snapshot.weather_mode.value}",
            (12, y),
            _FONT,
            0.48,
            weather_color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            f"Sensor: {snapshot.sensor_status.value} ({snapshot.daylight_phase.value})",
            (230, y),
            _FONT,
            0.46,
            sensor_color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            f"FPS: {snapshot.fps:5.1f}",
            (self._panel_w - 110, y),
            _FONT,
            0.50,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        y += line_h + 4

        # Stage latencies (ms)
        lats = snapshot.stage_latencies_ms
        s1 = lats.get("stage1", 0.0)
        s2 = lats.get("stage2", 0.0)
        s3 = lats.get("stage3", 0.0)
        s4 = lats.get("stage4", 0.0)
        s5 = lats.get("stage5", 0.0)
        total_ms = s1 + s2 + s3 + s4 + s5
        lat_text = (
            f"Lat(ms): S1={s1:.1f} S2={s2:.1f} S3={s3:.1f} "
            f"S4={s4:.1f} S5={s5:.1f} | Tot={total_ms:.1f}"
        )
        cv2.putText(
            panel,
            lat_text,
            (12, y),
            _FONT,
            0.41,
            _TEXT_PRIMARY,
            1,
            cv2.LINE_AA,
        )
        y += line_h

        # Queue dropped counts
        drops = snapshot.dropped_counts
        total_drops = sum(drops.values())
        drop_color = (75, 95, 255) if total_drops > 0 else _TEXT_MUTED
        drop_text = (
            f"Dropped: C->P={drops.get('capture_to_preprocess', 0)} "
            f"P->D={drops.get('preprocess_to_detection', 0)} "
            f"D->T={drops.get('detection_to_tracking', 0)} "
            f"T->Dec={drops.get('tracking_to_decision', 0)}"
        )
        cv2.putText(panel, drop_text, (12, y), _FONT, 0.41, drop_color, 1, cv2.LINE_AA)
        y += line_h

        # Outbox status
        ob = snapshot.outbox_counts
        outbox_text = (
            f"Outbox: QUEUED={ob.get(OutboxStatus.QUEUED, 0)} "
            f"LIGHT={ob.get(OutboxStatus.LIGHT_SENT, 0)} "
            f"DELIV={ob.get(OutboxStatus.DELIVERED, 0)} "
            f"FAIL={ob.get(OutboxStatus.FAILED, 0)}"
        )
        cv2.putText(panel, outbox_text, (12, y), _FONT, 0.42, (140, 225, 250), 1, cv2.LINE_AA)
        y += line_h + 4

        # Divider
        cv2.line(panel, (10, y - 8), (self._panel_w - 10, y - 8), _BORDER_COLOR, 1)
        cv2.putText(
            panel,
            "Recent Events (L0-L3):",
            (12, y + 6),
            _FONT,
            0.44,
            _TEXT_PRIMARY,
            1,
            cv2.LINE_AA,
        )
        y += line_h + 6

        if not snapshot.recent_alerts:
            cv2.putText(
                panel,
                "No L0-L3 events emitted yet.",
                (16, y),
                _FONT,
                0.42,
                _TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )
        else:
            max_rows = max(1, (self._panel_h - y - 8) // line_h)
            for alert in reversed(snapshot.recent_alerts[-max_rows:]):
                line_text = self._format_alert_line(alert)
                color = _ALERT_LEVEL_COLORS.get(alert.level, _TEXT_PRIMARY)
                cv2.putText(
                    panel,
                    line_text,
                    (14, y),
                    _FONT,
                    0.39,
                    color,
                    1,
                    cv2.LINE_AA,
                )
                y += line_h
                if y > self._panel_h - 8:
                    break

        return panel

    @staticmethod
    def _format_alert_line(alert: AlertPacket) -> str:
        primary = alert.track_events[0] if alert.track_events else None
        if primary is None:
            return f"{alert.event_id} [{alert.level.value}] t={alert.mono_ts:.1f}s"
        return (
            f"{alert.event_id} [{alert.level.value}] ID={primary.track_id} "
            f"s={primary.integral_score:.2f} az={primary.azimuth_deg:+.1f}d "
            f"{primary.distance_sector.value}"
        )

    def _draw_centered_placeholder(
        self,
        panel: FrameArray,
        text: str,
        *,
        subtext: str | None,
    ) -> None:
        h, w = panel.shape[:2]
        body_cy = self._header_h + (h - self._header_h) // 2
        (tw, th), _ = cv2.getTextSize(text, _FONT, 0.68, 2)
        cv2.putText(
            panel,
            text,
            ((w - tw) // 2, body_cy),
            _FONT,
            0.68,
            (120, 130, 145),
            2,
            cv2.LINE_AA,
        )
        if subtext:
            (sw, _), _ = cv2.getTextSize(subtext, _FONT, 0.44, 1)
            cv2.putText(
                panel,
                subtext,
                ((w - sw) // 2, body_cy + th + 14),
                _FONT,
                0.44,
                _TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )

    # ------------------------------------------------------------------
    # Composition, display, and MP4 recording
    # ------------------------------------------------------------------

    def render(self, snapshot: TelemetrySnapshot) -> FrameArray:
        """Render the 2x2 HUD grid into a BGR uint8 frame without touching GUI APIs."""
        canvas = np.full((self._height, self._width, 3), _BG_COLOR, dtype=np.uint8)

        p1 = self._render_thermal_panel(snapshot)
        p2 = self._render_mog2_panel(snapshot)
        p3 = self._render_rgb_panel(snapshot)
        p4 = self._render_telemetry_panel(snapshot)

        canvas[0 : self._panel_h, 0 : self._panel_w] = p1
        canvas[0 : self._panel_h, self._panel_w : self._width] = p2
        canvas[self._panel_h : self._height, 0 : self._panel_w] = p3
        canvas[self._panel_h : self._height, self._panel_w : self._width] = p4

        # Grid divider lines
        cv2.line(canvas, (self._panel_w, 0), (self._panel_w, self._height), _BORDER_COLOR, 2)
        cv2.line(canvas, (0, self._panel_h), (self._width, self._panel_h), _BORDER_COLOR, 2)

        self._frames_rendered += 1
        return canvas

    def _ensure_video_writer(self) -> cv2.VideoWriter | None:
        if self._save_video_path is None:
            return None
        if self._writer is not None:
            return self._writer

        target_path = self._save_video_path
        target_path.parent.mkdir(parents=True, exist_ok=True)

        candidates: tuple[tuple[Path, str], ...] = (
            (target_path, "mp4v"),
            (target_path.with_suffix(".avi"), "MJPG"),
            (target_path.with_suffix(".avi"), "XVID"),
        )
        for path, fourcc_str in candidates:
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            writer = cv2.VideoWriter(
                str(path),
                fourcc,
                self._video_fps,
                (self._width, self._height),
            )
            if writer.isOpened():
                self._writer = writer
                self._actual_video_path = path
                logger.info(
                    "DebugHUD VideoWriter opened: path=%s codec=%s size=%dx%d fps=%.1f",
                    path,
                    fourcc_str,
                    self._width,
                    self._height,
                    self._video_fps,
                )
                return self._writer
            writer.release()

        logger.warning("DebugHUD failed to open VideoWriter for %s", target_path)
        self._save_video_path = None
        return None

    def update(self, snapshot: TelemetrySnapshot, *, wait_key_ms: int = 1) -> bool:
        """Render, optionally write MP4 frame, and display in main-thread window if enabled.

        Returns False if the user requested exit (pressed 'q' or Esc), True otherwise.
        """
        canvas = self.render(snapshot)

        writer = self._ensure_video_writer()
        if writer is not None:
            writer.write(canvas)

        if self._headless:
            return True

        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("DebugHUD.update() with GUI display must run on the main thread.")

        try:
            cv2.imshow(self._window_name, canvas)
            self._window_opened = True
            key = cv2.waitKey(max(1, wait_key_ms)) & 0xFF
            return key not in (ord("q"), 27)
        except cv2.error as exc:
            logger.warning(
                "cv2.imshow failed (%s); switching DebugHUD to headless mode.",
                exc,
            )
            self._headless = True
            return True

    def close(self) -> None:
        """Release VideoWriter and close any opened OpenCV HUD window."""
        if self._closed:
            return
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._window_opened:
            with contextlib.suppress(cv2.error):
                cv2.destroyWindow(self._window_name)
            self._window_opened = False
        self._closed = True

    def __enter__(self) -> DebugHUD:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
