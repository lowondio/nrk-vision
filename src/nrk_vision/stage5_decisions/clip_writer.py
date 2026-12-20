"""Local event persistence, video clip writer, and operator feedback log."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import cv2
import numpy as np

from nrk_vision.core.config import DecisionConfig
from nrk_vision.core.contracts import AlertPacket, BBoxXYXY, FrameArray, FramePacket, TrackEvent
from nrk_vision.core.enums import AlertLevel

logger = logging.getLogger(__name__)

FeedbackStatus = Literal["confirmed", "rejected"]


@runtime_checkable
class ClipFrameProviderProtocol(Protocol):
    """Protocol for obtaining full-resolution frames for event clip export.

    Declared locally in Stage 5 to avoid importing Stage 2 internals.
    """

    def get_frames(
        self,
        start_mono_ts: float,
        end_mono_ts: float,
    ) -> Sequence[FramePacket | FrameArray]:
        """Return frames captured within [start_mono_ts, end_mono_ts]."""
        ...


@dataclass(frozen=True, slots=True)
class SavedEventArtifacts:
    """Paths to locally persisted files for a classified event."""

    event_id: str
    event_dir: Path
    metadata_path: Path
    crop_path: Path | None = None
    clip_path: Path | None = None


@dataclass(frozen=True, slots=True)
class OperatorFeedbackRecord:
    """Single operator confirmation/rejection entry for offline dataset retraining."""

    event_id: str
    status: FeedbackStatus
    mono_ts: float
    wall_ts: float
    alert_level: str | None = None
    track_ids: tuple[int, ...] = ()
    notes: str = ""


def _serialize_track_event(track: TrackEvent) -> dict[str, Any]:
    return {
        "track_id": track.track_id,
        "state": track.state.value,
        "bbox_xyxy": list(track.bbox_xyxy),
        "integral_score": track.integral_score,
        "source": track.source.value,
        "azimuth_deg": track.azimuth_deg,
        "distance_sector": track.distance_sector.value,
        "duration_sec": track.duration_sec,
        "group_size": track.group_size,
        "flags": list(track.flags),
        "zone": track.zone.value,
        "coord_space": track.coord_space.value,
    }


def _to_bgr_uint8(frame: FrameArray, target_size: tuple[int, int] | None = None) -> FrameArray:
    arr = np.asarray(frame, dtype=np.uint8)
    if arr.ndim == 2:
        bgr: FrameArray = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        bgr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    else:
        bgr = arr
    if target_size is not None and (bgr.shape[1], bgr.shape[0]) != target_size:
        bgr = cv2.resize(bgr, target_size, interpolation=cv2.INTER_LINEAR)
    return bgr


class EventClipWriter:
    """Persists event metadata, target crops, video clips, and operator feedback locally."""

    def __init__(
        self,
        decision_config: DecisionConfig,
        fps: float,
        frame_provider: ClipFrameProviderProtocol | None = None,
        feedback_filename: str = "operator_feedback.jsonl",
    ) -> None:
        if fps <= 0.0:
            raise ValueError(f"fps must be strictly positive, got {fps}")
        self._config = decision_config
        self._fps = fps
        self._frame_provider = frame_provider
        self._storage_dir = Path(decision_config.storage_dir)
        self._feedback_path = self._storage_dir / feedback_filename

    @property
    def storage_dir(self) -> Path:
        """Root directory where event artifacts and feedback logs are stored."""
        return self._storage_dir

    @property
    def feedback_path(self) -> Path:
        """Path to the JSONL operator feedback log."""
        return self._feedback_path

    @property
    def frame_provider(self) -> ClipFrameProviderProtocol | None:
        """Optional provider of full-resolution frames for clip encoding."""
        return self._frame_provider

    @staticmethod
    def extract_crop(frame: FrameArray, bbox_xyxy: BBoxXYXY) -> FrameArray | None:
        """Safely crop a target bounding box from a frame."""
        if frame.size == 0 or frame.ndim < 2:
            return None
        height, width = frame.shape[:2]
        x1 = max(0, min(width, int(round(bbox_xyxy[0]))))
        y1 = max(0, min(height, int(round(bbox_xyxy[1]))))
        x2 = max(0, min(width, int(round(bbox_xyxy[2]))))
        y2 = max(0, min(height, int(round(bbox_xyxy[3]))))
        if x2 <= x1 or y2 <= y1:
            return None
        return np.ascontiguousarray(frame[y1:y2, x1:x2])

    def _extract_raw_frames(
        self,
        items: Sequence[FramePacket | FrameArray],
    ) -> list[FrameArray]:
        frames: list[FrameArray] = []
        for item in items:
            raw = item.thermal_frame if isinstance(item, FramePacket) else item
            if raw is not None and raw.size > 0 and raw.ndim >= 2:
                frames.append(raw)
        return frames

    def _write_video_clip(
        self,
        frames: Sequence[FramePacket | FrameArray],
        event_dir: Path,
        frame_id: int | None,
    ) -> Path | None:
        raw_frames = self._extract_raw_frames(frames)
        if not raw_frames:
            return None

        first_bgr = _to_bgr_uint8(raw_frames[0])
        height, width = first_bgr.shape[:2]
        target_size = (width, height)

        codec_candidates: tuple[tuple[str, str], ...] = (
            ("clip.mp4", "mp4v"),
            ("clip.avi", "MJPG"),
            ("clip.avi", "XVID"),
        )
        for filename, fourcc_str in codec_candidates:
            clip_path = event_dir / filename
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            writer = cv2.VideoWriter(str(clip_path), fourcc, self._fps, target_size)
            if not writer.isOpened():
                writer.release()
                if clip_path.exists():
                    clip_path.unlink(missing_ok=True)
                continue

            try:
                for raw_frame in raw_frames:
                    writer.write(_to_bgr_uint8(raw_frame, target_size=target_size))
            finally:
                writer.release()

            if clip_path.is_file() and clip_path.stat().st_size > 0:
                return clip_path
            clip_path.unlink(missing_ok=True)

        logger.warning(
            "Failed to open VideoWriter for event clip in %s",
            event_dir,
            extra={"frame_id": frame_id},
        )
        return None

    def save_event(
        self,
        packet: AlertPacket,
        source_frame: FrameArray | None = None,
        frame_id: int | None = None,
    ) -> SavedEventArtifacts:
        """Persist event metadata, crop image, and optional video clip locally."""
        event_dir = self._storage_dir / packet.level.value / packet.event_id
        event_dir.mkdir(parents=True, exist_ok=True)

        crop_image = packet.crop_image
        if crop_image is None and source_frame is not None and packet.track_events:
            crop_image = self.extract_crop(source_frame, packet.track_events[0].bbox_xyxy)

        crop_path: Path | None = None
        if crop_image is not None and crop_image.size > 0:
            candidate_crop = event_dir / "crop.png"
            ok, encoded = cv2.imencode(".png", np.asarray(crop_image, dtype=np.uint8))
            if ok:
                candidate_crop.write_bytes(encoded.tobytes())
                crop_path = candidate_crop
            else:
                logger.warning(
                    "Failed to encode crop image for event %s",
                    packet.event_id,
                    extra={"frame_id": frame_id},
                )

        clip_path: Path | None = None
        if self._frame_provider is not None:
            start_ts = packet.mono_ts - self._config.clip_pre_event_sec
            end_ts = packet.mono_ts + self._config.clip_post_event_sec
            clip_frames = self._frame_provider.get_frames(start_ts, end_ts)
            if clip_frames:
                clip_path = self._write_video_clip(clip_frames, event_dir, frame_id=frame_id)

        metadata_path = event_dir / "metadata.json"
        metadata: dict[str, Any] = {
            "event_id": packet.event_id,
            "level": packet.level.value,
            "mono_ts": packet.mono_ts,
            "wall_ts": packet.wall_ts,
            "frame_id": frame_id,
            "weather_flags": list(packet.weather_flags),
            "crop_path": str(crop_path) if crop_path is not None else None,
            "clip_path": str(clip_path) if clip_path is not None else None,
            "track_events": [_serialize_track_event(track) for track in packet.track_events],
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        logger.info(
            "Saved event %s (%s) locally to %s (crop=%s, clip=%s)",
            packet.event_id,
            packet.level.value,
            event_dir,
            crop_path is not None,
            clip_path is not None,
            extra={"frame_id": frame_id},
        )
        return SavedEventArtifacts(
            event_id=packet.event_id,
            event_dir=event_dir,
            metadata_path=metadata_path,
            crop_path=crop_path,
            clip_path=clip_path,
        )

    def record_feedback(
        self,
        event_id: str,
        confirmed: bool,
        mono_ts: float,
        wall_ts: float,
        alert_level: AlertLevel | None = None,
        track_ids: Sequence[int] = (),
        notes: str = "",
        frame_id: int | None = None,
    ) -> OperatorFeedbackRecord:
        """Append operator confirmation or rejection to the feedback log."""
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        status: FeedbackStatus = "confirmed" if confirmed else "rejected"
        record = OperatorFeedbackRecord(
            event_id=event_id,
            status=status,
            mono_ts=mono_ts,
            wall_ts=wall_ts,
            alert_level=alert_level.value if alert_level is not None else None,
            track_ids=tuple(int(tid) for tid in track_ids),
            notes=notes,
        )
        payload = {
            "event_id": record.event_id,
            "status": record.status,
            "mono_ts": record.mono_ts,
            "wall_ts": record.wall_ts,
            "alert_level": record.alert_level,
            "track_ids": list(record.track_ids),
            "notes": record.notes,
        }
        with self._feedback_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

        logger.info(
            "Recorded operator feedback for event %s: %s",
            event_id,
            status,
            extra={"frame_id": frame_id},
        )
        return record

    def read_feedback(self) -> list[OperatorFeedbackRecord]:
        """Read all operator feedback entries from the JSONL log."""
        if not self._feedback_path.is_file():
            return []
        records: list[OperatorFeedbackRecord] = []
        with self._feedback_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                raw = json.loads(stripped)
                status_val = raw["status"]
                if status_val not in ("confirmed", "rejected"):
                    raise ValueError(f"Unexpected operator feedback status: {status_val!r}")
                records.append(
                    OperatorFeedbackRecord(
                        event_id=str(raw["event_id"]),
                        status=status_val,
                        mono_ts=float(raw["mono_ts"]),
                        wall_ts=float(raw["wall_ts"]),
                        alert_level=raw.get("alert_level"),
                        track_ids=tuple(int(tid) for tid in raw.get("track_ids", [])),
                        notes=str(raw.get("notes", "")),
                    )
                )
        return records
