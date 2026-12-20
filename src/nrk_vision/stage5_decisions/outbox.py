"""Persistent SQLite Store-and-Forward priority outbox for Stage 5 alerts."""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import TracebackType
from typing import Any

import cv2
import numpy as np

from nrk_vision.core.contracts import AlertPacket, FrameArray, TrackEvent
from nrk_vision.core.enums import (
    AlertLevel,
    CoordSpace,
    DetectionSource,
    DetectionZone,
    DistanceSector,
    TrackState,
)

logger = logging.getLogger(__name__)


class OutboxStatus(str, Enum):
    """Delivery lifecycle status of an outbox record."""

    QUEUED = "QUEUED"
    LIGHT_SENT = "LIGHT_SENT"
    DELIVERED = "DELIVERED"
    FAILED = "FAILED"


ALERT_PRIORITY: dict[AlertLevel, int] = {
    AlertLevel.L0_LOG: 0,
    AlertLevel.L1_SILENT: 1,
    AlertLevel.L2_ALERT: 2,
    AlertLevel.L3_URGENT: 3,
}


@dataclass(frozen=True, slots=True)
class OutboxRecord:
    """Single Store-and-Forward queue record persisted in SQLite."""

    row_id: int
    event_id: str
    level: AlertLevel
    priority: int
    status: OutboxStatus
    light_payload: dict[str, Any]
    clip_path: str | None
    created_mono_ts: float
    updated_mono_ts: float
    attempts: int
    last_error: str | None = None


def _serialize_light_payload(
    packet: AlertPacket,
    crop_path: str | None,
) -> dict[str, Any]:
    primary = packet.track_events[0] if packet.track_events else None
    serialized_tracks = [
        {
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
        for track in packet.track_events
    ]
    return {
        "event_id": packet.event_id,
        "level": packet.level.value,
        "mono_ts": packet.mono_ts,
        "wall_ts": packet.wall_ts,
        "azimuth_deg": primary.azimuth_deg if primary is not None else None,
        "integral_score": primary.integral_score if primary is not None else None,
        "distance_sector": primary.distance_sector.value if primary is not None else None,
        "zone": primary.zone.value if primary is not None else None,
        "group_size": primary.group_size if primary is not None else 0,
        "crop_path": crop_path,
        "weather_flags": list(packet.weather_flags),
        "track_events": serialized_tracks,
    }


def _deserialize_track_event(raw: dict[str, Any]) -> TrackEvent:
    bbox = raw["bbox_xyxy"]
    return TrackEvent(
        track_id=int(raw["track_id"]),
        state=TrackState(raw["state"]),
        bbox_xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
        integral_score=float(raw["integral_score"]),
        source=DetectionSource(raw["source"]),
        azimuth_deg=float(raw["azimuth_deg"]),
        distance_sector=DistanceSector(raw["distance_sector"]),
        duration_sec=float(raw["duration_sec"]),
        group_size=int(raw.get("group_size", 1)),
        flags=tuple(str(flag) for flag in raw.get("flags", [])),
        zone=DetectionZone(raw.get("zone", DetectionZone.CENTER.value)),
        coord_space=CoordSpace(raw.get("coord_space", CoordSpace.THERMAL.value)),
    )


class StoreAndForwardOutbox:
    """SQLite-backed two-stage Store-and-Forward queue (L3_URGENT > L2_ALERT, FIFO)."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    @property
    def db_path(self) -> Path:
        """Filesystem path to the SQLite database file."""
        return self._db_path

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS outbox_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    level TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    light_payload_json TEXT NOT NULL,
                    clip_path TEXT,
                    created_mono_ts REAL NOT NULL,
                    updated_mono_ts REAL NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_outbox_delivery
                    ON outbox_events (status, priority DESC, id ASC);
                """
            )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> OutboxRecord:
        return OutboxRecord(
            row_id=int(row["id"]),
            event_id=str(row["event_id"]),
            level=AlertLevel(str(row["level"])),
            priority=int(row["priority"]),
            status=OutboxStatus(str(row["status"])),
            light_payload=json.loads(str(row["light_payload_json"])),
            clip_path=str(row["clip_path"]) if row["clip_path"] is not None else None,
            created_mono_ts=float(row["created_mono_ts"]),
            updated_mono_ts=float(row["updated_mono_ts"]),
            attempts=int(row["attempts"]),
            last_error=str(row["last_error"]) if row["last_error"] is not None else None,
        )

    def enqueue(
        self,
        packet: AlertPacket,
        mono_ts: float,
        crop_path: str | None = None,
        clip_path: str | None = None,
        frame_id: int | None = None,
    ) -> OutboxRecord:
        """Insert a new alert into the persistent outbox with status QUEUED."""
        effective_clip = clip_path if clip_path is not None else packet.clip_path
        light_payload = _serialize_light_payload(packet, crop_path=crop_path)
        priority = ALERT_PRIORITY[packet.level]

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO outbox_events (
                    event_id,
                    level,
                    priority,
                    status,
                    light_payload_json,
                    clip_path,
                    created_mono_ts,
                    updated_mono_ts,
                    attempts,
                    last_error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, NULL);
                """,
                (
                    packet.event_id,
                    packet.level.value,
                    priority,
                    OutboxStatus.QUEUED.value,
                    json.dumps(light_payload, ensure_ascii=False),
                    effective_clip,
                    mono_ts,
                    mono_ts,
                ),
            )

        record = self.get(packet.event_id)
        if record is None:  # pragma: no cover - defensive guard
            raise RuntimeError(f"Failed to load inserted outbox record: {packet.event_id}")

        logger.debug(
            "Enqueued event %s (%s, priority=%d) into outbox",
            packet.event_id,
            packet.level.value,
            priority,
            extra={"frame_id": frame_id},
        )
        return record

    def next_light_pending(self, limit: int = 10) -> list[OutboxRecord]:
        """Return QUEUED records ordered strictly by priority DESC, FIFO (id ASC)."""
        cursor = self._conn.execute(
            """
            SELECT * FROM outbox_events
            WHERE status = ?
            ORDER BY priority DESC, id ASC
            LIMIT ?;
            """,
            (OutboxStatus.QUEUED.value, limit),
        )
        return [self._row_to_record(row) for row in cursor.fetchall()]

    def next_clip_pending(self, limit: int = 10) -> list[OutboxRecord]:
        """Return LIGHT_SENT records with a clip path ordered by priority DESC, FIFO."""
        cursor = self._conn.execute(
            """
            SELECT * FROM outbox_events
            WHERE status = ? AND clip_path IS NOT NULL
            ORDER BY priority DESC, id ASC
            LIMIT ?;
            """,
            (OutboxStatus.LIGHT_SENT.value, limit),
        )
        return [self._row_to_record(row) for row in cursor.fetchall()]

    def mark_light_sent(self, event_id: str, mono_ts: float) -> OutboxRecord:
        """Transition a queued record to LIGHT_SENT after light packet delivery."""
        return self._update_status(event_id, OutboxStatus.LIGHT_SENT, mono_ts, error=None)

    def mark_delivered(self, event_id: str, mono_ts: float) -> OutboxRecord:
        """Transition a record to DELIVERED after full delivery completion."""
        return self._update_status(event_id, OutboxStatus.DELIVERED, mono_ts, error=None)

    def mark_failed(self, event_id: str, mono_ts: float, error: str) -> OutboxRecord:
        """Transition a record to FAILED with diagnostic error text."""
        return self._update_status(event_id, OutboxStatus.FAILED, mono_ts, error=error)

    def record_attempt_error(self, event_id: str, mono_ts: float, error: str) -> OutboxRecord:
        """Increment attempt counter and record error without dropping from retry queue."""
        with self._conn:
            cursor = self._conn.execute(
                """
                UPDATE outbox_events
                SET attempts = attempts + 1,
                    updated_mono_ts = ?,
                    last_error = ?
                WHERE event_id = ?;
                """,
                (mono_ts, error, event_id),
            )
        if cursor.rowcount == 0:
            raise KeyError(f"Outbox record not found: {event_id}")
        record = self.get(event_id)
        if record is None:  # pragma: no cover - defensive guard
            raise KeyError(f"Outbox record not found: {event_id}")
        return record

    def _update_status(
        self,
        event_id: str,
        status: OutboxStatus,
        mono_ts: float,
        error: str | None,
    ) -> OutboxRecord:
        with self._conn:
            cursor = self._conn.execute(
                """
                UPDATE outbox_events
                SET status = ?,
                    attempts = attempts + 1,
                    updated_mono_ts = ?,
                    last_error = ?
                WHERE event_id = ?;
                """,
                (status.value, mono_ts, error, event_id),
            )
        if cursor.rowcount == 0:
            raise KeyError(f"Outbox record not found: {event_id}")
        record = self.get(event_id)
        if record is None:  # pragma: no cover - defensive guard
            raise KeyError(f"Outbox record not found: {event_id}")
        return record

    def get(self, event_id: str) -> OutboxRecord | None:
        """Fetch a single outbox record by event_id."""
        cursor = self._conn.execute(
            "SELECT * FROM outbox_events WHERE event_id = ?;",
            (event_id,),
        )
        row = cursor.fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_records(self, status: OutboxStatus | None = None) -> list[OutboxRecord]:
        """List all outbox records (optionally filtered by status) in delivery order."""
        if status is None:
            cursor = self._conn.execute(
                "SELECT * FROM outbox_events ORDER BY priority DESC, id ASC;"
            )
        else:
            cursor = self._conn.execute(
                """
                SELECT * FROM outbox_events
                WHERE status = ?
                ORDER BY priority DESC, id ASC;
                """,
                (status.value,),
            )
        return [self._row_to_record(row) for row in cursor.fetchall()]

    def count_by_status(self) -> dict[OutboxStatus, int]:
        """Return record counts grouped by OutboxStatus."""
        counts = {status: 0 for status in OutboxStatus}
        cursor = self._conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM outbox_events GROUP BY status;"
        )
        for row in cursor.fetchall():
            counts[OutboxStatus(str(row["status"]))] = int(row["cnt"])
        return counts

    @staticmethod
    def reconstruct_packet(record: OutboxRecord) -> AlertPacket:
        """Rebuild an AlertPacket from a persisted SQLite outbox record."""
        payload = record.light_payload
        tracks = tuple(
            _deserialize_track_event(item) for item in payload.get("track_events", [])
        )
        crop_image: FrameArray | None = None
        crop_path_str = payload.get("crop_path")
        if isinstance(crop_path_str, str):
            crop_file = Path(crop_path_str)
            if crop_file.is_file():
                raw_bytes = np.frombuffer(crop_file.read_bytes(), dtype=np.uint8)
                loaded = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
                if loaded is not None:
                    crop_image = np.asarray(loaded, dtype=np.uint8)

        return AlertPacket(
            event_id=record.event_id,
            level=record.level,
            track_events=tracks,
            mono_ts=float(payload["mono_ts"]),
            wall_ts=float(payload["wall_ts"]),
            crop_image=crop_image,
            clip_path=record.clip_path,
            weather_flags=tuple(str(flag) for flag in payload.get("weather_flags", [])),
        )

    def close(self) -> None:
        """Close the underlying SQLite database connection."""
        self._conn.close()

    def __enter__(self) -> StoreAndForwardOutbox:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
