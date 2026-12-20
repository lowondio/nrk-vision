"""Stage 5 decision engine: L0-L3 classification, anti-spam, Store-and-Forward, and escalation."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from types import TracebackType

from nrk_vision.core.config import AppConfig
from nrk_vision.core.contracts import AlertPacket, FrameArray, TrackEvent
from nrk_vision.core.enums import (
    AlertLevel,
    CoordSpace,
    DetectionSource,
    DetectionZone,
    DistanceSector,
    SensorStatus,
    TrackState,
    WeatherMode,
)
from nrk_vision.stage5_decisions.clip_writer import (
    ClipFrameProviderProtocol,
    EventClipWriter,
    SavedEventArtifacts,
)
from nrk_vision.stage5_decisions.notifier import BaseNotifier
from nrk_vision.stage5_decisions.outbox import StoreAndForwardOutbox

logger = logging.getLogger(__name__)

_RATE_WINDOW_SEC: float = 60.0
_UNCONFIRMED_SILENT_FLAGS: frozenset[str] = frozenset(
    {
        "smoke",
        "smoke_unconfirmed",
        "far_unverified",
        "unclassified_far_thermal",
        "class_unverified",
        "unverified_class",
    }
)


class EscalationState(str, Enum):
    """Finite state machine states for Stage 5 track alert lifecycle."""

    MONITORING = "MONITORING"
    ALERTING = "ALERTING"
    WAITING_ACK = "WAITING_ACK"
    ESCALATING = "ESCALATING"
    COOLDOWN = "COOLDOWN"


@dataclass(slots=True)
class ActiveEscalation:
    """Tracks an operator alert awaiting acknowledgement or undergoing escalation."""

    event_id: str
    track_id: int
    packet: AlertPacket
    state: EscalationState
    created_mono_ts: float
    last_signal_mono_ts: float
    retries_sent: int = 0
    acked: bool = False
    confirmed: bool | None = None


def _dedupe_flags(flags: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for flag in flags:
        if flag and flag not in seen:
            seen.add(flag)
            ordered.append(flag)
    return tuple(ordered)


class Stage5DecisionEngine:
    """Classifies TrackEvents into L0-L3, enforces anti-spam, persists locally, and delivers."""

    def __init__(
        self,
        config: AppConfig,
        notifier: BaseNotifier,
        frame_provider: ClipFrameProviderProtocol | None = None,
        clip_writer: EventClipWriter | None = None,
        outbox: StoreAndForwardOutbox | None = None,
    ) -> None:
        self._config = config
        self._notifier = notifier
        self._owns_outbox = outbox is None
        self._clip_writer = clip_writer or EventClipWriter(
            decision_config=config.decision,
            fps=config.capture.fps,
            frame_provider=frame_provider,
        )
        self._outbox = outbox or StoreAndForwardOutbox(
            Path(config.decision.storage_dir) / "outbox.db"
        )

        self._event_counter: int = 0
        self._track_cooldown_until: dict[int, float] = {}
        self._alert_timestamps: deque[float] = deque()
        self._recent_zone_alerts: deque[tuple[float, DetectionZone, float, int]] = deque()
        self._active_escalations: dict[str, ActiveEscalation] = {}
        self._active_track_events: dict[int, str] = {}
        self._alias_to_root_event: dict[str, str] = {}
        self._event_history: dict[str, AlertPacket] = {}
        self._saved_artifacts: dict[str, SavedEventArtifacts] = {}
        self._track_states: dict[int, EscalationState] = {}

    @property
    def clip_writer(self) -> EventClipWriter:
        """Local event/clip/feedback persistence helper."""
        return self._clip_writer

    @property
    def outbox(self) -> StoreAndForwardOutbox:
        """Persistent SQLite Store-and-Forward priority queue."""
        return self._outbox

    @property
    def notifier(self) -> BaseNotifier:
        """Operator notification transport."""
        return self._notifier

    @property
    def active_escalations(self) -> dict[str, ActiveEscalation]:
        """Snapshot mapping active event_id -> ActiveEscalation."""
        return dict(self._active_escalations)

    def get_track_state(self, track_id: int, mono_ts: float) -> EscalationState:
        """Return current FSM state for a given track_id at mono_ts."""
        if track_id in self._active_track_events:
            root_id = self._active_track_events[track_id]
            return self._active_escalations[root_id].state
        cooldown_until = self._track_cooldown_until.get(track_id)
        if cooldown_until is not None and mono_ts < cooldown_until:
            return EscalationState.COOLDOWN
        return EscalationState.MONITORING

    def get_saved_artifacts(self, event_id: str) -> SavedEventArtifacts | None:
        """Return local artifact paths recorded for a previously saved event."""
        return self._saved_artifacts.get(event_id)

    def _next_event_id(self) -> str:
        self._event_counter += 1
        return f"evt-{self._event_counter:06d}"

    def _effective_t2_and_rgb_rule(self, weather_mode: WeatherMode) -> tuple[float, bool]:
        profile = self._config.weather_profiles.get(weather_mode)
        t2_offset = profile.t2_offset if profile is not None else 0.0
        effective_t2 = min(1.0, max(0.0, self._config.tracking.t2_verified_threshold + t2_offset))
        require_rgb = (
            profile.require_rgb_for_l2
            if profile is not None
            else weather_mode == WeatherMode.HEAT
        )
        return effective_t2, require_rgb

    def _build_weather_flags(
        self,
        event: TrackEvent,
        weather_mode: WeatherMode,
        sensor_status: SensorStatus,
        extra_flags: Sequence[str] = (),
        *,
        rgb_sleeping: bool = False,
    ) -> tuple[str, ...]:
        flags: list[str] = list(event.flags)
        profile = self._config.weather_profiles.get(weather_mode)
        if profile is not None and profile.weather_flag:
            flags.append(profile.weather_flag)
        elif weather_mode == WeatherMode.HEAT:
            flags.append("low_contrast")

        if sensor_status == SensorStatus.DEGRADED and not rgb_sleeping:
            flags.append("sensor_degraded")
        if event.zone is DetectionZone.FLANK:
            flags.append("rgb_only_flank")
        elif event.source == DetectionSource.RGB:
            flags.append("rgb_only")
        if (
            weather_mode == WeatherMode.HEAT
            and event.source == DetectionSource.THERMAL
            and not rgb_sleeping
        ):
            flags.append("heat_no_rgb")

        flags.extend(extra_flags)
        return _dedupe_flags(flags)

    def classify_event(
        self,
        event: TrackEvent,
        weather_mode: WeatherMode = WeatherMode.NORMAL,
        sensor_status: SensorStatus = SensorStatus.OK,
        *,
        rgb_sleeping: bool = False,
    ) -> AlertLevel:
        """Assign AlertLevel (L0-L3) to a TrackEvent according to PRD §5 rules."""
        effective_t2, require_rgb = self._effective_t2_and_rgb_rule(weather_mode)
        has_rgb = event.source in (DetectionSource.RGB, DetectionSource.FUSED)

        if sensor_status == SensorStatus.DEGRADED and not rgb_sleeping:
            return AlertLevel.L1_SILENT
        if require_rgb and not rgb_sleeping and not has_rgb:
            return AlertLevel.L1_SILENT
        if event.state != TrackState.VERIFIED:
            return AlertLevel.L1_SILENT
        if any(flag in _UNCONFIRMED_SILENT_FLAGS for flag in event.flags):
            return AlertLevel.L1_SILENT

        if event.integral_score < effective_t2:
            return AlertLevel.L0_LOG

        bbox_height = max(0.0, event.bbox_xyxy[3] - event.bbox_xyxy[1])
        if event.coord_space is CoordSpace.RGB_4K:
            is_close = event.distance_sector == DistanceSector.CLOSE
        else:
            is_close = (
                event.distance_sector == DistanceSector.CLOSE
                or bbox_height >= float(self._config.tracking.close_height_px)
            )
        is_group = event.group_size >= self._config.decision.group_urgent_min_size

        if is_close or is_group:
            return AlertLevel.L3_URGENT

        if event.duration_sec >= self._config.decision.alert_min_duration_sec:
            return AlertLevel.L2_ALERT

        return AlertLevel.L0_LOG

    def _prune_zone_alerts(self, mono_ts: float) -> None:
        window = self._config.rgb_pipeline.flank_handover_window_sec
        cutoff = mono_ts - window
        while self._recent_zone_alerts and self._recent_zone_alerts[0][0] < cutoff:
            self._recent_zone_alerts.popleft()

    def _is_cross_zone_handover_duplicate(
        self,
        event: TrackEvent,
        mono_ts: float,
        frame_id: int | None = None,
    ) -> bool:
        """Suppress duplicate L2/L3 alerts when a target crosses the Flank <-> Center boundary."""
        self._prune_zone_alerts(mono_ts)
        az_tol = self._config.rgb_pipeline.flank_handover_azimuth_deg
        for prev_ts, prev_zone, prev_az, prev_tid in self._recent_zone_alerts:
            if prev_zone is event.zone or prev_tid == event.track_id:
                continue
            if abs(event.azimuth_deg - prev_az) <= az_tol:
                self._track_cooldown_until[event.track_id] = (
                    mono_ts + self._config.decision.track_cooldown_sec
                )
                logger.info(
                    "Transferred cooldown across %s -> %s boundary "
                    "(prev_track_id=%d az=%.1f deg, new_track_id=%d az=%.1f deg, dt=%.2fs)",
                    prev_zone.value,
                    event.zone.value,
                    prev_tid,
                    prev_az,
                    event.track_id,
                    event.azimuth_deg,
                    mono_ts - prev_ts,
                    extra={"frame_id": frame_id},
                )
                return True
        return False

    def _is_track_suppressed(self, track_id: int, mono_ts: float) -> bool:
        if track_id in self._active_track_events:
            return True
        cooldown_until = self._track_cooldown_until.get(track_id)
        return cooldown_until is not None and mono_ts < cooldown_until

    def _prune_rate_window(self, mono_ts: float) -> None:
        cutoff = mono_ts - _RATE_WINDOW_SEC
        while self._alert_timestamps and self._alert_timestamps[0] <= cutoff:
            self._alert_timestamps.popleft()

    def _is_rate_limited(self, mono_ts: float) -> bool:
        self._prune_rate_window(mono_ts)
        return len(self._alert_timestamps) >= self._config.decision.max_alerts_per_min

    def process_event(
        self,
        event: TrackEvent,
        mono_ts: float,
        wall_ts: float | None = None,
        weather_mode: WeatherMode = WeatherMode.NORMAL,
        sensor_status: SensorStatus = SensorStatus.OK,
        source_frame: FrameArray | None = None,
        frame_id: int | None = None,
        auto_flush: bool = True,
        *,
        rgb_frame: FrameArray | None = None,
        rgb_sleeping: bool = False,
    ) -> AlertPacket | None:
        """Classify, persist locally, enqueue if alertable, and optionally flush outbox."""
        effective_wall_ts = mono_ts if wall_ts is None else wall_ts
        level = self.classify_event(
            event=event,
            weather_mode=weather_mode,
            sensor_status=sensor_status,
            rgb_sleeping=rgb_sleeping,
        )
        is_alertable = level in (AlertLevel.L2_ALERT, AlertLevel.L3_URGENT)

        if is_alertable:
            if self._is_track_suppressed(event.track_id, mono_ts):
                logger.debug(
                    "Suppressed alert for track_id=%d due to active alert or cooldown",
                    event.track_id,
                    extra={"frame_id": frame_id},
                )
                return None
            if self._is_cross_zone_handover_duplicate(event, mono_ts, frame_id=frame_id):
                return None
            if self._is_rate_limited(mono_ts):
                logger.warning(
                    "Suppressed alert for track_id=%d due to global rate limit (%d/min)",
                    event.track_id,
                    self._config.decision.max_alerts_per_min,
                    extra={"frame_id": frame_id},
                )
                return None

        crop_source = (
            rgb_frame
            if event.coord_space is CoordSpace.RGB_4K and rgb_frame is not None
            else source_frame
        )
        crop_image = (
            self._clip_writer.extract_crop(crop_source, event.bbox_xyxy)
            if crop_source is not None
            else None
        )
        weather_flags = self._build_weather_flags(
            event,
            weather_mode,
            sensor_status,
            rgb_sleeping=rgb_sleeping,
        )
        event_id = self._next_event_id()
        draft_packet = AlertPacket(
            event_id=event_id,
            level=level,
            track_events=(event,),
            mono_ts=mono_ts,
            wall_ts=effective_wall_ts,
            crop_image=crop_image,
            clip_path=None,
            weather_flags=weather_flags,
        )

        # Mandatory local persistence BEFORE any outbox enqueue or radio send attempt.
        artifacts = self._clip_writer.save_event(
            draft_packet,
            source_frame=crop_source,
            frame_id=frame_id,
        )
        packet = replace(
            draft_packet,
            clip_path=str(artifacts.clip_path) if artifacts.clip_path is not None else None,
        )
        self._saved_artifacts[event_id] = artifacts
        self._event_history[event_id] = packet

        if not is_alertable:
            return packet

        self._alert_timestamps.append(mono_ts)
        self._recent_zone_alerts.append(
            (mono_ts, event.zone, event.azimuth_deg, event.track_id)
        )
        self._track_cooldown_until[event.track_id] = (
            mono_ts + self._config.decision.track_cooldown_sec
        )
        self._outbox.enqueue(
            packet=packet,
            mono_ts=mono_ts,
            crop_path=str(artifacts.crop_path) if artifacts.crop_path is not None else None,
            clip_path=packet.clip_path,
            frame_id=frame_id,
        )

        escalation = ActiveEscalation(
            event_id=event_id,
            track_id=event.track_id,
            packet=packet,
            state=EscalationState.WAITING_ACK,
            created_mono_ts=mono_ts,
            last_signal_mono_ts=mono_ts,
            retries_sent=0,
        )
        self._active_escalations[event_id] = escalation
        self._active_track_events[event.track_id] = event_id
        self._track_states[event.track_id] = EscalationState.WAITING_ACK

        if auto_flush:
            self.flush_outbox(mono_ts=mono_ts, frame_id=frame_id)

        return packet

    def process_events(
        self,
        events: Sequence[TrackEvent],
        mono_ts: float,
        wall_ts: float | None = None,
        weather_mode: WeatherMode = WeatherMode.NORMAL,
        sensor_status: SensorStatus = SensorStatus.OK,
        source_frame: FrameArray | None = None,
        frame_id: int | None = None,
        *,
        rgb_frame: FrameArray | None = None,
        rgb_sleeping: bool = False,
    ) -> list[AlertPacket]:
        """Process a batch of TrackEvents, advance escalations, and flush outbox."""
        emitted: list[AlertPacket] = []
        for event in events:
            packet = self.process_event(
                event=event,
                mono_ts=mono_ts,
                wall_ts=wall_ts,
                weather_mode=weather_mode,
                sensor_status=sensor_status,
                source_frame=source_frame,
                frame_id=frame_id,
                auto_flush=False,
                rgb_frame=rgb_frame,
                rgb_sleeping=rgb_sleeping,
            )
            if packet is not None:
                emitted.append(packet)

        emitted.extend(
            self.tick_escalations(mono_ts=mono_ts, wall_ts=wall_ts, frame_id=frame_id)
        )
        self.flush_outbox(mono_ts=mono_ts, frame_id=frame_id)
        return emitted

    def ack_operator(
        self,
        event_id: str,
        confirmed: bool,
        mono_ts: float,
        wall_ts: float | None = None,
        notes: str = "",
        frame_id: int | None = None,
    ) -> bool:
        """Handle operator confirmation/rejection, log feedback, and enter Cooldown."""
        effective_wall_ts = mono_ts if wall_ts is None else wall_ts
        root_event_id = self._alias_to_root_event.get(event_id, event_id)

        packet = self._event_history.get(root_event_id) or self._event_history.get(event_id)
        outbox_record = self._outbox.get(root_event_id) or self._outbox.get(event_id)
        if packet is None and outbox_record is not None:
            packet = self._outbox.reconstruct_packet(outbox_record)

        if packet is None:
            logger.warning(
                "Received operator ack for unknown event_id=%s",
                event_id,
                extra={"frame_id": frame_id},
            )
            return False

        track_ids = tuple(track.track_id for track in packet.track_events)
        self._clip_writer.record_feedback(
            event_id=root_event_id,
            confirmed=confirmed,
            mono_ts=mono_ts,
            wall_ts=effective_wall_ts,
            alert_level=packet.level,
            track_ids=track_ids,
            notes=notes,
            frame_id=frame_id,
        )

        escalation = self._active_escalations.pop(root_event_id, None)
        if escalation is not None:
            escalation.acked = True
            escalation.confirmed = confirmed
            escalation.state = EscalationState.COOLDOWN
            self._active_track_events.pop(escalation.track_id, None)
            self._track_cooldown_until[escalation.track_id] = (
                mono_ts + self._config.decision.track_cooldown_sec
            )
            self._track_states[escalation.track_id] = EscalationState.COOLDOWN
        else:
            for tid in track_ids:
                self._track_cooldown_until[tid] = (
                    mono_ts + self._config.decision.track_cooldown_sec
                )
                self._track_states[tid] = EscalationState.COOLDOWN

        return True

    def tick_escalations(
        self,
        mono_ts: float,
        wall_ts: float | None = None,
        frame_id: int | None = None,
    ) -> list[AlertPacket]:
        """Advance unacknowledged alert escalations strictly using mono_ts."""
        effective_wall_ts = mono_ts if wall_ts is None else wall_ts
        emitted: list[AlertPacket] = []
        interval = self._config.decision.escalation_interval_sec
        max_retries = self._config.decision.escalation_max_retries

        for root_id, escalation in list(self._active_escalations.items()):
            if mono_ts - escalation.last_signal_mono_ts < interval:
                continue

            if escalation.retries_sent < max_retries:
                escalation.retries_sent += 1
                escalation.last_signal_mono_ts = mono_ts
                escalation.state = EscalationState.ESCALATING
                self._track_states[escalation.track_id] = EscalationState.ESCALATING

                retry_event_id = f"{root_id}-esc-{escalation.retries_sent}"
                escalated_flags = _dedupe_flags(
                    [
                        *escalation.packet.weather_flags,
                        "escalation_no_ack",
                        f"escalation_retry_{escalation.retries_sent}",
                    ]
                )
                retry_packet = AlertPacket(
                    event_id=retry_event_id,
                    level=AlertLevel.L3_URGENT,
                    track_events=escalation.packet.track_events,
                    mono_ts=mono_ts,
                    wall_ts=effective_wall_ts,
                    crop_image=escalation.packet.crop_image,
                    clip_path=escalation.packet.clip_path,
                    weather_flags=escalated_flags,
                )

                artifacts = self._clip_writer.save_event(
                    retry_packet,
                    frame_id=frame_id,
                )
                clip_path = (
                    str(artifacts.clip_path)
                    if artifacts.clip_path is not None
                    else escalation.packet.clip_path
                )
                final_retry = replace(retry_packet, clip_path=clip_path)
                self._saved_artifacts[retry_event_id] = artifacts
                self._event_history[retry_event_id] = final_retry
                self._alias_to_root_event[retry_event_id] = root_id

                self._outbox.enqueue(
                    packet=final_retry,
                    mono_ts=mono_ts,
                    crop_path=(
                        str(artifacts.crop_path) if artifacts.crop_path is not None else None
                    ),
                    clip_path=final_retry.clip_path,
                    frame_id=frame_id,
                )
                emitted.append(final_retry)
                logger.warning(
                    "Escalated unacked alert %s -> %s (retry %d/%d)",
                    root_id,
                    retry_event_id,
                    escalation.retries_sent,
                    max_retries,
                    extra={"frame_id": frame_id},
                )
            else:
                self._active_escalations.pop(root_id, None)
                self._active_track_events.pop(escalation.track_id, None)
                escalation.state = EscalationState.COOLDOWN
                self._track_cooldown_until[escalation.track_id] = (
                    mono_ts + self._config.decision.track_cooldown_sec
                )
                self._track_states[escalation.track_id] = EscalationState.COOLDOWN
                logger.info(
                    "Escalation exhausted for %s (track_id=%d); entering COOLDOWN until %.2f",
                    root_id,
                    escalation.track_id,
                    self._track_cooldown_until[escalation.track_id],
                    extra={"frame_id": frame_id},
                )

        if emitted:
            self.flush_outbox(mono_ts=mono_ts, frame_id=frame_id)

        return emitted

    def flush_outbox(
        self,
        mono_ts: float,
        frame_id: int | None = None,
        batch_limit: int = 100,
    ) -> tuple[list[str], list[str]]:
        """Deliver queued light alerts first (L3 > L2, FIFO), then deferred video clips."""
        light_sent_ids: list[str] = []
        clip_delivered_ids: list[str] = []

        if not self._notifier.is_link_available():
            return light_sent_ids, clip_delivered_ids

        # Stage 1: light payloads ordered strictly by priority DESC, FIFO.
        for record in self._outbox.next_light_pending(limit=batch_limit):
            if not self._notifier.is_link_available():
                break
            packet = self._outbox.reconstruct_packet(record)
            if self._notifier.send_light(packet):
                self._outbox.mark_light_sent(record.event_id, mono_ts=mono_ts)
                if record.clip_path is None:
                    self._outbox.mark_delivered(record.event_id, mono_ts=mono_ts)
                light_sent_ids.append(record.event_id)
            else:
                self._outbox.record_attempt_error(
                    record.event_id,
                    mono_ts=mono_ts,
                    error="send_light returned False",
                )
                logger.warning(
                    "Light delivery failed for %s; remaining QUEUED",
                    record.event_id,
                    extra={"frame_id": frame_id},
                )
                break

        # Stage 2: full video clips when link has clip bandwidth.
        if self._notifier.has_clip_bandwidth():
            for record in self._outbox.next_clip_pending(limit=batch_limit):
                if not self._notifier.has_clip_bandwidth():
                    break
                if record.clip_path is None:
                    self._outbox.mark_delivered(record.event_id, mono_ts=mono_ts)
                    continue
                if not Path(record.clip_path).is_file():
                    self._outbox.mark_failed(
                        record.event_id,
                        mono_ts=mono_ts,
                        error=f"Clip file missing: {record.clip_path}",
                    )
                    continue
                if self._notifier.send_clip(record.event_id, record.clip_path):
                    self._outbox.mark_delivered(record.event_id, mono_ts=mono_ts)
                    clip_delivered_ids.append(record.event_id)
                else:
                    self._outbox.record_attempt_error(
                        record.event_id,
                        mono_ts=mono_ts,
                        error="send_clip returned False",
                    )
                    break

        return light_sent_ids, clip_delivered_ids

    def close(self) -> None:
        """Release owned resources (SQLite outbox connection)."""
        if self._owns_outbox:
            self._outbox.close()

    def __enter__(self) -> Stage5DecisionEngine:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
