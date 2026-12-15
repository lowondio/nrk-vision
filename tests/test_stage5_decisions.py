"""Unit tests for Stage 5: decision engine, clip writer, SQLite outbox, and notifier."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from nrk_vision.core.config import (
    AppConfig,
    CaptureConfig,
    DecisionConfig,
    TrackingConfig,
    WeatherProfileConfig,
)
from nrk_vision.core.contracts import AlertPacket, FrameArray, FramePacket, TrackEvent
from nrk_vision.core.enums import (
    AlertLevel,
    DetectionSource,
    DistanceSector,
    SensorStatus,
    TrackState,
    WeatherMode,
)
from nrk_vision.stage5_decisions import (
    BaseNotifier,
    ClipFrameProviderProtocol,
    ConsoleNotifier,
    EscalationState,
    OutboxStatus,
    Stage5DecisionEngine,
    StoreAndForwardOutbox,
)


class DummyFrameProvider:
    """In-memory frame provider conforming to ClipFrameProviderProtocol."""

    def __init__(self, frames: list[tuple[float, FrameArray]]) -> None:
        self._frames = frames

    def get_frames(
        self,
        start_mono_ts: float,
        end_mono_ts: float,
    ) -> Sequence[FramePacket | FrameArray]:
        return [
            frame
            for ts, frame in self._frames
            if start_mono_ts <= ts <= end_mono_ts
        ]


class DiskOrderCheckingNotifier(BaseNotifier):
    """Spy notifier verifying local event artifacts exist before send_light runs."""

    def __init__(self, storage_dir: Path) -> None:
        self._storage_dir = storage_dir
        self.verified_on_disk_before_send: list[str] = []
        self.sent_clips: list[tuple[str, str]] = []

    def is_link_available(self) -> bool:
        return True

    def send_light(self, packet: AlertPacket) -> bool:
        event_dir = self._storage_dir / packet.level.value / packet.event_id
        assert (event_dir / "metadata.json").is_file()
        assert (event_dir / "crop.png").is_file()
        assert packet.clip_path is not None
        assert Path(packet.clip_path).is_file()
        self.verified_on_disk_before_send.append(packet.event_id)
        return True

    def send_clip(self, event_id: str, clip_path: Path | str) -> bool:
        assert Path(clip_path).is_file()
        self.sent_clips.append((event_id, str(clip_path)))
        return True


def _make_config(
    tmp_path: Path,
    *,
    max_alerts_per_min: int = 6,
    track_cooldown_sec: float = 30.0,
    escalation_interval_sec: float = 15.0,
    escalation_max_retries: int = 3,
    alert_min_duration_sec: float = 1.5,
    group_urgent_min_size: int = 2,
) -> AppConfig:
    return AppConfig(
        capture=CaptureConfig(fps=10.0),
        tracking=TrackingConfig(
            t1_candidate_threshold=0.35,
            t2_verified_threshold=0.65,
            close_height_px=48,
            medium_height_px=22,
        ),
        decision=DecisionConfig(
            alert_min_duration_sec=alert_min_duration_sec,
            track_cooldown_sec=track_cooldown_sec,
            max_alerts_per_min=max_alerts_per_min,
            escalation_interval_sec=escalation_interval_sec,
            escalation_max_retries=escalation_max_retries,
            group_urgent_min_size=group_urgent_min_size,
            storage_dir=str(tmp_path / "alerts"),
            clip_pre_event_sec=2.0,
            clip_post_event_sec=2.0,
        ),
        weather_profiles={
            WeatherMode.NORMAL: WeatherProfileConfig(require_rgb_for_l2=False),
            WeatherMode.HEAT: WeatherProfileConfig(
                t2_offset=0.10,
                require_rgb_for_l2=True,
                weather_flag="low_contrast",
            ),
        },
    )


def _make_track(
    *,
    track_id: int = 1,
    state: TrackState = TrackState.VERIFIED,
    bbox_xyxy: tuple[float, float, float, float] = (10.0, 10.0, 30.0, 40.0),
    integral_score: float = 0.85,
    source: DetectionSource = DetectionSource.THERMAL,
    azimuth_deg: float = 5.5,
    distance_sector: DistanceSector = DistanceSector.MEDIUM,
    duration_sec: float = 2.5,
    group_size: int = 1,
    flags: tuple[str, ...] = (),
) -> TrackEvent:
    return TrackEvent(
        track_id=track_id,
        state=state,
        bbox_xyxy=bbox_xyxy,
        integral_score=integral_score,
        source=source,
        azimuth_deg=azimuth_deg,
        distance_sector=distance_sector,
        duration_sec=duration_sec,
        group_size=group_size,
        flags=flags,
    )


def _make_synthetic_frames(count: int = 5, start_ts: float = 9.0) -> list[tuple[float, FrameArray]]:
    frames: list[tuple[float, FrameArray]] = []
    for idx in range(count):
        frame = np.full((64, 80), fill_value=40 + idx * 15, dtype=np.uint8)
        frame[10:40, 10:30] = 220
        frames.append((start_ts + idx * 0.5, frame))
    return frames


def test_classification_all_four_levels(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    notifier = ConsoleNotifier(link_available=True)

    with Stage5DecisionEngine(config=cfg, notifier=notifier) as engine:
        # L0_LOG: verified event with low integral_score (< T2=0.65)
        low_score_track = _make_track(track_id=1, integral_score=0.50, duration_sec=3.0)
        assert engine.classify_event(low_score_track) == AlertLevel.L0_LOG

        # L0_LOG: verified high score but duration below alert_min_duration_sec (not close/group)
        short_track = _make_track(track_id=2, integral_score=0.80, duration_sec=0.5)
        assert engine.classify_event(short_track) == AlertLevel.L0_LOG

        # L1_SILENT: unconfirmed candidate
        candidate_track = _make_track(track_id=3, state=TrackState.CANDIDATE, integral_score=0.85)
        assert engine.classify_event(candidate_track) == AlertLevel.L1_SILENT

        # L1_SILENT: HEAT mode without RGB confirmation (thermal only)
        heat_thermal_track = _make_track(
            track_id=4,
            integral_score=0.90,
            source=DetectionSource.THERMAL,
        )
        assert (
            engine.classify_event(heat_thermal_track, weather_mode=WeatherMode.HEAT)
            == AlertLevel.L1_SILENT
        )

        # HEAT mode WITH RGB confirmation (FUSED) reaches L2_ALERT when >= T2+offset (0.75)
        heat_fused_track = _make_track(
            track_id=5,
            integral_score=0.85,
            source=DetectionSource.FUSED,
        )
        assert (
            engine.classify_event(heat_fused_track, weather_mode=WeatherMode.HEAT)
            == AlertLevel.L2_ALERT
        )

        # L1_SILENT: DEGRADED sensor status
        degraded_track = _make_track(track_id=6, integral_score=0.95)
        assert (
            engine.classify_event(degraded_track, sensor_status=SensorStatus.DEGRADED)
            == AlertLevel.L1_SILENT
        )

        # L1_SILENT: unconfirmed smoke / far unverified flag
        smoke_track = _make_track(track_id=7, flags=("smoke_unconfirmed",))
        assert engine.classify_event(smoke_track) == AlertLevel.L1_SILENT

        # L2_ALERT: verified person, score >= T2, duration >= N
        l2_track = _make_track(track_id=8, integral_score=0.80, duration_sec=2.0)
        assert engine.classify_event(l2_track) == AlertLevel.L2_ALERT

        # L3_URGENT: CLOSE distance sector
        close_track = _make_track(
            track_id=9,
            integral_score=0.80,
            distance_sector=DistanceSector.CLOSE,
        )
        assert engine.classify_event(close_track) == AlertLevel.L3_URGENT

        # L3_URGENT: large bbox height >= close_height_px (48)
        large_bbox_track = _make_track(
            track_id=10,
            integral_score=0.80,
            bbox_xyxy=(5.0, 5.0, 35.0, 60.0),
            distance_sector=DistanceSector.MEDIUM,
        )
        assert engine.classify_event(large_bbox_track) == AlertLevel.L3_URGENT

        # L3_URGENT: group of people (group_size >= 2)
        group_track = _make_track(
            track_id=11,
            integral_score=0.80,
            distance_sector=DistanceSector.MEDIUM,
            group_size=3,
        )
        assert engine.classify_event(group_track) == AlertLevel.L3_URGENT


def test_mandatory_local_save_before_send_and_when_offline(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    frames = _make_synthetic_frames(count=6, start_ts=8.5)
    provider = DummyFrameProvider(frames)
    assert isinstance(provider, ClipFrameProviderProtocol)

    # Case 1: Radio link disabled -> artifacts must still be written locally to disk.
    offline_notifier = ConsoleNotifier(link_available=False)
    with Stage5DecisionEngine(
        config=cfg,
        notifier=offline_notifier,
        frame_provider=provider,
    ) as engine:
        track = _make_track(track_id=10, integral_score=0.82, duration_sec=2.0)
        packet = engine.process_event(
            event=track,
            mono_ts=10.0,
            wall_ts=1700000010.0,
            source_frame=frames[2][1],
            frame_id=42,
        )
        assert packet is not None
        assert packet.level == AlertLevel.L2_ALERT
        assert len(offline_notifier.sent_light_packets) == 0

        artifacts = engine.get_saved_artifacts(packet.event_id)
        assert artifacts is not None
        assert artifacts.metadata_path.is_file()
        assert artifacts.crop_path is not None and artifacts.crop_path.is_file()
        assert artifacts.clip_path is not None and artifacts.clip_path.is_file()
        assert artifacts.clip_path.suffix in {".mp4", ".avi"}

        metadata = json.loads(artifacts.metadata_path.read_text(encoding="utf-8"))
        assert metadata["event_id"] == packet.event_id
        assert metadata["level"] == AlertLevel.L2_ALERT.value
        assert metadata["frame_id"] == 42
        assert metadata["track_events"][0]["track_id"] == 10

        # L0_LOG is also saved locally, never enqueued or sent.
        l0_packet = engine.process_event(
            event=_make_track(track_id=11, integral_score=0.45),
            mono_ts=10.5,
            wall_ts=1700000010.5,
            source_frame=frames[2][1],
            frame_id=43,
        )
        assert l0_packet is not None
        assert l0_packet.level == AlertLevel.L0_LOG
        l0_artifacts = engine.get_saved_artifacts(l0_packet.event_id)
        assert l0_artifacts is not None and l0_artifacts.metadata_path.is_file()
        assert engine.outbox.get(l0_packet.event_id) is None

    # Case 2: Radio link enabled -> verify files exist on disk BEFORE send_light is invoked.
    cfg_online = _make_config(tmp_path / "online")
    spy_notifier = DiskOrderCheckingNotifier(Path(cfg_online.decision.storage_dir))
    with Stage5DecisionEngine(
        config=cfg_online,
        notifier=spy_notifier,
        frame_provider=provider,
    ) as engine:
        packet = engine.process_event(
            event=_make_track(track_id=20, integral_score=0.90),
            mono_ts=10.0,
            wall_ts=1700000010.0,
            source_frame=frames[2][1],
            frame_id=50,
        )
        assert packet is not None
        assert spy_notifier.verified_on_disk_before_send == [packet.event_id]
        assert len(spy_notifier.sent_clips) == 1


def test_store_and_forward_sqlite_priority_and_two_stage_delivery(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    frames = _make_synthetic_frames(count=5, start_ts=9.0)
    provider = DummyFrameProvider(frames)
    notifier = ConsoleNotifier(link_available=False, clip_bandwidth_available=False)

    with Stage5DecisionEngine(
        config=cfg,
        notifier=notifier,
        frame_provider=provider,
    ) as engine:
        # Enqueue L2 (#1), L2 (#2), then L3 (#3) while link is down.
        p_l2_first = engine.process_event(
            event=_make_track(track_id=1, integral_score=0.80, duration_sec=2.0),
            mono_ts=10.0,
            source_frame=frames[1][1],
        )
        p_l2_second = engine.process_event(
            event=_make_track(track_id=2, integral_score=0.82, duration_sec=2.0),
            mono_ts=10.2,
            source_frame=frames[1][1],
        )
        p_l3_urgent = engine.process_event(
            event=_make_track(
                track_id=3,
                integral_score=0.92,
                distance_sector=DistanceSector.CLOSE,
            ),
            mono_ts=10.4,
            source_frame=frames[1][1],
        )
        assert p_l2_first is not None and p_l2_first.level == AlertLevel.L2_ALERT
        assert p_l2_second is not None and p_l2_second.level == AlertLevel.L2_ALERT
        assert p_l3_urgent is not None and p_l3_urgent.level == AlertLevel.L3_URGENT

        assert len(notifier.sent_light_packets) == 0
        counts = engine.outbox.count_by_status()
        assert counts[OutboxStatus.QUEUED] == 3

        # Restore radio link for light packets only (clip bandwidth still constrained).
        notifier.set_link_available(True)
        light_ids, clip_ids = engine.flush_outbox(mono_ts=12.0)

        # Strict priority: L3_URGENT first, then L2_ALERT in FIFO order.
        assert light_ids == [p_l3_urgent.event_id, p_l2_first.event_id, p_l2_second.event_id]
        assert clip_ids == []
        assert [p.event_id for p in notifier.sent_light_packets] == [
            p_l3_urgent.event_id,
            p_l2_first.event_id,
            p_l2_second.event_id,
        ]
        assert engine.outbox.count_by_status()[OutboxStatus.LIGHT_SENT] == 3

        # Now enable full clip bandwidth -> stage 2 uploads clips in same priority order.
        notifier.set_clip_bandwidth_available(True)
        light_ids_2, clip_ids_2 = engine.flush_outbox(mono_ts=15.0)
        assert light_ids_2 == []
        assert clip_ids_2 == [p_l3_urgent.event_id, p_l2_first.event_id, p_l2_second.event_id]
        assert engine.outbox.count_by_status()[OutboxStatus.DELIVERED] == 3

        db_path = engine.outbox.db_path

    # Verify SQLite persistence across reopening the database file.
    with StoreAndForwardOutbox(db_path) as reopened:
        records = reopened.list_records(status=OutboxStatus.DELIVERED)
        assert len(records) == 3
        assert records[0].event_id == p_l3_urgent.event_id
        assert records[0].level == AlertLevel.L3_URGENT
        assert records[0].light_payload["azimuth_deg"] == 5.5


def test_antispam_per_track_cooldown_and_global_rate_limit(tmp_path: Path) -> None:
    cfg = _make_config(
        tmp_path,
        max_alerts_per_min=3,
        track_cooldown_sec=30.0,
    )
    notifier = ConsoleNotifier(link_available=True)

    with Stage5DecisionEngine(config=cfg, notifier=notifier) as engine:
        # 20 rapid calls for the same track_id -> only the 1st emits an alert.
        emitted_same_track = []
        for idx in range(20):
            pkt = engine.process_event(
                event=_make_track(track_id=100, integral_score=0.85, duration_sec=2.0),
                mono_ts=10.0 + idx * 0.5,
            )
            if pkt is not None:
                emitted_same_track.append(pkt)

        assert len(emitted_same_track) == 1
        assert len(notifier.sent_light_packets) == 1

        # Distinct tracks hit global max_alerts_per_min=3 (1 already sent at t=10.0).
        p2 = engine.process_event(
            event=_make_track(track_id=101, integral_score=0.85, duration_sec=2.0),
            mono_ts=12.0,
        )
        p3 = engine.process_event(
            event=_make_track(track_id=102, integral_score=0.85, duration_sec=2.0),
            mono_ts=14.0,
        )
        p4_blocked = engine.process_event(
            event=_make_track(track_id=103, integral_score=0.85, duration_sec=2.0),
            mono_ts=16.0,
        )
        p5_blocked = engine.process_event(
            event=_make_track(
                track_id=104,
                integral_score=0.95,
                distance_sector=DistanceSector.CLOSE,
            ),
            mono_ts=18.0,
        )
        assert p2 is not None
        assert p3 is not None
        assert p4_blocked is None
        assert p5_blocked is None
        assert len(notifier.sent_light_packets) == 3

        # Once 60s window passes after t=10.0 (at t=70.5), global budget reopens.
        p6_allowed = engine.process_event(
            event=_make_track(track_id=105, integral_score=0.85, duration_sec=2.0),
            mono_ts=70.5,
        )
        assert p6_allowed is not None
        assert len(notifier.sent_light_packets) == 4


def test_escalation_without_ack_transitions_to_cooldown_and_feedback_logging(
    tmp_path: Path,
) -> None:
    cfg = _make_config(
        tmp_path,
        track_cooldown_sec=40.0,
        escalation_interval_sec=10.0,
        escalation_max_retries=2,
    )
    notifier = ConsoleNotifier(link_available=True)

    with Stage5DecisionEngine(config=cfg, notifier=notifier) as engine:
        # Track 1: L2 alert with NO operator response -> 2 retries escalated to L3 -> COOLDOWN.
        initial = engine.process_event(
            event=_make_track(track_id=1, integral_score=0.80, duration_sec=2.0),
            mono_ts=10.0,
            wall_ts=1700000010.0,
        )
        assert initial is not None
        assert initial.level == AlertLevel.L2_ALERT
        assert engine.get_track_state(1, mono_ts=10.0) == EscalationState.WAITING_ACK

        # Too early (dt=5s < 10s) -> no escalation yet.
        assert engine.tick_escalations(mono_ts=15.0) == []

        # Retry 1 at t=20.0 -> escalated to L3_URGENT.
        esc1 = engine.tick_escalations(mono_ts=20.0)
        assert len(esc1) == 1
        assert esc1[0].level == AlertLevel.L3_URGENT
        assert "escalation_no_ack" in esc1[0].weather_flags
        assert engine.get_track_state(1, mono_ts=20.0) == EscalationState.ESCALATING

        # Retry 2 at t=30.0 -> escalated to L3_URGENT (max_retries=2 reached).
        esc2 = engine.tick_escalations(mono_ts=30.0)
        assert len(esc2) == 1
        assert esc2[0].level == AlertLevel.L3_URGENT

        # Next interval at t=40.0 -> no 3rd retry; enters COOLDOWN (until 40 + 40 = 80).
        esc3 = engine.tick_escalations(mono_ts=40.0)
        assert esc3 == []
        assert engine.get_track_state(1, mono_ts=45.0) == EscalationState.COOLDOWN
        assert engine.active_escalations == {}

        # Track 1 remains blocked during cooldown (t=60.0), unblocked after cooldown (t=81.0).
        assert (
            engine.process_event(
                event=_make_track(track_id=1, integral_score=0.90, duration_sec=3.0),
                mono_ts=60.0,
            )
            is None
        )
        after_cd = engine.process_event(
            event=_make_track(track_id=1, integral_score=0.90, duration_sec=3.0),
            mono_ts=81.0,
        )
        assert after_cd is not None

        # Operator confirms after_cd -> logged as "confirmed" + COOLDOWN.
        assert engine.ack_operator(
            event_id=after_cd.event_id,
            confirmed=True,
            mono_ts=82.0,
            wall_ts=1700000082.0,
            notes="verified person",
        )
        assert engine.get_track_state(1, mono_ts=85.0) == EscalationState.COOLDOWN
        assert after_cd.event_id not in engine.active_escalations

        # Track 2: L2 alert rejected by operator -> logged as "rejected" + COOLDOWN.
        track2_pkt = engine.process_event(
            event=_make_track(track_id=2, integral_score=0.78, duration_sec=2.0),
            mono_ts=90.0,
            wall_ts=1700000090.0,
        )
        assert track2_pkt is not None
        assert engine.ack_operator(
            event_id=track2_pkt.event_id,
            confirmed=False,
            mono_ts=92.0,
            wall_ts=1700000092.0,
            notes="false positive warm rock",
        )
        assert engine.get_track_state(2, mono_ts=95.0) == EscalationState.COOLDOWN

        # Verify feedback JSONL log contains both confirmed and rejected records.
        feedback = engine.clip_writer.read_feedback()
        assert len(feedback) == 2
        assert feedback[0].event_id == after_cd.event_id
        assert feedback[0].status == "confirmed"
        assert feedback[0].track_ids == (1,)
        assert feedback[1].event_id == track2_pkt.event_id
        assert feedback[1].status == "rejected"
        assert feedback[1].track_ids == (2,)
