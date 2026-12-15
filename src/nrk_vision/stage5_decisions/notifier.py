"""Operator notification channel abstractions and console/log simulator."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

from nrk_vision.core.contracts import AlertPacket


class BaseNotifier(ABC):
    """Abstract transport interface for two-stage alert delivery to operator console."""

    @abstractmethod
    def is_link_available(self) -> bool:
        """Return True when the radio/telemetry link can transmit light alert packets."""

    @abstractmethod
    def send_light(self, packet: AlertPacket) -> bool:
        """Send a lightweight alert packet (metadata, azimuth, score, level, crop)."""

    @abstractmethod
    def send_clip(self, event_id: str, clip_path: Path | str) -> bool:
        """Upload the full event video clip as the second delivery stage."""

    def has_clip_bandwidth(self) -> bool:
        """Return True when sufficient link bandwidth is available for full clip upload."""
        return self.is_link_available()


class ConsoleNotifier(BaseNotifier):
    """Logging-based operator console simulator with programmable link toggles."""

    def __init__(
        self,
        link_available: bool = True,
        clip_bandwidth_available: bool = True,
        logger_name: str | None = None,
    ) -> None:
        self._link_available = link_available
        self._clip_bandwidth_available = clip_bandwidth_available
        self._logger = logging.getLogger(logger_name or __name__)
        self._sent_light_packets: list[AlertPacket] = []
        self._sent_clips: list[tuple[str, str]] = []

    @property
    def sent_light_packets(self) -> tuple[AlertPacket, ...]:
        """Immutable snapshot of transmitted light alert packets in send order."""
        return tuple(self._sent_light_packets)

    @property
    def sent_clips(self) -> tuple[tuple[str, str], ...]:
        """Immutable snapshot of transmitted (event_id, clip_path) tuples."""
        return tuple(self._sent_clips)

    def set_link_available(self, available: bool) -> None:
        """Programmatically enable or disable the simulated radio link."""
        self._link_available = available
        self._logger.info(
            "ConsoleNotifier radio link state changed: available=%s",
            available,
            extra={"frame_id": None},
        )

    def set_clip_bandwidth_available(self, available: bool) -> None:
        """Programmatically enable or disable high-bandwidth clip uploads."""
        self._clip_bandwidth_available = available
        self._logger.info(
            "ConsoleNotifier clip bandwidth state changed: available=%s",
            available,
            extra={"frame_id": None},
        )

    def is_link_available(self) -> bool:
        """Return current simulated radio link status."""
        return self._link_available

    def has_clip_bandwidth(self) -> bool:
        """Return True only when both radio link and clip bandwidth are enabled."""
        return self._link_available and self._clip_bandwidth_available

    def send_light(self, packet: AlertPacket) -> bool:
        """Log lightweight alert packet to operator console if link is available."""
        if not self.is_link_available():
            self._logger.warning(
                "Radio link unavailable; light alert %s (%s) not sent",
                packet.event_id,
                packet.level.value,
                extra={"frame_id": None},
            )
            return False

        primary = packet.track_events[0] if packet.track_events else None
        azimuth = f"{primary.azimuth_deg:.1f}deg" if primary is not None else "n/a"
        score = f"{primary.integral_score:.2f}" if primary is not None else "n/a"
        sector = primary.distance_sector.value if primary is not None else "n/a"
        group_size = primary.group_size if primary is not None else 0

        self._logger.warning(
            "[OPERATOR ALERT] event=%s level=%s azimuth=%s sector=%s score=%s "
            "group=%d flags=%s has_crop=%s",
            packet.event_id,
            packet.level.value,
            azimuth,
            sector,
            score,
            group_size,
            ",".join(packet.weather_flags) if packet.weather_flags else "none",
            packet.crop_image is not None,
            extra={"frame_id": None},
        )
        self._sent_light_packets.append(packet)
        return True

    def send_clip(self, event_id: str, clip_path: Path | str) -> bool:
        """Log full video clip transfer if link and bandwidth are available."""
        if not self.has_clip_bandwidth():
            self._logger.warning(
                "Clip bandwidth unavailable; clip for event %s deferred",
                event_id,
                extra={"frame_id": None},
            )
            return False

        path = Path(clip_path)
        if not path.is_file():
            self._logger.error(
                "Cannot send clip for event %s: file does not exist (%s)",
                event_id,
                path,
                extra={"frame_id": None},
            )
            return False

        self._logger.info(
            "[OPERATOR CLIP] event=%s path=%s size_bytes=%d",
            event_id,
            path,
            path.stat().st_size,
            extra={"frame_id": None},
        )
        self._sent_clips.append((event_id, str(path)))
        return True
