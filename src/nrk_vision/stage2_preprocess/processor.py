"""Main Stage 2 Preprocessing Layer orchestrator."""

from __future__ import annotations

import logging

import cv2
import numpy as np
from numpy.typing import NDArray

from nrk_vision.core.config import AppConfig, CaptureConfig, PreprocessConfig, RgbPipelineConfig
from nrk_vision.core.contracts import (
    FrameArray,
    FramePacket,
    PreprocessOutput,
    TensorArray,
    TrackFeedback,
)
from nrk_vision.core.enums import SensorStatus
from nrk_vision.stage2_preprocess.agc_stabilizer import AGCStabilizer, AGCStabilizeResult
from nrk_vision.stage2_preprocess.geometry import CameraCalibration, GeometryProjector
from nrk_vision.stage2_preprocess.motion_gate import MotionGate, MotionGateResult
from nrk_vision.stage2_preprocess.params import Stage2Params
from nrk_vision.stage2_preprocess.rgb_tiler import ModularRgbTiler, RgbTilerProtocol
from nrk_vision.stage2_preprocess.ring_buffer import OriginalRingBuffer
from nrk_vision.stage2_preprocess.weather import WeatherClassifier, WeatherMetrics

logger = logging.getLogger(__name__)


class Stage2Preprocessor:
    """Orchestrates Stage 2 preprocessing, weather mode detection, and MOG2 gating."""

    def __init__(
        self,
        config: AppConfig | PreprocessConfig,
        *,
        params: Stage2Params | None = None,
        calibration: CameraCalibration | None = None,
        ring_buffer: OriginalRingBuffer | None = None,
        static_mask: NDArray[np.bool_] | FrameArray | None = None,
        rgb_tiler: RgbTilerProtocol | None = None,
    ) -> None:
        if isinstance(config, AppConfig):
            self._config = config.preprocess
            capture_cfg = config.capture
            rgb_cfg = config.rgb_pipeline
        else:
            self._config = config
            capture_cfg = CaptureConfig()
            rgb_cfg = RgbPipelineConfig()

        self._rgb_config = rgb_cfg
        self._params = params or Stage2Params.from_config(self._config)
        if self._params.tensor_channels not in (1, 3):
            raise ValueError(
                f"tensor_channels must be 1 or 3, got {self._params.tensor_channels}."
            )

        self._ring_buffer = ring_buffer or OriginalRingBuffer(
            capacity=self._config.original_buffer_frames
        )
        self._geometry = GeometryProjector(
            config=self._config,
            calibration=calibration,
            params=self._params,
            capture_config=capture_cfg,
            rgb_config=rgb_cfg,
        )
        self._rgb_tiler: RgbTilerProtocol = rgb_tiler or ModularRgbTiler(rgb_cfg)
        self._agc = AGCStabilizer(params=self._params)
        self._weather = WeatherClassifier(params=self._params)
        self._motion_gate = MotionGate(
            config=self._config,
            params=self._params,
            static_mask=static_mask,
        )

        self._last_record_only: bool = False
        self._last_agc_result: AGCStabilizeResult | None = None
        self._last_weather_metrics: WeatherMetrics | None = None
        self._last_motion_result: MotionGateResult | None = None

    @property
    def ring_buffer(self) -> OriginalRingBuffer:
        """Thread-safe ring buffer retaining full-resolution original frames."""
        return self._ring_buffer

    @property
    def geometry(self) -> GeometryProjector:
        """Thermal-to-4K-RGB sparse ROI projector, inverse homography, and zone mask."""
        return self._geometry

    @property
    def rgb_tiler(self) -> RgbTilerProtocol:
        """Modular 4K RGB tiler configured via rgb_pipeline.tiling_mode."""
        return self._rgb_tiler

    @property
    def agc_stabilizer(self) -> AGCStabilizer:
        """Fire-glare AGC clamp and software shake stabilizer."""
        return self._agc

    @property
    def weather_classifier(self) -> WeatherClassifier:
        """6-mode weather classifier with hysteresis."""
        return self._weather

    @property
    def motion_gate(self) -> MotionGate:
        """MOG2 motion gate with selective freeze and mono_ts forced wakeup."""
        return self._motion_gate

    @property
    def last_record_only(self) -> bool:
        """True if the most recent frame triggered hurricane / critical-shake record_only mode."""
        return self._last_record_only

    @property
    def last_agc_result(self) -> AGCStabilizeResult | None:
        """Diagnostics from the most recent AGC/stabilization pass."""
        return self._last_agc_result

    @property
    def last_weather_metrics(self) -> WeatherMetrics | None:
        """Diagnostics from the most recent weather classification pass."""
        return self._last_weather_metrics

    @property
    def last_motion_result(self) -> MotionGateResult | None:
        """Diagnostics from the most recent MOG2 motion gate pass."""
        return self._last_motion_result

    def _prepare_native_tensor(self, frame_u8: FrameArray) -> TensorArray:
        """Pack thermal frame into native NCHW float32 tensor (640x512, no letterbox)."""
        target_w = self._config.tensor_width
        target_h = self._config.tensor_height
        h, w = frame_u8.shape[:2]

        if (w, h) != (target_w, target_h):
            resized = cv2.resize(
                frame_u8,
                (target_w, target_h),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            resized = frame_u8

        norm = (resized.astype(np.float32) * (1.0 / 255.0)).reshape(1, 1, target_h, target_w)
        if self._params.tensor_channels == 3:
            return np.repeat(norm, 3, axis=1)
        return np.ascontiguousarray(norm)

    def _resolve_synced_rgb(self, packet: FramePacket) -> FrameArray | None:
        if packet.rgb_sleeping or packet.rgb_frame is None:
            return None
        rgb_ts_raw = packet.metadata.get("rgb_mono_ts")
        if isinstance(rgb_ts_raw, (int, float)) and not isinstance(rgb_ts_raw, bool):
            is_synced, delta_ms = self._geometry.check_time_sync(
                thermal_mono_ts=packet.mono_ts,
                rgb_mono_ts=float(rgb_ts_raw),
            )
            if not is_synced:
                logger.warning(
                    "Dropping unsynchronized RGB frame (adjusted delta=%.2f ms > %.2f ms)",
                    delta_ms,
                    self._config.rgb_sync_tolerance_ms,
                    extra={"frame_id": packet.frame_id},
                )
                return None
        return packet.rgb_frame

    def process(
        self,
        packet: FramePacket,
        feedback: TrackFeedback | None = None,
    ) -> PreprocessOutput:
        """Process a Stage 1 FramePacket into a Stage 2 PreprocessOutput."""
        original_ref_id = self._ring_buffer.push(packet)
        candidate_boxes = feedback.candidate_boxes_xyxy if feedback is not None else ()

        # Skip heavy preprocessing during NUC shutter pause or frozen sensor stream.
        if packet.sensor_status in (SensorStatus.NUC_FREEZE, SensorStatus.STREAM_FROZEN):
            logger.debug(
                "Skipping Stage 2 compute due to sensor_status=%s",
                packet.sensor_status.value,
                extra={"frame_id": packet.frame_id},
            )
            return PreprocessOutput(
                frame_id=packet.frame_id,
                mono_ts=packet.mono_ts,
                tensor_thermal=None,
                motion_triggered=False,
                weather_mode=self._weather.current_mode,
                bg_anomaly_map=self._motion_gate.bg_anomaly_map,
                rgb_frame=None,
                roi_projector_ready=self._geometry.is_ready,
                original_ref_id=original_ref_id,
                daylight_phase=packet.daylight_phase,
                rgb_sleeping=packet.rgb_sleeping,
                fire_detected=False,
                candidate_boxes_xyxy=candidate_boxes,
            )

        synced_rgb = self._resolve_synced_rgb(packet)

        agc_result = self._agc.process(
            packet.thermal_frame,
            frame_id=packet.frame_id,
            enable_stabilization=True,
        )
        self._last_agc_result = agc_result
        self._last_record_only = agc_result.record_only

        weather_mode, weather_metrics = self._weather.classify(
            agc_result.frame,
            rgb_frame=synced_rgb,
            global_shift_px=agc_result.shift_magnitude,
            metadata=packet.metadata,
            frame_id=packet.frame_id,
        )
        self._last_weather_metrics = weather_metrics

        if agc_result.record_only:
            return PreprocessOutput(
                frame_id=packet.frame_id,
                mono_ts=packet.mono_ts,
                tensor_thermal=None,
                motion_triggered=False,
                weather_mode=weather_mode,
                bg_anomaly_map=self._motion_gate.bg_anomaly_map,
                rgb_frame=synced_rgb,
                roi_projector_ready=self._geometry.is_ready,
                original_ref_id=original_ref_id,
                daylight_phase=packet.daylight_phase,
                rgb_sleeping=packet.rgb_sleeping,
                fire_detected=agc_result.fire_detected,
                candidate_boxes_xyxy=candidate_boxes,
            )

        motion_result = self._motion_gate.update(
            agc_result.frame,
            mono_ts=packet.mono_ts,
            feedback=feedback,
            frame_id=packet.frame_id,
        )
        self._last_motion_result = motion_result

        tensor_thermal: TensorArray | None = None
        if motion_result.motion_triggered:
            tensor_thermal = self._prepare_native_tensor(motion_result.masked_frame)

        return PreprocessOutput(
            frame_id=packet.frame_id,
            mono_ts=packet.mono_ts,
            tensor_thermal=tensor_thermal,
            motion_triggered=motion_result.motion_triggered,
            weather_mode=weather_mode,
            bg_anomaly_map=motion_result.bg_anomaly_map,
            rgb_frame=synced_rgb,
            roi_projector_ready=self._geometry.is_ready,
            original_ref_id=original_ref_id,
            daylight_phase=packet.daylight_phase,
            rgb_sleeping=packet.rgb_sleeping,
            fire_detected=agc_result.fire_detected,
            candidate_boxes_xyxy=candidate_boxes,
        )
