"""Pydantic v2 configuration schema and YAML loader for NRK Thermal Vision."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from nrk_vision.core.enums import WeatherMode


class ReplayConfig(BaseModel):
    """Configuration for offline/simulated Stage 1 replay."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["deterministic", "realtime"] = "deterministic"
    thermal_source: str | None = None
    rgb_source: str | None = None
    loop: bool = False
    start_mono_ts: float = Field(default=0.0, ge=0.0)
    start_wall_ts: float = Field(default=1700000000.0, ge=0.0)
    nuc_freeze_ranges: list[tuple[int, int]] = Field(default_factory=list)

    @field_validator("nuc_freeze_ranges")
    @classmethod
    def _validate_nuc_freeze_ranges(
        cls, ranges: list[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        for start, end in ranges:
            if start < 0 or end < start:
                raise ValueError(
                    f"Invalid NUC freeze range ({start}, {end}): expected 0 <= start <= end."
                )
        return ranges


class CaptureConfig(BaseModel):
    """Stage 1 sensor capture and health guard settings."""

    model_config = ConfigDict(extra="forbid")

    fps: float = Field(default=30.0, gt=0.0)
    thermal_width: int = Field(default=640, gt=0)
    thermal_height: int = Field(default=512, gt=0)
    thermal_fov_h_deg: float = Field(default=46.2, gt=0.0, le=180.0)
    thermal_fov_v_deg: float = Field(default=37.7, gt=0.0, le=180.0)
    rgb_fov_h_deg: float = Field(default=86.0, gt=0.0, le=180.0)
    rgb_enabled: bool = True
    nuc_freeze_max_sec: float = Field(default=2.0, gt=0.0)
    stream_frozen_timeout_sec: float = Field(default=5.0, gt=0.0)
    reconnect_base_delay_sec: float = Field(default=0.5, gt=0.0)
    reconnect_max_delay_sec: float = Field(default=10.0, gt=0.0)
    replay: ReplayConfig = Field(default_factory=ReplayConfig)

    @model_validator(mode="after")
    def _validate_capture_timers(self) -> CaptureConfig:
        if self.reconnect_max_delay_sec < self.reconnect_base_delay_sec:
            raise ValueError(
                "reconnect_max_delay_sec must be greater than or equal to reconnect_base_delay_sec."
            )
        if self.stream_frozen_timeout_sec < self.nuc_freeze_max_sec:
            raise ValueError(
                "stream_frozen_timeout_sec must be greater than or equal to nuc_freeze_max_sec."
            )
        return self


class QueueConfig(BaseModel):
    """Inter-stage drop-oldest queue capacities (strictly bounded 1..2)."""

    model_config = ConfigDict(extra="forbid")

    maxsize: int = Field(default=2, ge=1, le=2)
    capture_to_preprocess: int = Field(default=2, ge=1, le=2)
    preprocess_to_detection: int = Field(default=2, ge=1, le=2)
    detection_to_tracking: int = Field(default=2, ge=1, le=2)
    tracking_to_decision: int = Field(default=2, ge=1, le=2)
    tracking_to_preprocess_feedback: int = Field(default=1, ge=1, le=2)


class PreprocessConfig(BaseModel):
    """Stage 2 preprocessing, sync, MOG2 gate, and ROI projection parameters."""

    model_config = ConfigDict(extra="forbid")

    forced_wakeup_sec: float = Field(default=1.8, gt=0.0)
    rgb_sync_tolerance_ms: float = Field(default=65.0, gt=0.0)
    sensor_offset_ms: float = 0.0
    roi_padding_ratio: float = Field(default=0.30, ge=0.0, le=1.0)
    original_buffer_frames: int = Field(default=120, ge=1)
    mog2_history: int = Field(default=300, ge=1)
    mog2_var_threshold: float = Field(default=16.0, gt=0.0)
    mog2_min_motion_area_px: int = Field(default=36, ge=1)
    tensor_width: int = Field(default=640, gt=0)
    tensor_height: int = Field(default=512, gt=0)

    # AGC fire detection and contrast clamping
    fire_pixel_threshold: int = Field(default=245, ge=0, le=255)
    fire_area_ratio_threshold: float = Field(default=0.005, ge=0.0, le=1.0)
    agc_clamp_min: int = Field(default=20, ge=0, le=255)
    agc_clamp_max: int = Field(default=220, ge=0, le=255)

    # Frame stabilization & hurricane / critical shake detection
    stabilization_shift_px_threshold: float = Field(default=1.5, ge=0.0)
    max_stabilization_shift_px: float = Field(default=25.0, gt=0.0)
    critical_shake_px_threshold: float = Field(default=18.0, gt=0.0)
    phase_corr_min_response: float = Field(default=0.1, ge=0.0, le=1.0)

    # Weather classifier thresholds and hysteresis
    weather_hysteresis_frames: int = Field(default=3, ge=1)
    high_wind_shift_px_min: float = Field(default=4.0, gt=0.0)
    dirty_lens_laplacian_max: float = Field(default=15.0, ge=0.0)
    dirty_lens_static_spot_ratio_min: float = Field(default=0.02, ge=0.0, le=1.0)
    dirty_lens_static_spot_frames: int = Field(default=8, ge=1)
    dirty_lens_spot_dark_threshold: int = Field(default=25, ge=0, le=255)
    dirty_lens_spot_diff_max: float = Field(default=3.0, ge=0.0)
    heat_thermal_std_max: float = Field(default=12.0, ge=0.0)
    heat_thermal_range_max: float = Field(default=45.0, ge=0.0)
    heat_ambient_temp_c_min: float = 30.0
    precip_noise_ratio_min: float = Field(default=0.015, ge=0.0, le=1.0)
    precip_high_freq_diff_threshold: float = Field(default=20.0, ge=0.0)
    low_vis_contrast_max: float = Field(default=18.0, ge=0.0)
    low_vis_rgb_edge_density_max: float = Field(default=0.015, ge=0.0, le=1.0)
    low_vis_humidity_pct_min: float = Field(default=90.0, ge=0.0, le=100.0)

    # MOG2 motion gate, selective freeze, and background anomaly map
    mog2_detect_shadows: bool = False
    mog2_learning_rate: float = Field(default=0.02, ge=0.0, le=1.0)
    mog2_freeze_dilate_px: int = Field(default=4, ge=0)
    bg_anomaly_alpha: float = Field(default=0.02, gt=0.0, le=1.0)
    bg_anomaly_hot_threshold: float = Field(default=180.0, ge=0.0, le=255.0)
    static_mask_polygons: tuple[tuple[tuple[int, int], ...], ...] = ()

    # Geometry & tensor formatting
    calibration_path: str | None = None
    roi_velocity_lead_sec: float = Field(default=0.05, ge=0.0)
    tensor_channels: Literal[1, 3] = 1

    @model_validator(mode="after")
    def _validate_preprocess_bounds(self) -> PreprocessConfig:
        if self.agc_clamp_max <= self.agc_clamp_min:
            raise ValueError("agc_clamp_max must be strictly greater than agc_clamp_min.")
        return self


class DetectionConfig(BaseModel):
    """Stage 3 thermal/RGB detector configuration."""

    model_config = ConfigDict(extra="forbid")

    thermal_model_path: str = "models/thermal_yolo.engine"
    rgb_model_path: str = "models/rgb_yolo.engine"
    thermal_conf_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    rgb_conf_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    nms_iou_threshold: float = Field(default=0.45, gt=0.0, le=1.0)
    rgb_periodic_check_sec: float = Field(default=10.0, gt=0.0)
    rgb_roi_trigger_max_height_px: int = Field(default=24, ge=1)
    device: str = "cpu"
    precision: Literal["fp32", "fp16", "int8"] = "fp32"


class TrackingConfig(BaseModel):
    """Stage 4 tracking, verification thresholds (T1, T2), and retention timers."""

    model_config = ConfigDict(extra="forbid")

    t1_candidate_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    t2_verified_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    confirm_frames_n: int = Field(default=5, ge=1)
    lost_hold_sec: float = Field(default=3.0, gt=0.0)
    nuc_hold_extra_sec: float = Field(default=2.0, ge=0.0)
    close_height_px: int = Field(default=48, ge=1)
    medium_height_px: int = Field(default=22, ge=1)

    @model_validator(mode="after")
    def _validate_tracking_thresholds(self) -> TrackingConfig:
        if self.t2_verified_threshold < self.t1_candidate_threshold:
            raise ValueError(
                "t2_verified_threshold (T2) must be greater than or equal to "
                "t1_candidate_threshold (T1)."
            )
        if self.close_height_px <= self.medium_height_px:
            raise ValueError("close_height_px must be strictly greater than medium_height_px.")
        return self


class DecisionConfig(BaseModel):
    """Stage 5 alert classification, cooldown, escalation, and clip storage settings."""

    model_config = ConfigDict(extra="forbid")

    alert_min_duration_sec: float = Field(default=1.5, gt=0.0)
    track_cooldown_sec: float = Field(default=30.0, gt=0.0)
    max_alerts_per_min: int = Field(default=6, ge=1)
    escalation_interval_sec: float = Field(default=15.0, gt=0.0)
    escalation_max_retries: int = Field(default=3, ge=1)
    group_urgent_min_size: int = Field(default=2, ge=2)
    storage_dir: str = "outputs/alerts"
    clip_pre_event_sec: float = Field(default=3.0, gt=0.0)
    clip_post_event_sec: float = Field(default=5.0, gt=0.0)


class WeatherProfileConfig(BaseModel):
    """Per-weather-mode weighting and verification adjustments."""

    model_config = ConfigDict(extra="forbid")

    thermal_weight: float = Field(default=0.70, ge=0.0, le=1.0)
    rgb_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    t1_offset: float = 0.0
    t2_offset: float = 0.0
    confirm_frames_multiplier: float = Field(default=1.0, gt=0.0)
    require_rgb_for_l2: bool = False
    enable_stabilization: bool = False
    weather_flag: str | None = None


class AppConfig(BaseModel):
    """Root validated application configuration."""

    model_config = ConfigDict(extra="forbid")

    version: str = "1.0"
    profile: str = "default"
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    queues: QueueConfig = Field(default_factory=QueueConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    decision: DecisionConfig = Field(default_factory=DecisionConfig)
    weather_profiles: dict[WeatherMode, WeatherProfileConfig] = Field(default_factory=dict)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of YAML config: {path}")
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(
    base_path: str | Path,
    profile_path: str | Path | None = None,
    weather_profiles_path: str | Path | None = None,
) -> AppConfig:
    """Load and validate AppConfig by deep-merging base, weather profiles, and profile YAML."""
    base_file = Path(base_path)
    merged = _read_yaml(base_file)

    if weather_profiles_path is not None:
        weather_data = _read_yaml(Path(weather_profiles_path))
        merged = _deep_merge(merged, weather_data)
    else:
        sibling_weather = base_file.parent / "weather_profiles.yaml"
        if sibling_weather.is_file():
            merged = _deep_merge(merged, _read_yaml(sibling_weather))

    if profile_path is not None:
        merged = _deep_merge(merged, _read_yaml(Path(profile_path)))

    return AppConfig.model_validate(merged)
