"""Local Stage 2 parameters extending PreprocessConfig with defaults.

Any parameter not yet present in ``nrk_vision.core.config.PreprocessConfig`` is
configured here so algorithm logic stays free of hardcoded thresholds or timers.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Stage2Params:
    """Supplemental Stage 2 parameters with sensible defaults."""

    # AGC fire detection and contrast clamping
    fire_pixel_threshold: int = 245
    fire_area_ratio_threshold: float = 0.005
    agc_clamp_min: int = 20
    agc_clamp_max: int = 220

    # Frame stabilization & hurricane / critical shake detection
    stabilization_shift_px_threshold: float = 1.5
    max_stabilization_shift_px: float = 25.0
    critical_shake_px_threshold: float = 18.0
    phase_corr_min_response: float = 0.1

    # Weather classifier thresholds and hysteresis
    weather_hysteresis_frames: int = 3
    high_wind_shift_px_min: float = 4.0
    dirty_lens_laplacian_max: float = 15.0
    dirty_lens_static_spot_ratio_min: float = 0.02
    dirty_lens_static_spot_frames: int = 8
    dirty_lens_spot_dark_threshold: int = 25
    dirty_lens_spot_diff_max: float = 3.0
    heat_thermal_std_max: float = 12.0
    heat_thermal_range_max: float = 45.0
    heat_ambient_temp_c_min: float = 30.0
    precip_noise_ratio_min: float = 0.015
    precip_high_freq_diff_threshold: float = 20.0
    low_vis_contrast_max: float = 18.0
    low_vis_rgb_edge_density_max: float = 0.015
    low_vis_humidity_pct_min: float = 90.0

    # MOG2 motion gate, selective freeze, and background anomaly map
    mog2_detect_shadows: bool = False
    mog2_learning_rate: float = 0.02
    mog2_freeze_dilate_px: int = 4
    bg_anomaly_alpha: float = 0.02
    bg_anomaly_hot_threshold: float = 180.0
    static_mask_polygons: tuple[tuple[tuple[int, int], ...], ...] = ()

    # Geometry & tensor formatting
    calibration_path: str | None = None
    roi_velocity_lead_sec: float = 0.05
    tensor_channels: int = 1
