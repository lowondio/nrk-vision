"""Local Stage 2 parameters extending PreprocessConfig with defaults.

Any parameter not yet present in ``nrk_vision.core.config.PreprocessConfig`` is
configured here so algorithm logic stays free of hardcoded thresholds or timers.
"""

from __future__ import annotations

from dataclasses import dataclass

from nrk_vision.core.config import PreprocessConfig
from nrk_vision.core.enums import WeatherMode

_ALL_CLASSIFIABLE_WEATHER_MODES: frozenset[WeatherMode] = frozenset(
    {
        WeatherMode.HIGH_WIND,
        WeatherMode.DIRTY_LENS,
        WeatherMode.PRECIPITATION,
        WeatherMode.LOW_VISIBILITY,
        WeatherMode.HEAT,
    }
)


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

    # Weather classifier enable/disable controls, thresholds, and hysteresis
    weather_classification_enabled: bool = True
    weather_forced_mode: WeatherMode | None = None
    weather_enabled_modes: frozenset[WeatherMode] = _ALL_CLASSIFIABLE_WEATHER_MODES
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

    @classmethod
    def from_config(cls, cfg: PreprocessConfig) -> Stage2Params:
        """Build Stage2Params by transferring all supplemental fields from PreprocessConfig."""
        enabled_modes = frozenset(
            mode
            for mode, is_enabled in cfg.weather_enabled_modes.items()
            if is_enabled and mode is not WeatherMode.NORMAL
        )
        return cls(
            fire_pixel_threshold=cfg.fire_pixel_threshold,
            fire_area_ratio_threshold=cfg.fire_area_ratio_threshold,
            agc_clamp_min=cfg.agc_clamp_min,
            agc_clamp_max=cfg.agc_clamp_max,
            stabilization_shift_px_threshold=cfg.stabilization_shift_px_threshold,
            max_stabilization_shift_px=cfg.max_stabilization_shift_px,
            critical_shake_px_threshold=cfg.critical_shake_px_threshold,
            phase_corr_min_response=cfg.phase_corr_min_response,
            weather_classification_enabled=cfg.weather_classification_enabled,
            weather_forced_mode=cfg.weather_forced_mode,
            weather_enabled_modes=enabled_modes,
            weather_hysteresis_frames=cfg.weather_hysteresis_frames,
            high_wind_shift_px_min=cfg.high_wind_shift_px_min,
            dirty_lens_laplacian_max=cfg.dirty_lens_laplacian_max,
            dirty_lens_static_spot_ratio_min=cfg.dirty_lens_static_spot_ratio_min,
            dirty_lens_static_spot_frames=cfg.dirty_lens_static_spot_frames,
            dirty_lens_spot_dark_threshold=cfg.dirty_lens_spot_dark_threshold,
            dirty_lens_spot_diff_max=cfg.dirty_lens_spot_diff_max,
            heat_thermal_std_max=cfg.heat_thermal_std_max,
            heat_thermal_range_max=cfg.heat_thermal_range_max,
            heat_ambient_temp_c_min=cfg.heat_ambient_temp_c_min,
            precip_noise_ratio_min=cfg.precip_noise_ratio_min,
            precip_high_freq_diff_threshold=cfg.precip_high_freq_diff_threshold,
            low_vis_contrast_max=cfg.low_vis_contrast_max,
            low_vis_rgb_edge_density_max=cfg.low_vis_rgb_edge_density_max,
            low_vis_humidity_pct_min=cfg.low_vis_humidity_pct_min,
            mog2_detect_shadows=cfg.mog2_detect_shadows,
            mog2_learning_rate=cfg.mog2_learning_rate,
            mog2_freeze_dilate_px=cfg.mog2_freeze_dilate_px,
            bg_anomaly_alpha=cfg.bg_anomaly_alpha,
            bg_anomaly_hot_threshold=cfg.bg_anomaly_hot_threshold,
            static_mask_polygons=cfg.static_mask_polygons,
            calibration_path=cfg.calibration_path,
            roi_velocity_lead_sec=cfg.roi_velocity_lead_sec,
            tensor_channels=cfg.tensor_channels,
        )
