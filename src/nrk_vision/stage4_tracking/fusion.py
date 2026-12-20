"""Multi-sensor (thermal + RGB) score fusion and verification rules for Stage 4."""

from __future__ import annotations

from dataclasses import dataclass

from nrk_vision.core.config import AppConfig, WeatherProfileConfig
from nrk_vision.core.enums import (
    DetectionSource,
    DetectionZone,
    SensorStatus,
    TrackState,
    WeatherMode,
)

_DEFAULT_WEATHER_PROFILES: dict[WeatherMode, WeatherProfileConfig] = {
    WeatherMode.NORMAL: WeatherProfileConfig(
        thermal_weight=0.70,
        rgb_weight=0.30,
        t1_offset=0.0,
        t2_offset=0.0,
        confirm_frames_multiplier=1.0,
        require_rgb_for_l2=False,
        enable_stabilization=False,
        weather_flag=None,
    ),
    WeatherMode.LOW_VISIBILITY: WeatherProfileConfig(
        thermal_weight=0.90,
        rgb_weight=0.10,
        t1_offset=0.05,
        t2_offset=0.05,
        confirm_frames_multiplier=1.4,
        require_rgb_for_l2=False,
        enable_stabilization=False,
        weather_flag="reduced_range",
    ),
    WeatherMode.PRECIPITATION: WeatherProfileConfig(
        thermal_weight=0.75,
        rgb_weight=0.25,
        t1_offset=0.05,
        t2_offset=0.08,
        confirm_frames_multiplier=1.6,
        require_rgb_for_l2=False,
        enable_stabilization=False,
        weather_flag="precipitation_noise",
    ),
    WeatherMode.HIGH_WIND: WeatherProfileConfig(
        thermal_weight=0.75,
        rgb_weight=0.25,
        t1_offset=0.05,
        t2_offset=0.05,
        confirm_frames_multiplier=1.5,
        require_rgb_for_l2=False,
        enable_stabilization=True,
        weather_flag="camera_shake",
    ),
    WeatherMode.HEAT: WeatherProfileConfig(
        thermal_weight=0.45,
        rgb_weight=0.55,
        t1_offset=0.05,
        t2_offset=0.10,
        confirm_frames_multiplier=1.2,
        require_rgb_for_l2=True,
        enable_stabilization=False,
        weather_flag="low_contrast",
    ),
    WeatherMode.DIRTY_LENS: WeatherProfileConfig(
        thermal_weight=0.60,
        rgb_weight=0.40,
        t1_offset=0.08,
        t2_offset=0.10,
        confirm_frames_multiplier=1.5,
        require_rgb_for_l2=False,
        enable_stabilization=False,
        weather_flag="lens_maintenance_needed",
    ),
}


def resolve_weather_profile(
    config: AppConfig,
    weather_mode: WeatherMode,
) -> WeatherProfileConfig:
    """Return configured WeatherProfileConfig for the mode, or canonical fallback."""
    profile = config.weather_profiles.get(weather_mode)
    if profile is not None:
        return profile
    return _DEFAULT_WEATHER_PROFILES.get(weather_mode, WeatherProfileConfig())


@dataclass(frozen=True, slots=True)
class FusionParams:
    """Internal parameters for score capping and target class matching."""

    target_class: str = "person"
    unconfirmed_t2_margin: float = 0.05
    degraded_rgb_weight_scale: float = 0.5


@dataclass(frozen=True, slots=True)
class FusionResult:
    """Output of multi-sensor scoring and verification eligibility check."""

    integral_score: float
    source: DetectionSource
    can_verify: bool
    max_allowed_state: TrackState
    effective_t1: float
    effective_t2: float
    flags: tuple[str, ...]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


class SensorFusionScorer:
    """Computes weather-aware integral score from thermal and RGB evidence."""

    def __init__(
        self,
        config: AppConfig,
        params: FusionParams | None = None,
    ) -> None:
        self._config: AppConfig = config
        self._params: FusionParams = params or FusionParams()

    def effective_thresholds(self, weather_mode: WeatherMode) -> tuple[float, float]:
        """Return effective (T1, T2) thresholds adjusted for the weather profile."""
        profile = resolve_weather_profile(self._config, weather_mode)
        t1 = _clamp01(self._config.tracking.t1_candidate_threshold + profile.t1_offset)
        t2 = _clamp01(self._config.tracking.t2_verified_threshold + profile.t2_offset)
        if t2 < t1:
            t2 = t1
        return t1, t2

    def score(
        self,
        thermal_conf: float | None,
        rgb_conf: float | None,
        weather_mode: WeatherMode,
        sensor_status: SensorStatus,
        class_name: str,
        fp_score_multiplier: float = 1.0,
        fp_passed: bool = True,
        extra_flags: tuple[str, ...] = (),
        *,
        zone: DetectionZone = DetectionZone.CENTER,
        rgb_sleeping: bool = False,
    ) -> FusionResult:
        """Compute integral score, verification eligibility, and diagnostic flags."""
        profile = resolve_weather_profile(self._config, weather_mode)
        effective_t1, effective_t2 = self.effective_thresholds(weather_mode)

        flags: list[str] = []
        if profile.weather_flag is not None:
            flags.append(profile.weather_flag)
        if sensor_status == SensorStatus.DEGRADED and not rgb_sleeping:
            flags.append("degraded_sensor")

        rgb_available = (
            rgb_conf is not None
            and self._config.capture.rgb_enabled
            and not rgb_sleeping
        )
        effective_rgb_conf = rgb_conf if rgb_available else None

        if thermal_conf is not None and effective_rgb_conf is not None:
            source = DetectionSource.FUSED
            w_th = profile.thermal_weight
            w_rgb = profile.rgb_weight
            if sensor_status == SensorStatus.DEGRADED:
                w_rgb *= self._params.degraded_rgb_weight_scale
            weight_sum = w_th + w_rgb
            if weight_sum > 0.0:
                raw_score = (w_th * thermal_conf + w_rgb * effective_rgb_conf) / weight_sum
            else:
                raw_score = max(thermal_conf, effective_rgb_conf)
        elif thermal_conf is not None:
            source = DetectionSource.THERMAL
            if profile.require_rgb_for_l2 and not rgb_sleeping:
                # Without RGB in daytime HEAT, penalize thermal-only confidence
                # so it stays strictly below T2 (candidate/L1 at most).
                rgb_missing_factor = 1.0 - 0.5 * profile.rgb_weight
                raw_score = thermal_conf * rgb_missing_factor
                flags.append("rgb_unconfirmed")
            else:
                # RGB is optional or sleeping at night: rely directly on thermal channel.
                raw_score = thermal_conf
                if not self._config.capture.rgb_enabled or rgb_sleeping:
                    flags.append("thermal_only")
        elif effective_rgb_conf is not None:
            source = DetectionSource.RGB
            if zone is DetectionZone.FLANK:
                flags.append("rgb_only_flank")
            else:
                flags.append("rgb_only")
            if weather_mode == WeatherMode.LOW_VISIBILITY:
                # In fog/smoke/haze, RGB weight is reduced substantially.
                raw_score = effective_rgb_conf * profile.rgb_weight
            else:
                raw_score = effective_rgb_conf
            if zone is DetectionZone.FLANK:
                # Apply configurable flank down-weighting k_flank in (0, 1].
                raw_score *= self._config.rgb_pipeline.flank_score_weight
        else:
            source = DetectionSource.THERMAL
            raw_score = 0.0

        integral_score = _clamp01(raw_score * max(0.0, fp_score_multiplier))

        require_rgb = profile.require_rgb_for_l2 and not rgb_sleeping
        rgb_requirement_met = (not require_rgb) or (effective_rgb_conf is not None)
        if not rgb_requirement_met:
            cap = max(0.0, effective_t2 - self._params.unconfirmed_t2_margin)
            integral_score = min(integral_score, cap)
            max_allowed_state = TrackState.CANDIDATE
        else:
            max_allowed_state = TrackState.VERIFIED

        is_target_class = class_name.strip().lower() == self._params.target_class
        can_verify = (
            is_target_class
            and fp_passed
            and rgb_requirement_met
            and integral_score >= effective_t2
        )

        for flag in extra_flags:
            if flag not in flags:
                flags.append(flag)

        return FusionResult(
            integral_score=integral_score,
            source=source,
            can_verify=can_verify,
            max_allowed_state=max_allowed_state,
            effective_t1=effective_t1,
            effective_t2=effective_t2,
            flags=tuple(flags),
        )
