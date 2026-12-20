"""Stage 4: Multi-frame tracking, verification, and false-positive filtering."""

from nrk_vision.stage4_tracking.fp_filters import (
    FalsePositiveFilter,
    FPAssessment,
    FPFilterParams,
)
from nrk_vision.stage4_tracking.fusion import (
    FusionParams,
    FusionResult,
    SensorFusionScorer,
    resolve_weather_profile,
)
from nrk_vision.stage4_tracking.service import (
    RgbToThermalProjectorProtocol,
    Stage4TrackerService,
)
from nrk_vision.stage4_tracking.spatial import SpatialAnalyzer, SpatialParams
from nrk_vision.stage4_tracking.tracker import (
    BoTSortTracker,
    KalmanBBoxFilter,
    TrackerParams,
    TrackRecord,
)

__all__ = [
    "BoTSortTracker",
    "FPAssessment",
    "FPFilterParams",
    "FalsePositiveFilter",
    "FusionParams",
    "FusionResult",
    "KalmanBBoxFilter",
    "RgbToThermalProjectorProtocol",
    "SensorFusionScorer",
    "SpatialAnalyzer",
    "SpatialParams",
    "Stage4TrackerService",
    "TrackRecord",
    "TrackerParams",
    "resolve_weather_profile",
]
