"""Integrated 5-stage pipeline orchestration and engineering Debug HUD."""

from nrk_vision.pipeline.debug_hud import DebugHUD
from nrk_vision.pipeline.orchestrator import (
    DetectorBackend,
    GeometryRoiCropperAdapter,
    PipelineOrchestrator,
    PipelineSummary,
    RingBufferClipProviderAdapter,
    TelemetrySnapshot,
)

__all__ = [
    "DebugHUD",
    "DetectorBackend",
    "GeometryRoiCropperAdapter",
    "PipelineOrchestrator",
    "PipelineSummary",
    "RingBufferClipProviderAdapter",
    "TelemetrySnapshot",
]
