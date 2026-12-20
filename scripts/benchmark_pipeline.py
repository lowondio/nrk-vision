"""Pipeline latency and throughput benchmark across Stages 1-5."""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from nrk_vision.core.config import AppConfig, load_config
from nrk_vision.core.contracts import FrameArray, FramePacket
from nrk_vision.core.enums import SensorStatus
from nrk_vision.pipeline import PipelineOrchestrator, PipelineSummary
from nrk_vision.stage1_capture import BaseFrameSource


class SyntheticBenchmarkSource(BaseFrameSource):
    """In-memory synthetic thermal stream mixing static scenes and moving/stationary targets."""

    def __init__(
        self,
        *,
        total_frames: int,
        width: int = 640,
        height: int = 512,
        fps: float = 30.0,
        seed: int = 42,
    ) -> None:
        self._total_frames = total_frames
        self._width = width
        self._height = height
        self._fps = fps
        self._seed = seed
        self._base_bg: FrameArray | None = None
        self._frame_idx = 0
        self._opened = False

    def open(self) -> None:
        rng = np.random.default_rng(self._seed)
        yy, xx = np.mgrid[0 : self._height, 0 : self._width]
        pattern = (
            92.0
            + 28.0 * np.sin(xx / 18.0) * np.cos(yy / 22.0)
            + 18.0 * np.sin((xx + yy) / 14.0)
            + rng.normal(0.0, 4.0, size=(self._height, self._width))
        )
        bg = np.clip(pattern, 25.0, 175.0).astype(np.uint8)
        cv2.rectangle(bg, (30, 30), (130, 110), 165, thickness=2)
        cv2.circle(bg, (self._width - 100, 110), 32, 45, thickness=2)
        self._base_bg = bg
        self._frame_idx = 0
        self._opened = True

    def read(self) -> FramePacket | None:
        if not self._opened or self._base_bg is None:
            raise RuntimeError("SyntheticBenchmarkSource must be opened before read().")
        if self._frame_idx >= self._total_frames:
            return None

        fid = self._frame_idx
        self._frame_idx += 1
        mono_ts = fid / self._fps
        wall_ts = 1700000000.0 + mono_ts

        frame = self._base_bg.copy()
        # Inject a person silhouette during the middle third of the benchmark so both
        # empty-scene MOG2 skips and active tracking/detection passes are measured.
        cycle_pos = fid % 90
        if 30 <= cycle_pos < 60:
            x1 = 280 + min(20, (cycle_pos - 30) * 2)
            y1 = 210
            frame[y1 : y1 + 42, x1 : x1 + 18] = 232

        return FramePacket(
            frame_id=fid,
            mono_ts=mono_ts,
            wall_ts=wall_ts,
            thermal_frame=frame,
            rgb_frame=None,
            sensor_status=SensorStatus.OK,
            metadata={"source": "synthetic_benchmark"},
        )

    def close(self) -> None:
        self._opened = False


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the pipeline benchmark."""
    parser = argparse.ArgumentParser(
        description="Benchmark per-stage latency (p50/p95/p99), FPS, and MOG2 skip rate.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to base YAML config (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="configs/profiles/dev_replay.yaml",
        help="Optional profile YAML override.",
    )
    parser.add_argument(
        "--thermal-dir",
        type=str,
        default=None,
        help="Optional thermal directory/video; uses synthetic frames when omitted.",
    )
    parser.add_argument(
        "--rgb-dir",
        type=str,
        default=None,
        help="Optional RGB directory/video.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=120,
        help="Number of frames to benchmark (default: 120).",
    )
    parser.add_argument(
        "--mode",
        choices=("deterministic", "realtime"),
        default="deterministic",
        help="Execution mode to benchmark (default: deterministic).",
    )
    parser.add_argument(
        "--detector",
        choices=("mock", "yolo"),
        default="mock",
        help="Stage 3 detector backend (default: mock).",
    )
    parser.add_argument(
        "--weights-thermal",
        type=str,
        default=None,
        help="Override thermal model path.",
    )
    parser.add_argument(
        "--weights-rgb",
        type=str,
        default=None,
        help="Override RGB model path.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Optional output directory (defaults to temporary directory).",
    )
    return parser


def _percentiles_ms(samples: Sequence[float]) -> tuple[float, float, float, float]:
    if not samples:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(samples, dtype=np.float64)
    p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0])
    return float(p50), float(p95), float(p99), float(np.mean(arr))


def format_benchmark_report(summary: PipelineSummary, *, mode: str, detector: str) -> str:
    """Format a clean latency percentile table and throughput metrics."""
    stage_labels = (
        ("stage1", "Stage 1 (Capture)"),
        ("stage2", "Stage 2 (Preprocess)"),
        ("stage3", "Stage 3 (Detection)"),
        ("stage4", "Stage 4 (Tracking)"),
        ("stage5", "Stage 5 (Decisions)"),
    )
    lines = [
        "",
        f"================ NRK Pipeline Benchmark ({mode} / {detector}) ================",
        f"{'Stage':<24} {'Samples':>8} {'p50 (ms)':>10} {'p95 (ms)':>10} "
        f"{'p99 (ms)':>10} {'Mean (ms)':>10}",
        "-" * 76,
    ]

    for key, label in stage_labels:
        samples = summary.stage_latencies_ms.get(key, [])
        p50, p95, p99, mean_v = _percentiles_ms(samples)
        lines.append(
            f"{label:<24} {len(samples):>8d} {p50:>10.3f} {p95:>10.3f} "
            f"{p99:>10.3f} {mean_v:>10.3f}"
        )

    # Approximate end-to-end per-frame sum for deterministic or matched samples.
    min_samples = min(
        (len(summary.stage_latencies_ms.get(k, [])) for k, _ in stage_labels),
        default=0,
    )
    if min_samples > 0:
        totals = [
            sum(summary.stage_latencies_ms[k][i] for k, _ in stage_labels)
            for i in range(min_samples)
        ]
        tp50, tp95, tp99, tmean = _percentiles_ms(totals)
        lines.append("-" * 76)
        lines.append(
            f"{'Total (S1..S5 sum)':<24} {min_samples:>8d} {tp50:>10.3f} "
            f"{tp95:>10.3f} {tp99:>10.3f} {tmean:>10.3f}"
        )

    total_gate_eval = summary.detector_runs + summary.detector_skipped
    skip_pct = (
        (100.0 * summary.detector_skipped / total_gate_eval) if total_gate_eval > 0 else 0.0
    )
    total_dropped = sum(summary.dropped_counts.values())

    lines.extend(
        [
            "-" * 76,
            f"Frames processed     : {summary.frames_processed}",
            f"Elapsed wall time    : {summary.elapsed_wall_sec:.3f} s",
            f"Total throughput     : {summary.avg_fps:.2f} FPS",
            f"MOG2 detector skips  : {summary.detector_skipped}/{total_gate_eval} "
            f"({skip_pct:.1f}%)",
            f"Dropped in queues    : total={total_dropped} ("
            + ", ".join(f"{k}={v}" for k, v in summary.dropped_counts.items())
            + ")",
            "=" * 76,
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run benchmark and print per-stage latency table."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if args.frames < 1:
        raise ValueError(f"--frames must be >= 1, got {args.frames}.")

    profile_path: Path | None = None
    if args.profile and args.profile.lower() != "none":
        candidate = Path(args.profile)
        if candidate.is_file():
            profile_path = candidate

    base_cfg = load_config(args.config, profile_path=profile_path)
    data = base_cfg.model_dump()
    data["capture"]["replay"]["mode"] = args.mode
    if args.weights_thermal is not None:
        data["detection"]["thermal_model_path"] = args.weights_thermal
    if args.weights_rgb is not None:
        data["detection"]["rgb_model_path"] = args.weights_rgb

    custom_source: BaseFrameSource | None = None
    if args.thermal_dir is not None:
        data["capture"]["replay"]["thermal_source"] = args.thermal_dir
        if args.rgb_dir is not None:
            data["capture"]["replay"]["rgb_source"] = args.rgb_dir
            data["capture"]["rgb_enabled"] = True
        else:
            data["capture"]["replay"]["rgb_source"] = None
            data["capture"]["rgb_enabled"] = False
    else:
        data["capture"]["replay"]["thermal_source"] = None
        data["capture"]["replay"]["rgb_source"] = None
        data["capture"]["rgb_enabled"] = False
        custom_source = SyntheticBenchmarkSource(
            total_frames=args.frames,
            width=int(data["capture"]["thermal_width"]),
            height=int(data["capture"]["thermal_height"]),
            fps=float(data["capture"]["fps"]),
        )

    temp_ctx = tempfile.TemporaryDirectory() if args.out_dir is None else None
    try:
        storage_dir = args.out_dir if args.out_dir is not None else temp_ctx.name  # type: ignore[union-attr]
        data["decision"]["storage_dir"] = storage_dir
        config = AppConfig.model_validate(data)

        with PipelineOrchestrator(
            config=config,
            source=custom_source,
            detector_backend=args.detector,
        ) as orchestrator:
            if args.mode == "deterministic":
                summary = orchestrator.run_deterministic(max_frames=args.frames)
            else:
                orchestrator.start(max_frames=args.frames)
                wait_timeout = max(5.0, args.frames / config.capture.fps + 5.0)
                orchestrator.wait_until_done(timeout=wait_timeout)
                summary = orchestrator.stop(timeout=2.0)

        print(format_benchmark_report(summary, mode=args.mode, detector=args.detector))
        return 1 if summary.worker_errors else 0
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())
