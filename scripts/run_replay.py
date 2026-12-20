"""CLI entrypoint to run the integrated NRK Thermal Vision pipeline on recorded data."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from types import FrameType

from nrk_vision.core.config import AppConfig, load_config
from nrk_vision.core.enums import AlertLevel
from nrk_vision.pipeline import DebugHUD, PipelineOrchestrator, PipelineSummary, TelemetrySnapshot

logger = logging.getLogger("nrk_vision.cli.run_replay")


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the argument parser for offline/realtime replay execution."""
    parser = argparse.ArgumentParser(
        description="Run the 5-stage NRK Thermal Vision pipeline on recorded frames or video.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to base YAML configuration (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="configs/profiles/dev_replay.yaml",
        help="Path to profile override YAML (default: configs/profiles/dev_replay.yaml).",
    )
    parser.add_argument(
        "--thermal-dir",
        type=str,
        default=None,
        help="Path to thermal image directory or video file.",
    )
    parser.add_argument(
        "--rgb-dir",
        type=str,
        default=None,
        help="Path to RGB image directory or video file.",
    )
    parser.add_argument(
        "--mode",
        choices=("deterministic", "realtime"),
        default=None,
        help="Execution mode: deterministic (single-thread) or realtime (multi-thread).",
    )
    parser.add_argument(
        "--detector",
        choices=("mock", "yolo"),
        default="mock",
        help="Detector backend to use in Stage 3 (default: mock).",
    )
    parser.add_argument(
        "--weights-thermal",
        type=str,
        default=None,
        help="Override thermal YOLO model weights/engine path.",
    )
    parser.add_argument(
        "--weights-rgb",
        type=str,
        default=None,
        help="Override RGB YOLO model weights/engine path.",
    )
    parser.add_argument(
        "--hud",
        action="store_true",
        help="Display live 4-panel DebugHUD window in the main thread.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Force headless mode (suppress cv2.imshow even when --hud is set).",
    )
    parser.add_argument(
        "--save-video",
        type=str,
        default=None,
        help="Optional output .mp4 path to record the 4-panel DebugHUD output.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for saved event clips, metadata, and SQLite outbox.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Logging verbosity level (default: INFO).",
    )
    return parser


def resolve_app_config(args: argparse.Namespace) -> AppConfig:
    """Load YAML configuration and apply CLI flag overrides cleanly via Pydantic v2."""
    profile_arg: str | None = args.profile
    profile_path: Path | None = None
    if profile_arg and profile_arg.lower() != "none":
        candidate = Path(profile_arg)
        if candidate.is_file():
            profile_path = candidate
        elif profile_arg != "configs/profiles/dev_replay.yaml":
            raise FileNotFoundError(f"Profile config not found: {profile_arg}")

    config = load_config(args.config, profile_path=profile_path)
    data = config.model_dump()

    if args.thermal_dir is not None:
        data["capture"]["replay"]["thermal_source"] = args.thermal_dir

    if args.rgb_dir is not None:
        data["capture"]["replay"]["rgb_source"] = args.rgb_dir
        data["capture"]["rgb_enabled"] = True
    elif args.thermal_dir is not None:
        # When overriding thermal source without explicit RGB dir, disable missing default RGB path.
        existing_rgb = data["capture"]["replay"].get("rgb_source")
        if existing_rgb and not Path(existing_rgb).exists():
            data["capture"]["replay"]["rgb_source"] = None
            data["capture"]["rgb_enabled"] = False
            logger.info(
                "Default RGB source '%s' not found; running in thermal-only mode.",
                existing_rgb,
            )

    if args.mode is not None:
        data["capture"]["replay"]["mode"] = args.mode

    if args.weights_thermal is not None:
        data["detection"]["thermal_model_path"] = args.weights_thermal

    if args.weights_rgb is not None:
        data["detection"]["rgb_model_path"] = args.weights_rgb

    if args.out_dir is not None:
        data["decision"]["storage_dir"] = args.out_dir

    return AppConfig.model_validate(data)


def format_final_report(
    summary: PipelineSummary,
    *,
    mode: str,
    detector: str,
    storage_dir: str,
    video_path: Path | None = None,
) -> str:
    """Format a concise engineering run report for stdout."""
    total_eval = summary.detector_runs + summary.detector_skipped
    skip_pct = (100.0 * summary.detector_skipped / total_eval) if total_eval > 0 else 0.0
    total_dropped = sum(summary.dropped_counts.values())

    lines = [
        "",
        "================ NRK Thermal Vision Replay Report ================",
        f"Mode / Detector      : {mode} / {detector}",
        f"Frames processed     : {summary.frames_processed} "
        f"(NUC_FREEZE bypassed: {summary.nuc_freeze_frames})",
        f"Elapsed / Avg FPS    : {summary.elapsed_wall_sec:.2f} s / {summary.avg_fps:.2f} FPS",
        f"MOG2 triggers        : {summary.mog2_triggers} "
        f"(forced wakeups: {summary.forced_wakeups})",
        f"Detector runs/skips  : {summary.detector_runs} / {summary.detector_skipped} "
        f"({skip_pct:.1f}% skipped)",
        f"Total detections     : {summary.total_detections}",
        "Events (L0-L3)       : "
        f"L0={summary.alerts_by_level.get(AlertLevel.L0_LOG, 0)}, "
        f"L1={summary.alerts_by_level.get(AlertLevel.L1_SILENT, 0)}, "
        f"L2={summary.alerts_by_level.get(AlertLevel.L2_ALERT, 0)}, "
        f"L3={summary.alerts_by_level.get(AlertLevel.L3_URGENT, 0)}",
        f"Dropped in queues    : total={total_dropped} ("
        + ", ".join(f"{k}={v}" for k, v in summary.dropped_counts.items())
        + ")",
        f"Output dir / outbox  : {storage_dir}",
    ]
    if video_path is not None:
        lines.append(f"HUD video saved      : {video_path}")
    if summary.worker_errors:
        lines.append(f"Worker errors        : {len(summary.worker_errors)}")
        for err in summary.worker_errors:
            lines.append(f"  - {err}")
    lines.append("==================================================================")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main function returning process exit code."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = resolve_app_config(args)
    run_mode = config.capture.replay.mode
    use_hud = bool(args.hud or args.save_video is not None)
    headless = bool(args.headless or not args.hud)

    stop_requested = threading.Event()
    orchestrator = PipelineOrchestrator(
        config=config,
        detector_backend=args.detector,
    )

    def _handle_sigint(_signum: int, _frame: FrameType | None) -> None:
        if not stop_requested.is_set():
            logger.info("SIGINT received; shutting down pipeline gracefully...")
            stop_requested.set()
            orchestrator.request_stop()

    prev_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _handle_sigint)

    hud: DebugHUD | None = None
    summary: PipelineSummary | None = None
    saved_video: Path | None = None

    try:
        if use_hud:
            hud = DebugHUD(
                headless=headless,
                save_video_path=args.save_video,
                video_fps=config.capture.fps,
            )

        if run_mode == "deterministic":
            def _on_snapshot(snapshot: TelemetrySnapshot) -> None:
                if hud is not None:
                    keep_running = hud.update(snapshot, wait_key_ms=1)
                    if not keep_running:
                        stop_requested.set()
                        orchestrator.request_stop()

            summary = orchestrator.run_deterministic(
                max_frames=args.max_frames,
                on_snapshot=_on_snapshot if hud is not None else None,
            )
        else:
            orchestrator.start(max_frames=args.max_frames)
            last_rendered_frame_id = -1
            try:
                while orchestrator.is_running and not stop_requested.is_set():
                    snapshot = orchestrator.get_telemetry_snapshot()
                    if (
                        hud is not None
                        and snapshot is not None
                        and snapshot.frame_id != last_rendered_frame_id
                    ):
                        last_rendered_frame_id = snapshot.frame_id
                        keep_running = hud.update(snapshot, wait_key_ms=1)
                        if not keep_running:
                            stop_requested.set()
                            break
                    else:
                        stop_requested.wait(0.01)

                # Render final snapshot if a new frame arrived right before exit.
                final_snap = orchestrator.get_telemetry_snapshot()
                if (
                    hud is not None
                    and final_snap is not None
                    and final_snap.frame_id != last_rendered_frame_id
                ):
                    hud.update(final_snap, wait_key_ms=1)
            finally:
                summary = orchestrator.stop(timeout=2.0)

        if hud is not None:
            saved_video = hud.video_path
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        if hud is not None:
            hud.close()
        orchestrator.close()

    if summary is None:
        summary = orchestrator.get_summary()

    print(
        format_final_report(
            summary,
            mode=run_mode,
            detector=args.detector,
            storage_dir=config.decision.storage_dir,
            video_path=saved_video,
        )
    )
    return 1 if summary.worker_errors else 0


if __name__ == "__main__":
    sys.exit(main())
