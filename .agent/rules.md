# NRK Thermal Vision — Project Rules

## Architecture & Boundaries
- Follow strict `src/nrk_vision/` package layout.
- `src/nrk_vision/core/` contains frozen data contracts (`contracts.py`, `enums.py`, `config.py`, `queues.py`).
- Wave 1 agents MUST edit ONLY their assigned `stageX_*` directory and `tests/test_stageX_*.py`. Never modify `core/` without explicit user approval.

## Code Quality & Determinism
- Python 3.10+, strict type annotations on all functions and methods.
- Configuration via Pydantic v2 (`AppConfig`) loaded from YAML — zero hardcoded thresholds, timers, or paths in logic.
- Stages MUST NOT call `cv2.imshow()`, `print()`, or `time.sleep()` (except `ReplayFrameSource` in `realtime` mode).
- Always compute durations and timeouts from `packet.mono_ts`, never from `time.monotonic()` inside algorithm logic.
- Use standard `logging` module with `frame_id` context.

## Verification Before Completion
- Every module must have unit tests in `tests/`.
- Before reporting completion, always run `ruff check .` and `pytest` and fix all errors.
