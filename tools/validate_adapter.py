# tools/validate_adapter.py

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


DEFAULT_CONFIG = Path("config/settings.yaml")
DEFAULT_LOG_DIR = Path("logs")
DEFAULT_STEPS = 30


REQUIRED_COMMAND_FIELDS = {
    "throttle": (0.0, 1.0),
    "steering": (-1.0, 1.0),
    "brake": (0.0, 1.0),
}


def run_agent(
    adapter: str,
    steps: int,
    config: Path | None,
) -> int:
    command = [
        sys.executable,
        "main.py",
        "--adapter",
        adapter,
        "--steps",
        str(steps),
    ]

    if config is not None:
        command.extend(["--config", str(config)])

    print("\nRunning adapter validation command:")
    print(" ".join(command))
    print()

    completed = subprocess.run(command, check=False)
    return completed.returncode


def find_latest_log_after(
    log_dir: Path,
    start_time: float,
) -> Path:
    jsonl_files = sorted(
        log_dir.glob("run_*.jsonl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    for path in jsonl_files:
        if path.stat().st_mtime >= start_time:
            return path

    raise FileNotFoundError(
        f"No new run_*.jsonl file found in {log_dir} after validation started."
    )


def load_events(log_path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []

    with log_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} in {log_path}"
                ) from exc

    return events


def get_agent_steps(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        event
        for event in events
        if event.get("event_type") == "agent_step"
    ]


def get_mission_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        event
        for event in events
        if event.get("event_type") == "mission_stopped"
    ]


def add_error(
    errors: list[str],
    step_index: int | None,
    message: str,
) -> None:
    if step_index is None:
        errors.append(message)
    else:
        errors.append(f"step_index={step_index}: {message}")


def validate_command(
    command: dict[str, Any],
    errors: list[str],
    step_index: int,
) -> None:
    for field, limits in REQUIRED_COMMAND_FIELDS.items():
        if field not in command:
            add_error(errors, step_index, f"command missing field '{field}'")
            continue

        try:
            value = float(command[field])
        except (TypeError, ValueError):
            add_error(
                errors,
                step_index,
                f"command field '{field}' is not numeric: {command[field]!r}",
            )
            continue

        min_value, max_value = limits

        if not min_value <= value <= max_value:
            add_error(
                errors,
                step_index,
                f"command field '{field}' out of range: {value}",
            )


def validate_telemetry(
    telemetry: dict[str, Any],
    errors: list[str],
    step_index: int,
) -> None:
    if "step" not in telemetry:
        add_error(errors, step_index, "telemetry missing 'step'")

    if "speed" not in telemetry:
        add_error(errors, step_index, "telemetry missing 'speed'")

    if "scenario" not in telemetry:
        add_error(
            errors,
            step_index,
            "telemetry missing 'scenario' field; allowed for real adapter, but useful for debugging",
        )


def validate_perception(
    perception: dict[str, Any],
    errors: list[str],
    step_index: int,
) -> None:
    if "cue" not in perception:
        add_error(errors, step_index, "perception missing 'cue'")

    if "confidence" not in perception:
        add_error(errors, step_index, "perception missing 'confidence'")
        return

    try:
        confidence = float(perception["confidence"])
    except (TypeError, ValueError):
        add_error(
            errors,
            step_index,
            f"perception confidence is not numeric: {perception['confidence']!r}",
        )
        return

    if not 0.0 <= confidence <= 1.0:
        add_error(
            errors,
            step_index,
            f"perception confidence out of range: {confidence}",
        )


def validate_frame_path(
    event: dict[str, Any],
    errors: list[str],
    step_index: int,
    require_frames: bool,
) -> None:
    frame_path = event.get("frame_path")

    if frame_path is None:
        frame_info = event.get("frame_info", {})
        if isinstance(frame_info, dict):
            frame_path = frame_info.get("path")

    if frame_path is None:
        if require_frames:
            add_error(errors, step_index, "missing frame_path")
        return

    path = Path(str(frame_path))

    if not path.exists():
        add_error(errors, step_index, f"frame_path does not exist: {path}")


def validate_state_fields(
    event: dict[str, Any],
    errors: list[str],
    step_index: int,
) -> None:
    raw_state = event.get("raw_state")
    final_state = event.get("final_state", event.get("state"))

    if not isinstance(raw_state, str):
        add_error(
            errors,
            step_index,
            f"raw_state should be a string, got {type(raw_state).__name__}",
        )

    if not isinstance(final_state, str):
        add_error(
            errors,
            step_index,
            f"final_state/state should be a string, got {type(final_state).__name__}",
        )


def validate_step_sequence(
    steps: list[dict[str, Any]],
    errors: list[str],
) -> None:
    previous_step: int | None = None

    for index, event in enumerate(steps):
        telemetry = event.get("telemetry", {})

        if not isinstance(telemetry, dict):
            continue

        step_value = telemetry.get("step")

        if step_value is None:
            continue

        try:
            current_step = int(step_value)
        except (TypeError, ValueError):
            add_error(
                errors,
                index,
                f"telemetry step is not an integer: {step_value!r}",
            )
            continue

        if previous_step is not None and current_step < previous_step:
            add_error(
                errors,
                index,
                f"telemetry step moved backward: {previous_step} -> {current_step}",
            )

        previous_step = current_step


def validate_events(
    events: list[dict[str, Any]],
    require_frames: bool,
) -> list[str]:
    errors: list[str] = []

    steps = get_agent_steps(events)

    if not steps:
        add_error(errors, None, "no agent_step events found")
        return errors

    validate_step_sequence(steps, errors)

    for index, event in enumerate(steps):
        telemetry = event.get("telemetry", {})
        perception = event.get("perception", {})
        command = event.get("command", {})

        if not isinstance(telemetry, dict):
            add_error(errors, index, "telemetry is not a dictionary")
            continue

        if not isinstance(perception, dict):
            add_error(errors, index, "perception is not a dictionary")
            continue

        if not isinstance(command, dict):
            add_error(errors, index, "command is not a dictionary")
            continue

        validate_telemetry(telemetry, errors, index)
        validate_perception(perception, errors, index)
        validate_command(command, errors, index)
        validate_frame_path(event, errors, index, require_frames)
        validate_state_fields(event, errors, index)

    return errors


def print_validation_summary(
    adapter: str,
    log_path: Path,
    events: list[dict[str, Any]],
    errors: list[str],
) -> None:
    steps = get_agent_steps(events)
    mission_events = get_mission_events(events)

    print("\nAdapter Validation Summary")
    print("==========================")
    print(f"Adapter: {adapter}")
    print(f"Log file: {log_path}")
    print(f"Agent steps: {len(steps)}")
    print(f"Mission stop events: {len(mission_events)}")

    if mission_events:
        mission_status = mission_events[-1].get("mission_status", {})
        print(f"Mission completed: {mission_status.get('completed')}")
        print(f"Mission failed: {mission_status.get('failed')}")
        print(f"Mission reason: {mission_status.get('reason')}")

    if errors:
        print("\nValidation result: FAILED")
        print("-------------------------")
        for error in errors:
            print(f"- {error}")
    else:
        print("\nValidation result: PASSED")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate that an autonomy adapter satisfies the runtime contract.",
    )

    parser.add_argument(
        "--adapter",
        default="mock",
        help="Adapter name to validate. Example: mock, hackathon, carla",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help=f"Number of steps to run. Default: {DEFAULT_STEPS}",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Config path. Default: {DEFAULT_CONFIG}",
    )

    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="Directory containing JSONL logs.",
    )

    parser.add_argument(
        "--require-frames",
        action="store_true",
        help="Fail validation if saved frame paths are missing.",
    )

    args = parser.parse_args()

    if args.config is not None and not args.config.exists():
        print(f"Config file not found: {args.config}", file=sys.stderr)
        sys.exit(1)

    start_time = time.time()

    return_code = run_agent(
        adapter=args.adapter,
        steps=args.steps,
        config=args.config,
    )

    if return_code != 0:
        print(
            f"Agent run failed with exit code {return_code}",
            file=sys.stderr,
        )
        sys.exit(return_code)

    log_path = find_latest_log_after(
        log_dir=args.log_dir,
        start_time=start_time,
    )

    events = load_events(log_path)

    errors = validate_events(
        events=events,
        require_frames=args.require_frames,
    )

    print_validation_summary(
        adapter=args.adapter,
        log_path=log_path,
        events=events,
        errors=errors,
    )

    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()