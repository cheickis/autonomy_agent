# tools/export_run_csv.py

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_LOG_DIR = Path("logs")
DEFAULT_OUTPUT_DIR = Path("reports")


CSV_COLUMNS = [
    "step",
    "timestamp",
    "scenario",
    "cue",
    "perception_confidence",
    "raw_state",
    "final_state",
    "reasoning_submitted",
    "reasoning_used",
    "arbitration_reason",
    "reasoning_action",
    "reasoning_confidence",
    "reasoning_frame_id",
    "reasoning_age_steps",
    "reasoning_source",
    "reasoning_cue_context",
    "reasoning_latency_seconds",
    "throttle",
    "steering",
    "brake",
    "speed",
    "frame_path",
]


def find_latest_log(log_dir: Path) -> Path:
    jsonl_files = sorted(
        log_dir.glob("run_*.jsonl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    if not jsonl_files:
        raise FileNotFoundError(f"No run_*.jsonl files found in {log_dir}")

    return jsonl_files[0]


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


def safe_nested(
    data: dict[str, Any],
    keys: list[str],
    default: Any = None,
) -> Any:
    current: Any = data

    for key in keys:
        if not isinstance(current, dict):
            return default

        current = current.get(key)

        if current is None:
            return default

    return current


def event_to_csv_row(event: dict[str, Any]) -> dict[str, Any]:
    telemetry = event.get("telemetry", {}) or {}
    perception = event.get("perception", {}) or {}
    command = event.get("command", {}) or {}

    reasoning_submitted = safe_nested(
        event,
        ["reasoning", "submitted"],
        default=False,
    )

    return {
        "step": telemetry.get("step"),
        "timestamp": event.get("timestamp"),
        "scenario": telemetry.get("scenario", "unknown"),
        "cue": perception.get("cue", telemetry.get("cue", "unknown")),
        "perception_confidence": perception.get("confidence"),
        "raw_state": event.get("raw_state", "unknown"),
        "final_state": event.get("final_state", event.get("state", "unknown")),
        "reasoning_submitted": reasoning_submitted,
        "reasoning_used": event.get("reasoning_used", False),
        "arbitration_reason": event.get("arbitration_reason", "unknown"),
        "reasoning_action": event.get("reasoning_action"),
        "reasoning_confidence": event.get("reasoning_confidence"),
        "reasoning_frame_id": event.get("reasoning_frame_id"),
        "reasoning_age_steps": event.get("reasoning_age_steps"),
        "reasoning_source": event.get("reasoning_source"),
        "reasoning_cue_context": event.get("reasoning_cue_context"),
        "reasoning_latency_seconds": event.get("reasoning_latency_seconds"),
        "throttle": command.get("throttle"),
        "steering": command.get("steering"),
        "brake": command.get("brake"),
        "speed": telemetry.get("speed"),
        "frame_path": event.get(
            "frame_path",
            safe_nested(event, ["frame_info", "path"]),
        ),
    }


def default_output_path(log_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = log_path.stem
    return output_dir / f"{stem}_steps.csv"


def write_csv(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=CSV_COLUMNS,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export autonomy agent JSONL run log to CSV.",
    )

    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Path to a specific run_*.jsonl log file.",
    )

    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="Directory containing run_*.jsonl files.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="CSV output path. Default: reports/<log_name>_steps.csv",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Default output directory when --output is not provided.",
    )

    args = parser.parse_args()

    log_path = args.log

    if log_path is None:
        log_path = find_latest_log(args.log_dir)

    events = load_events(log_path)
    steps = get_agent_steps(events)

    rows = [
        event_to_csv_row(event)
        for event in steps
    ]

    output_path = args.output

    if output_path is None:
        output_path = default_output_path(
            log_path=log_path,
            output_dir=args.output_dir,
        )

    write_csv(
        rows=rows,
        output_path=output_path,
    )

    print("CSV export complete")
    print("===================")
    print(f"Log file: {log_path}")
    print(f"Rows exported: {len(rows)}")
    print(f"Output CSV: {output_path}")


if __name__ == "__main__":
    main()