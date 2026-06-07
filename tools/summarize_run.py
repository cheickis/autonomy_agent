# tools/summarize_run.py

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_LOG_DIR = Path("logs")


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


def safe_get_nested(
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


def summarize_steps(steps: list[dict[str, Any]]) -> dict[str, Any]:
    scenario_counts: Counter[str] = Counter()
    raw_state_counts: Counter[str] = Counter()
    final_state_counts: Counter[str] = Counter()
    arbitration_counts: Counter[str] = Counter()
    reasoning_action_counts: Counter[str] = Counter()
    command_counts: Counter[str] = Counter()

    reasoning_submitted_count = 0
    reasoning_used_count = 0
    safety_priority_count = 0

    for step in steps:
        telemetry = step.get("telemetry", {})
        command = step.get("command", {})

        scenario = telemetry.get("scenario", "unknown")
        raw_state = step.get("raw_state", "unknown")
        final_state = step.get("final_state", step.get("state", "unknown"))
        arbitration_reason = step.get("arbitration_reason", "unknown")
        reasoning_action = step.get("reasoning_action")

        scenario_counts[str(scenario)] += 1
        raw_state_counts[str(raw_state)] += 1
        final_state_counts[str(final_state)] += 1
        arbitration_counts[str(arbitration_reason)] += 1

        if reasoning_action:
            reasoning_action_counts[str(reasoning_action)] += 1

        command_key = (
            f"throttle={command.get('throttle')}, "
            f"steering={command.get('steering')}, "
            f"brake={command.get('brake')}"
        )
        command_counts[command_key] += 1

        reasoning_submitted = safe_get_nested(
            step,
            ["reasoning", "submitted"],
            default=False,
        )

        if reasoning_submitted:
            reasoning_submitted_count += 1

        if step.get("reasoning_used", False):
            reasoning_used_count += 1

        if arbitration_reason == "safety_state_has_priority":
            safety_priority_count += 1

    return {
        "total_steps": len(steps),
        "scenario_counts": scenario_counts,
        "raw_state_counts": raw_state_counts,
        "final_state_counts": final_state_counts,
        "arbitration_counts": arbitration_counts,
        "reasoning_action_counts": reasoning_action_counts,
        "command_counts": command_counts,
        "reasoning_submitted_count": reasoning_submitted_count,
        "reasoning_used_count": reasoning_used_count,
        "safety_priority_count": safety_priority_count,
    }


def print_counter(title: str, counter: Counter[str]) -> None:
    print(f"\n{title}")
    print("-" * len(title))

    if not counter:
        print("None")
        return

    for key, count in counter.most_common():
        print(f"{key:<35} {count}")


def print_summary(log_path: Path, summary: dict[str, Any]) -> None:
    total_steps = summary["total_steps"]

    reasoning_submitted = summary["reasoning_submitted_count"]
    reasoning_used = summary["reasoning_used_count"]
    safety_priority = summary["safety_priority_count"]

    print("\nAutonomy Agent Run Summary")
    print("==========================")
    print(f"Log file: {log_path}")
    print(f"Total agent steps: {total_steps}")

    print("\nReasoning")
    print("---------")
    print(f"Reasoning submitted: {reasoning_submitted}")
    print(f"Reasoning used by arbitration: {reasoning_used}")
    print(f"Safety priority overrides: {safety_priority}")

    if total_steps > 0:
        reasoning_used_pct = 100.0 * reasoning_used / total_steps
        safety_priority_pct = 100.0 * safety_priority / total_steps

        print(f"Reasoning used percentage: {reasoning_used_pct:.1f}%")
        print(f"Safety priority percentage: {safety_priority_pct:.1f}%")

    print_counter("Scenarios", summary["scenario_counts"])
    print_counter("Raw States", summary["raw_state_counts"])
    print_counter("Final States", summary["final_state_counts"])
    print_counter("Arbitration Reasons", summary["arbitration_counts"])
    print_counter("Reasoning Actions", summary["reasoning_action_counts"])
    print_counter("Commands", summary["command_counts"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize an autonomy agent JSONL run log.",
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

    args = parser.parse_args()

    log_path = args.log

    if log_path is None:
        log_path = find_latest_log(args.log_dir)

    events = load_events(log_path)
    steps = get_agent_steps(events)
    summary = summarize_steps(steps)

    print_summary(log_path, summary)


if __name__ == "__main__":
    main()