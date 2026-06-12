# tools/replay_run.py
#
# Replay a recorded agent run from its JSONL log, step by step, in the
# terminal. READ-ONLY: this tool never launches an agent, never writes a log,
# and never touches logs/ except to read. (Its predecessor was an accidental
# copy of run_demo.py; running it silently started a SECOND agent run that
# became the new "latest log". This file replaces it with a real replay.)
#
# Usage (from repo root):
#   uv run python tools/replay_run.py                    # latest log, full detail
#   uv run python tools/replay_run.py --compact          # one line per step
#   uv run python tools/replay_run.py --delay 0.1        # paced playback for demos
#   uv run python tools/replay_run.py --log logs/run_20260611_224848.jsonl
#   uv run python tools/replay_run.py --start 60 --end 95   # green_marker window
#   uv run python tools/replay_run.py --only-overrides   # reasoning/safety steps only

from __future__ import annotations

import argparse
import json
import time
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
            except json.JSONDecodeError:
                # A truncated final line (agent killed mid-write) must not
                # block replaying the rest of the run.
                print(f"[replay] skipping invalid JSON on line {line_number}")
    return events


def get_agent_steps(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e.get("event_type") == "agent_step"]


def fmt(value: Any, default: str = "-") -> str:
    if value is None:
        return default
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def step_number(event: dict[str, Any]) -> int | None:
    telemetry = event.get("telemetry", {}) or {}
    step = telemetry.get("step")
    try:
        return int(step)
    except (TypeError, ValueError):
        return None


def is_decision_step(event: dict[str, Any]) -> bool:
    """Steps where reasoning overrode or safety fired: the interesting ones."""
    if event.get("reasoning_used"):
        return True
    reason = str(event.get("arbitration_reason", ""))
    return reason == "safety_state_has_priority"


def print_step_compact(event: dict[str, Any]) -> None:
    telemetry = event.get("telemetry", {}) or {}
    perception = event.get("perception", {}) or {}
    command = event.get("command", {}) or {}

    print(
        f"step={fmt(step_number(event)):>4} "
        f"scenario={fmt(telemetry.get('scenario')):<14} "
        f"cue={fmt(perception.get('cue')):<8} "
        f"{fmt(event.get('raw_state')):<14}-> {fmt(event.get('final_state')):<14} "
        f"reason={fmt(event.get('arbitration_reason')):<42} "
        f"src={fmt(event.get('reasoning_source')):<9} "
        f"cmd=t{fmt(command.get('throttle'))}/s{fmt(command.get('steering'))}"
        f"/b{fmt(command.get('brake'))}"
    )


def print_step_full(event: dict[str, Any]) -> None:
    telemetry = event.get("telemetry", {}) or {}
    perception = event.get("perception", {}) or {}
    command = event.get("command", {}) or {}

    print()
    print(
        f"==== step {fmt(step_number(event))} "
        f"| scenario {fmt(telemetry.get('scenario'))} "
        f"| speed {fmt(telemetry.get('speed'))} ===="
    )
    print(
        f"  perception: cue={fmt(perception.get('cue'))} "
        f"confidence={fmt(perception.get('confidence'))} "
        f"backend={fmt(perception.get('backend'))}"
    )
    print(
        f"  states:     raw={fmt(event.get('raw_state'))} "
        f"-> final={fmt(event.get('final_state'))} "
        f"({fmt(event.get('arbitration_reason'))})"
    )

    if event.get("reasoning_action") is not None or event.get("reasoning_used"):
        print(
            f"  reasoning:  action={fmt(event.get('reasoning_action'))} "
            f"confidence={fmt(event.get('reasoning_confidence'))} "
            f"source={fmt(event.get('reasoning_source'))} "
            f"age={fmt(event.get('reasoning_age_steps'))} steps "
            f"latency={fmt(event.get('reasoning_latency_seconds'))}s "
            f"cue_context={fmt(event.get('reasoning_cue_context'))}"
        )

    explanation = event.get("decision_explanation")
    if explanation:
        print(f"  decision:   {explanation}")

    print(
        f"  command:    throttle={fmt(command.get('throttle'))} "
        f"steering={fmt(command.get('steering'))} "
        f"brake={fmt(command.get('brake'))}"
    )

    frame_path = event.get("frame_path")
    if frame_path:
        print(f"  frame:      {frame_path}")


def print_run_summary(steps: list[dict[str, Any]], shown: int) -> None:
    overrides = sum(1 for s in steps if s.get("reasoning_used"))
    safety = sum(
        1 for s in steps
        if s.get("arbitration_reason") == "safety_state_has_priority"
    )
    sources: Counter[str] = Counter(
        str(s.get("reasoning_source"))
        for s in steps
        if s.get("reasoning_used")
    )
    final_states: Counter[str] = Counter(
        str(s.get("final_state")) for s in steps
    )

    print()
    print("==== replay summary ====")
    print(f"steps in log: {len(steps)}   steps shown: {shown}")
    print(f"reasoning overrides: {overrides}   safety priority steps: {safety}")
    if sources:
        print(f"override sources: {dict(sources)}")
    print(f"final states: {dict(final_states.most_common())}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay a recorded agent run from its JSONL log (read-only).",
    )
    parser.add_argument(
        "--log", type=Path, default=None,
        help="Specific run_*.jsonl file. Default: latest in --log-dir.",
    )
    parser.add_argument(
        "--log-dir", type=Path, default=DEFAULT_LOG_DIR,
        help="Directory containing run_*.jsonl files.",
    )
    parser.add_argument(
        "--delay", type=float, default=0.0,
        help="Seconds to pause between steps (paced playback for demos).",
    )
    parser.add_argument(
        "--compact", action="store_true",
        help="One line per step instead of the full decision block.",
    )
    parser.add_argument(
        "--start", type=int, default=None,
        help="First telemetry step to show.",
    )
    parser.add_argument(
        "--end", type=int, default=None,
        help="Last telemetry step to show (inclusive).",
    )
    parser.add_argument(
        "--only-overrides", action="store_true",
        help="Show only steps where reasoning overrode or safety fired.",
    )
    args = parser.parse_args()

    log_path = args.log if args.log is not None else find_latest_log(args.log_dir)
    if not log_path.exists():
        raise FileNotFoundError(f"Log file not found: {log_path}")

    events = load_events(log_path)
    steps = get_agent_steps(events)

    print(f"replaying: {log_path}")
    print(f"agent steps in log: {len(steps)}")

    shown = 0
    for event in steps:
        n = step_number(event)
        if args.start is not None and (n is None or n < args.start):
            continue
        if args.end is not None and (n is None or n > args.end):
            continue
        if args.only_overrides and not is_decision_step(event):
            continue

        if args.compact:
            print_step_compact(event)
        else:
            print_step_full(event)

        shown += 1
        if args.delay > 0:
            time.sleep(args.delay)

    print_run_summary(steps, shown)

    mission_events = [e for e in events if e.get("event_type") == "mission_stopped"]
    if mission_events:
        status = mission_events[-1].get("mission_status", {}) or {}
        print(
            f"mission: completed={status.get('completed')} "
            f"failed={status.get('failed')} reason={status.get('reason')}"
        )


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        # Output piped to head/less and the reader closed first. Normal CLI
        # usage during demos; exit quietly instead of stack-tracing.
        import os
        import sys

        try:
            sys.stdout.close()
        except Exception:
            pass
        os._exit(0)
