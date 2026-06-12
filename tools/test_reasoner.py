# tools/test_reasoner.py
#
# Standalone harness for the VLM reasoner. Renders a synthetic puzzle frame,
# sends it through VLMReasoner exactly as the agent would (whitelist-safe
# telemetry only), and reports actions, confidence, and latency. Prints the
# recommended arbitration.max_reasoning_age_steps from measured latency.
#
# Usage (from repo root, vLLM server running):
#   uv run python tools/test_reasoner.py --config config/vllm.yaml --runs 5
#   uv run python tools/test_reasoner.py --config config/vllm.yaml --scene right_arrow
#
# Scenes: left_arrow (default), right_arrow, stop_text, plain_road

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.config import load_config          # noqa: E402
from agent.reasoner import VLMReasoner        # noqa: E402


EXPECTED_BY_SCENE = {
    "left_arrow": "turn_left",
    "right_arrow": "turn_right",
    "stop_text": "stop",
    "plain_road": "drive_forward",
}


def render_scene(name: str, width: int = 640, height: int = 480) -> np.ndarray:
    """Synthetic frame: gray road, white sign board, black symbol."""
    frame = np.full((height, width, 3), 110, dtype=np.uint8)

    # road strip
    cv2.rectangle(frame, (0, int(height * 0.62)), (width, height), (70, 70, 70), -1)
    cv2.line(
        frame,
        (width // 2, int(height * 0.62)),
        (width // 2, height),
        (200, 200, 200),
        3,
    )

    if name == "plain_road":
        return frame

    # sign board
    bx1, by1 = int(width * 0.28), int(height * 0.12)
    bx2, by2 = int(width * 0.72), int(height * 0.52)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (240, 240, 240), -1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (20, 20, 20), 4)

    cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2

    if name == "left_arrow":
        cv2.arrowedLine(
            frame, (cx + 90, cy), (cx - 90, cy), (15, 15, 15), 22, tipLength=0.45
        )
    elif name == "right_arrow":
        cv2.arrowedLine(
            frame, (cx - 90, cy), (cx + 90, cy), (15, 15, 15), 22, tipLength=0.45
        )
    elif name == "stop_text":
        cv2.putText(
            frame, "STOP", (cx - 105, cy + 25),
            cv2.FONT_HERSHEY_SIMPLEX, 2.4, (15, 15, 15), 10, cv2.LINE_AA,
        )
    else:
        raise ValueError(f"unknown scene: {name}")

    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the VLM reasoner standalone.")
    parser.add_argument("--config", default="config/vllm.yaml")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--scene", default="left_arrow", choices=sorted(EXPECTED_BY_SCENE)
    )
    parser.add_argument("--save-frame", default="logs/test_reasoner_frame.jpg")
    args = parser.parse_args()

    config = load_config(args.config)
    loop_hz = float((config.get("agent", {}) or {}).get("loop_hz", 10))
    reasoning_cfg = config.get("reasoning", {}) or {}

    print(f"config:   {args.config}")
    print(f"provider: {reasoning_cfg.get('provider')}")
    print(f"model:    {reasoning_cfg.get('model')}")
    print(f"base_url: {reasoning_cfg.get('base_url')}")
    print(f"scene:    {args.scene} (expected action: {EXPECTED_BY_SCENE[args.scene]})")
    print()

    frame = render_scene(args.scene)
    save_path = Path(args.save_frame)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), frame)
    print(f"test frame saved to {save_path} (inspect it: the answer must only be in pixels)")
    print()

    reasoner = VLMReasoner(enabled=True, config=config)

    # Whitelist-safe inputs, exactly the shape the agent provides.
    telemetry = {"step": 0, "speed": 0.4, "heading": 0.0}
    perception = {"cue": "unknown", "confidence": 0.3, "backend": "cv"}

    actions: Counter[str] = Counter()
    latencies: list[float] = []
    correct = 0

    for i in range(args.runs):
        telemetry["step"] = i
        started = time.monotonic()
        result = reasoner.analyze(
            frame=frame,
            telemetry=telemetry,
            perception=perception,
            frame_id=i,
        )
        wall = time.monotonic() - started

        latency = result.get("latency_seconds", wall)
        latencies.append(float(latency))

        action = result.get("action")
        actions[str(action)] += 1
        if action == EXPECTED_BY_SCENE[args.scene]:
            correct += 1

        print(
            f"run {i + 1}: available={result.get('available')} "
            f"action={action} conf={result.get('confidence'):.2f} "
            f"puzzle={result.get('puzzle_type')} latency={latency:.2f}s"
        )
        reason = str(result.get("reason", ""))
        print(f"        reason: {reason[:140]}")

    print()
    print("==== SUMMARY ====")
    print(f"runs: {args.runs}   correct: {correct}/{args.runs}")
    print(f"actions: {dict(actions)}")

    if latencies:
        latencies_sorted = sorted(latencies)
        mean = sum(latencies) / len(latencies)
        p95 = latencies_sorted[max(0, math.ceil(0.95 * len(latencies)) - 1)]
        worst = latencies_sorted[-1]
        recommended = math.ceil(p95 * loop_hz * 1.5)
        print(f"latency: mean={mean:.2f}s  p95={p95:.2f}s  worst={worst:.2f}s")
        print(
            f"recommended arbitration.max_reasoning_age_steps: {recommended} "
            f"(p95 * loop_hz {loop_hz:.0f} * 1.5 margin)"
        )

    if correct == 0 and args.runs > 0:
        print()
        print("WARNING: zero correct answers. Check the saved frame, the server")
        print("logs, and the reason lines above before trusting anything else.")


if __name__ == "__main__":
    main()
