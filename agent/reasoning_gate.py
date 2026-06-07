# agent/reasoning_gate.py

from __future__ import annotations

from typing import Any


def should_call_reasoner(
    perception: dict[str, Any],
    telemetry: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> bool:
    """
    Decide whether the current frame should be sent to the background reasoner.

    The fast control loop should not call the VLM every frame.

    We call the reasoner when:
        - reasoning is enabled
        - perception confidence is low
        - cue is semantic: sign, puzzle, unknown
        - mock semantic demo is active
    """
    if not config:
        return False

    reasoning_config = config.get("reasoning", {}) or {}

    if not reasoning_config.get("enabled", False):
        return False

    telemetry = telemetry or {}

    cue = perception.get("cue", "unknown")
    confidence = float(perception.get("confidence", 1.0))

    semantic_cues = set(
        reasoning_config.get(
            "semantic_cues",
            ["puzzle", "sign", "unknown"],
        )
    )

    if cue in semantic_cues:
        return True

    min_confidence = float(reasoning_config.get("min_confidence", 0.7))

    if confidence < min_confidence:
        return True

    if reasoning_config.get("mock_semantic_demo", False):
        scenario = telemetry.get("scenario", "")

        if scenario in {"sign_left", "sign_right", "puzzle"}:
            return True

    return False