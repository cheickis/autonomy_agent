from __future__ import annotations

from typing import Any


def should_call_reasoner(
    perception: dict[str, Any],
    telemetry: dict[str, Any] | None = None,
    config: dict | None = None,
) -> bool:
    """
    Decide whether the VLM reasoner should be called.

    The reasoner should not run every frame because it may be slow.
    We call it only when useful:

      1. reasoning is enabled
      2. perception confidence is low
      3. perception cue is semantic: puzzle/sign/unknown
      4. mock semantic demo is enabled and the current step is inside demo range
    """

    telemetry = telemetry or {}

    reasoning_config = (
        config.get("reasoning", {})
        if config
        else {}
    )

    if not reasoning_config.get("enabled", False):
        return False

    min_confidence = reasoning_config.get("min_confidence", 0.7)
    semantic_cues = set(
        reasoning_config.get(
            "semantic_cues",
            ["puzzle", "sign", "unknown"],
        )
    )

    confidence = perception.get("confidence", 1.0)
    cue = perception.get("cue", "unknown")

    if confidence < min_confidence:
        return True

    if cue in semantic_cues:
        return True

    if reasoning_config.get("mock_semantic_demo", False):
        step = telemetry.get("step", -1)

        if 10 <= step < 20:
            return True

    return False