from __future__ import annotations

from typing import Any


# Default cue -> high-level state mapping.
#
# This used to be a hardcoded if/elif chain. It is now config-driven so that on
# event day you can remap the real sim's cue vocabulary in YAML
# (perception.cue_to_state) instead of editing code under time pressure.
DEFAULT_CUE_TO_STATE: dict[str, str] = {
    "stop": "stop",
    "obstacle": "avoid_obstacle",
    "left": "turn_left",
    "right": "turn_right",
    "go": "drive_forward",
}


def update_state(
    perception: dict,
    telemetry: dict,
    config: dict | None = None,
) -> dict:
    """
    Convert perception + telemetry into a high-level driving state.

    Unknown / unmapped cues fall back to "safe_slow", which is also what the
    gated reasoner is expected to resolve.

    Uses defensive .get() access so a single malformed perception/telemetry
    packet from a real adapter cannot crash the control loop.
    """
    cue = perception.get("cue", "unknown")

    try:
        confidence = float(perception.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0

    try:
        speed = float(telemetry.get("speed", 0.0) or 0.0)
    except (TypeError, ValueError):
        speed = 0.0

    perception_config: dict[str, Any] = (config or {}).get("perception", {}) or {}
    try:
        min_confidence = float(perception_config.get("min_confidence", 0.5))
    except (TypeError, ValueError):
        min_confidence = 0.5
    cue_to_state = perception_config.get("cue_to_state", DEFAULT_CUE_TO_STATE)

    if confidence < min_confidence:
        state = "safe_slow"
    else:
        state = cue_to_state.get(cue, "safe_slow")

    return {
        "state": state,
        "speed": speed,
        "cue": cue,
        "confidence": confidence,
    }
