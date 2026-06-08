from __future__ import annotations

from typing import Any


SAFETY_CRITICAL_STATES = {
    "stop",
    "avoid_obstacle",
    "emergency_stop",
}


VALID_REASONING_ACTIONS = {
    "drive_forward",
    "turn_left",
    "turn_right",
    "stop",
    "avoid_obstacle",
}


def _reasoning_metadata(latest_reasoning: dict[str, Any]) -> dict[str, Any]:
    return {
        "reasoning_action": latest_reasoning.get("action"),
        "reasoning_confidence": latest_reasoning.get("confidence", 0.0),
        "reasoning_frame_id": latest_reasoning.get("frame_id"),
        "reasoning_source": latest_reasoning.get("source"),
        "reasoning_reason": latest_reasoning.get("reason"),
        "reasoning_puzzle_type": latest_reasoning.get("puzzle_type"),
        "reasoning_risk": latest_reasoning.get("risk"),
        "reasoning_observations": latest_reasoning.get("observations", []),
    }


def arbitrate_state(
    state_info: dict[str, Any],
    latest_reasoning: dict[str, Any],
    telemetry: dict[str, Any] | None = None,
    config: dict | None = None,
) -> dict[str, Any]:
    """
    Combine fast state-machine output with latest background reasoning.

    Safety rule:
      Fast safety-critical states always win.

    Freshness rule:
      Reasoning is only valid for a small number of frames.
      This prevents an old VLM result from controlling the agent forever.
    """

    telemetry = telemetry or {}

    arbitration_config = config.get("arbitration", {}) if config else {}

    min_confidence = arbitration_config.get("min_reasoning_confidence", 0.75)
    max_reasoning_age_steps = arbitration_config.get("max_reasoning_age_steps", 3)

    current_step = telemetry.get("step")
    reasoning_frame_id = latest_reasoning.get("frame_id")

    original_state = state_info.get("state", "unknown")
    final_state = dict(state_info)

    base_arbitration = {
        "used_reasoning": False,
        "reason": "fast_state_used",
        "original_state": original_state,
        "current_step": current_step,
        "reasoning_age_steps": None,
    }
    base_arbitration.update(_reasoning_metadata(latest_reasoning))

    final_state["arbitration"] = base_arbitration

    if original_state in SAFETY_CRITICAL_STATES:
        final_state["arbitration"]["reason"] = "safety_state_has_priority"
        return final_state

    if not latest_reasoning.get("available", False):
        final_state["arbitration"]["reason"] = "no_reasoning_available"
        return final_state

    reasoning_action = latest_reasoning.get("action")
    reasoning_confidence = latest_reasoning.get("confidence", 0.0)

    if reasoning_action not in VALID_REASONING_ACTIONS:
        final_state["arbitration"]["reason"] = "invalid_reasoning_action"
        return final_state

    if reasoning_confidence < min_confidence:
        final_state["arbitration"]["reason"] = "reasoning_confidence_too_low"
        return final_state

    if current_step is not None and reasoning_frame_id is not None:
        reasoning_age_steps = current_step - reasoning_frame_id
        final_state["arbitration"]["reasoning_age_steps"] = reasoning_age_steps

        if reasoning_age_steps < 0:
            final_state["arbitration"]["reason"] = "reasoning_result_from_future"
            return final_state

        if reasoning_age_steps > max_reasoning_age_steps:
            final_state["arbitration"]["reason"] = "reasoning_result_too_old"
            return final_state

    final_state["state"] = reasoning_action

    final_arbitration = {
        "used_reasoning": True,
        "reason": "reasoning_override",
        "original_state": original_state,
        "current_step": current_step,
        "reasoning_age_steps": (
            current_step - reasoning_frame_id
            if current_step is not None and reasoning_frame_id is not None
            else None
        ),
    }
    final_arbitration.update(_reasoning_metadata(latest_reasoning))

    final_state["arbitration"] = final_arbitration

    return final_state