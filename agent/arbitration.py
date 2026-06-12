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
        "reasoning_cue_context": latest_reasoning.get("cue_context"),
        "reasoning_latency_seconds": latest_reasoning.get("latency_seconds"),
    }


def _evaluate_reasoning(
    latest_reasoning: dict[str, Any],
    current_step: int | None,
    reasoning_frame_id: int | None,
    min_confidence: float,
    max_reasoning_age_steps: int,
    current_cue: str | None = None,
) -> tuple[bool, str, int | None]:
    """
    Decide whether the latest reasoning result is usable right now.

    Returns (usable, reason, age_steps). The reason strings are unchanged from
    the previous implementation so existing dashboards/tests keep working.
    """
    if not latest_reasoning.get("available", False):
        return False, "no_reasoning_available", None

    reasoning_action = latest_reasoning.get("action")
    if reasoning_action not in VALID_REASONING_ACTIONS:
        return False, "invalid_reasoning_action", None

    reasoning_confidence = latest_reasoning.get("confidence", 0.0)
    if reasoning_confidence < min_confidence:
        return False, "reasoning_confidence_too_low", None

    # CONTEXT MATCH RULE: a result computed for one perception cue must not
    # control the vehicle when the live cue has changed (e.g. a turn_left
    # answered at a sign must not steer the agent after the scene moved on).
    # KNOWN LIMITATION: cue granularity is coarse. Two different puzzles that
    # both cue "unknown" will match, so stale cross-scene overrides can still
    # bleed through within the age window. The age check below is the backstop.
    reasoning_cue_context = latest_reasoning.get("cue_context")
    if (
        reasoning_cue_context is not None
        and current_cue is not None
        and str(reasoning_cue_context) != str(current_cue)
    ):
        return False, "reasoning_context_mismatch", None

    age_steps: int | None = None
    if current_step is not None and reasoning_frame_id is not None:
        age_steps = current_step - reasoning_frame_id

        if age_steps < 0:
            return False, "reasoning_result_from_future", age_steps

        if age_steps > max_reasoning_age_steps:
            return False, "reasoning_result_too_old", age_steps

    return True, "reasoning_override", age_steps


def arbitrate_state(
    state_info: dict[str, Any],
    latest_reasoning: dict[str, Any],
    telemetry: dict[str, Any] | None = None,
    config: dict | None = None,
    reasoning_pending: bool = False,
) -> dict[str, Any]:
    """
    Combine fast state-machine output with latest background reasoning.

    Safety rule:
      Fast safety-critical states always win.

    Freshness rule:
      Reasoning is only valid for a small number of frames. This prevents an old
      VLM result from controlling the agent forever. NOTE: tune
      arbitration.max_reasoning_age_steps to your MEASURED real VLM latency.
      The mock default of 3 is far too tight for a real model that takes
      seconds per inference; at 10Hz that result lands 10-30+ steps late and
      would always be rejected as stale.

    Pending rule (new):
      If perception asked for reasoning this step (reasoning_pending=True) but
      no usable result is available yet, the agent HOLDS at a cautious state
      (arbitration.reasoning_pending_state, default "safe_slow") instead of
      acting on an uncertain fast cue. This is the "stop and think at the
      puzzle" behavior, and it stops the fast loop from racing past the cue and
      then rejecting the VLM answer as stale. Safety-critical fast states still
      win over the hold.
    """

    telemetry = telemetry or {}

    arbitration_config = config.get("arbitration", {}) if config else {}

    min_confidence = arbitration_config.get("min_reasoning_confidence", 0.75)
    max_reasoning_age_steps = arbitration_config.get("max_reasoning_age_steps", 3)
    pending_state = arbitration_config.get("reasoning_pending_state", "safe_slow")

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

    # 1. Safety always wins, regardless of reasoning or pending state.
    if original_state in SAFETY_CRITICAL_STATES:
        final_state["arbitration"]["reason"] = "safety_state_has_priority"
        return final_state

    # 2. Use reasoning if it is usable.
    usable, why, age_steps = _evaluate_reasoning(
        latest_reasoning=latest_reasoning,
        current_step=current_step,
        reasoning_frame_id=reasoning_frame_id,
        min_confidence=min_confidence,
        max_reasoning_age_steps=max_reasoning_age_steps,
        current_cue=state_info.get("cue"),
    )

    final_state["arbitration"]["reasoning_age_steps"] = age_steps

    if usable:
        final_state["state"] = latest_reasoning.get("action")

        final_arbitration = {
            "used_reasoning": True,
            "reason": "reasoning_override",
            "original_state": original_state,
            "current_step": current_step,
            "reasoning_age_steps": age_steps,
        }
        final_arbitration.update(_reasoning_metadata(latest_reasoning))
        final_state["arbitration"] = final_arbitration
        return final_state

    # 3. Reasoning not usable. If we were waiting on it, hold instead of acting
    #    on the uncertain fast cue.
    if reasoning_pending:
        final_state["state"] = pending_state
        final_state["arbitration"]["reason"] = f"holding_for_reasoning:{why}"
        return final_state

    # 4. No reasoning wanted this step; keep the fast state.
    final_state["arbitration"]["reason"] = why
    return final_state
