from __future__ import annotations

from typing import Any

from agent.mission_memory import MissionMemory


def build_mission_context(
    memory: MissionMemory,
    *,
    telemetry: dict[str, Any],
    perception: dict[str, Any],
) -> dict[str, Any]:
    """
    Build compact context that can be passed to reasoning, logging,
    or dashboard explanation.

    This should stay small so it can later be included in VLM prompts.
    """

    snapshot = memory.snapshot()

    return {
        "mission_phase": snapshot["mission_phase"],
        "last_instruction": snapshot["last_instruction"],
        "last_puzzle_type": snapshot["last_puzzle_type"],
        "last_reasoning_action": snapshot["last_reasoning_action"],
        "last_reasoning_confidence": snapshot["last_reasoning_confidence"],
        "last_safety_event": snapshot["last_safety_event"],
        "turn_count": len(snapshot["turns_taken"]),
        "stops_seen": snapshot["stops_seen"],
        "obstacles_seen": snapshot["obstacles_seen"],
        "current_step": telemetry.get("step"),
        "current_speed": telemetry.get("speed"),
        "current_cue": perception.get("cue"),
        "current_confidence": perception.get("confidence"),
    }


def explain_decision(
    *,
    raw_state: str,
    final_state: str,
    arbitration: dict[str, Any],
    mission_context: dict[str, Any],
) -> str:
    """
    Human-readable one-line decision explanation for logs/dashboard.
    """

    arbitration_reason = arbitration.get("reason", "unknown")
    mission_phase = mission_context.get("mission_phase", "unknown")
    last_instruction = mission_context.get("last_instruction")

    if arbitration_reason == "safety_state_has_priority":
        return (
            f"Safety priority active during {mission_phase}: "
            f"raw state {raw_state} was kept as final state {final_state}."
        )

    if arbitration_reason == "reasoning_override":
        reasoning_action = arbitration.get("reasoning_action")
        reasoning_confidence = arbitration.get("reasoning_confidence", 0.0)
        puzzle_type = arbitration.get("reasoning_puzzle_type", "unknown")

        return (
            f"Reasoning override during {mission_phase}: "
            f"{puzzle_type} suggested {reasoning_action} "
            f"with confidence {reasoning_confidence:.2f}, "
            f"so final state became {final_state}."
        )

    if arbitration_reason.startswith("holding_for_reasoning:"):
        why = arbitration_reason.split(":", 1)[1]
        return (
            f"Perception requested reasoning during {mission_phase} but no "
            f"usable result was ready ({why}), so the agent held at cautious "
            f"state {final_state} instead of acting on the uncertain fast cue."
        )

    if arbitration_reason == "reasoning_context_mismatch":
        stale_context = arbitration.get("reasoning_cue_context")
        return (
            f"A reasoning result computed for cue '{stale_context}' no longer "
            f"matched the live scene during {mission_phase}, so it was "
            f"discarded and the agent kept fast state {final_state}."
        )

    if arbitration_reason == "reasoning_result_too_old":
        return (
            f"Reasoning was stale during {mission_phase}, "
            f"so the agent kept raw state {raw_state} as final state {final_state}."
        )

    if arbitration_reason == "reasoning_confidence_too_low":
        return (
            f"Reasoning confidence was too low during {mission_phase}, "
            f"so the agent kept raw state {raw_state}."
        )

    if arbitration_reason == "no_reasoning_available":
        if last_instruction:
            return (
                f"No fresh reasoning was available during {mission_phase}; "
                f"last remembered instruction was {last_instruction}, "
                f"but final state used current fast state {final_state}."
            )

        return (
            f"No fresh reasoning was available during {mission_phase}; "
            f"final state used current fast state {final_state}."
        )

    return (
        f"Decision made during {mission_phase}: "
        f"raw state {raw_state}, final state {final_state}, "
        f"arbitration reason {arbitration_reason}."
    )