from __future__ import annotations

from typing import Any


VALID_ACTIONS = {
    "drive_forward",
    "turn_left",
    "turn_right",
    "stop",
    "avoid_obstacle",
}


VALID_PUZZLE_TYPES = {
    "none",
    "direction_sign",
    "text_instruction",
    "blocked_path",
    "obstacle",
    "stop_instruction",
    "color_marker",
    "shape_marker",
    "maze_or_path_choice",
    "unknown",
}


VALID_RISK_LEVELS = {
    "low",
    "medium",
    "high",
    "unknown",
}


def clamp_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0

    return max(0.0, min(1.0, confidence))


def normalize_action(action: Any) -> str | None:
    if action is None:
        return None

    action_str = str(action).strip().lower()

    if action_str in VALID_ACTIONS:
        return action_str

    return None


def normalize_puzzle_type(value: Any) -> str:
    if value is None:
        return "unknown"

    puzzle_type = str(value).strip().lower()

    if puzzle_type in VALID_PUZZLE_TYPES:
        return puzzle_type

    return "unknown"


def normalize_risk(value: Any) -> str:
    if value is None:
        return "unknown"

    risk = str(value).strip().lower()

    if risk in VALID_RISK_LEVELS:
        return risk

    return "unknown"


def normalize_observations(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, list):
        return [str(item) for item in value]

    return [str(value)]


def build_reasoning_result(
    *,
    available: bool,
    action: Any,
    confidence: Any,
    reason: Any,
    source: str,
    observations: Any = None,
    risk: Any = None,
    puzzle_type: Any = None,
    frame_id: int | None = None,
) -> dict[str, Any]:
    normalized_action = normalize_action(action)

    if available and normalized_action is None:
        return {
            "available": False,
            "action": None,
            "confidence": 0.0,
            "reason": f"invalid_action:{action}",
            "source": source,
            "observations": normalize_observations(observations),
            "risk": normalize_risk(risk),
            "puzzle_type": normalize_puzzle_type(puzzle_type),
            "frame_id": frame_id,
        }

    return {
        "available": bool(available),
        "action": normalized_action,
        "confidence": clamp_confidence(confidence),
        "reason": str(reason),
        "source": source,
        "observations": normalize_observations(observations),
        "risk": normalize_risk(risk),
        "puzzle_type": normalize_puzzle_type(puzzle_type),
        "frame_id": frame_id,
    }