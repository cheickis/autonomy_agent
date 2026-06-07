# agent/controller.py

from __future__ import annotations

from typing import Any


SAFE_SLOW_MAX_THROTTLE = 0.1


DEFAULT_COMMANDS: dict[str, dict[str, float]] = {
    "drive_forward": {
        "throttle": 0.5,
        "steering": 0.0,
        "brake": 0.0,
    },
    "safe_slow": {
        "throttle": SAFE_SLOW_MAX_THROTTLE,
        "steering": 0.0,
        "brake": 0.2,
    },
    "turn_left": {
        "throttle": 0.3,
        "steering": -0.6,
        "brake": 0.0,
    },
    "turn_right": {
        "throttle": 0.3,
        "steering": 0.6,
        "brake": 0.0,
    },
    "avoid_obstacle": {
        "throttle": 0.0,
        "steering": 0.0,
        "brake": 0.8,
    },
    "stop": {
        "throttle": 0.0,
        "steering": 0.0,
        "brake": 1.0,
    },
    "emergency_stop": {
        "throttle": 0.0,
        "steering": 0.0,
        "brake": 1.0,
    },
    "unknown": {
        "throttle": 0.0,
        "steering": 0.0,
        "brake": 1.0,
    },
}


def _sanitize_command(command: dict[str, Any]) -> dict[str, float]:
    """
    Ensure every command has valid joystick-style fields.

    Output contract:
        throttle: 0.0 to 1.0
        steering: -1.0 to 1.0
        brake: 0.0 to 1.0
    """
    throttle = float(command.get("throttle", 0.0))
    steering = float(command.get("steering", 0.0))
    brake = float(command.get("brake", 0.0))

    throttle = max(0.0, min(1.0, throttle))
    steering = max(-1.0, min(1.0, steering))
    brake = max(0.0, min(1.0, brake))

    return {
        "throttle": throttle,
        "steering": steering,
        "brake": brake,
    }


def _apply_state_safety_limits(
    state_name: str,
    command: dict[str, float],
) -> dict[str, float]:
    """
    Apply final safety limits based on the selected high-level state.

    This prevents config mistakes from making cautious states too aggressive.
    """
    command = dict(command)

    if state_name == "safe_slow":
        command["throttle"] = min(
            command["throttle"],
            SAFE_SLOW_MAX_THROTTLE,
        )
        command["brake"] = max(
            command["brake"],
            0.2,
        )

    return command


def compute_command(
    state: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, float]:
    """
    Convert a high-level agent state into joystick-style control commands.

    Example states:
        drive_forward
        safe_slow
        turn_left
        turn_right
        avoid_obstacle
        stop
        emergency_stop
    """
    state_name = state.get("state", "unknown")

    controller_config = {}
    if config:
        controller_config = config.get("controller", {}) or {}

    default_command = DEFAULT_COMMANDS.get(
        state_name,
        DEFAULT_COMMANDS["unknown"],
    )

    configured_command = controller_config.get(state_name, default_command)

    command = _sanitize_command(configured_command)
    command = _apply_state_safety_limits(
        state_name=state_name,
        command=command,
    )

    return command