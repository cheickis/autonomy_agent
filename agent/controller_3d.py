# agent/controller_3d.py
#
# 3D superset of agent/controller.py. Adds two optional axes to the command
# vocabulary so a copter can climb/descend and strafe:
#     lift    -> vertical-rate intent (+up),   -1.0 .. 1.0
#     lateral -> body strafe (+right),         -1.0 .. 1.0
# Both default to 0.0, so any state/config that omits them produces the exact
# 2D command compute_command() in controller.py would have produced. Ground
# vehicles ignore the extra axes entirely.
#
# OPT-IN: nothing imports this yet. The PX4 copter path uses it by importing
# `compute_command_3d` instead of controller.compute_command (one-line swap in
# the loop / a 3D-aware loop). The original controller is untouched.

from __future__ import annotations

from typing import Any


SAFE_SLOW_MAX_THROTTLE = 0.1


DEFAULT_COMMANDS: dict[str, dict[str, float]] = {
    "drive_forward": {"throttle": 0.5, "steering": 0.0, "brake": 0.0,
                      "lift": 0.0, "lateral": 0.0},
    "safe_slow": {"throttle": SAFE_SLOW_MAX_THROTTLE, "steering": 0.0,
                  "brake": 0.2, "lift": 0.0, "lateral": 0.0},
    "turn_left": {"throttle": 0.3, "steering": -0.6, "brake": 0.0,
                  "lift": 0.0, "lateral": 0.0},
    "turn_right": {"throttle": 0.3, "steering": 0.6, "brake": 0.0,
                   "lift": 0.0, "lateral": 0.0},
    "avoid_obstacle": {"throttle": 0.0, "steering": 0.0, "brake": 0.8,
                       "lift": 0.0, "lateral": 0.0},
    "stop": {"throttle": 0.0, "steering": 0.0, "brake": 1.0,
             "lift": 0.0, "lateral": 0.0},
    "emergency_stop": {"throttle": 0.0, "steering": 0.0, "brake": 1.0,
                       "lift": 0.0, "lateral": 0.0},
    "unknown": {"throttle": 0.0, "steering": 0.0, "brake": 1.0,
                "lift": 0.0, "lateral": 0.0},
    # 3D-only states. Map cues to these in `perception.cue_to_state` /
    # `controller` config to drive altitude and lateral segments.
    "climb": {"throttle": 0.0, "steering": 0.0, "brake": 0.0,
              "lift": 0.6, "lateral": 0.0},
    "descend": {"throttle": 0.0, "steering": 0.0, "brake": 0.0,
                "lift": -0.6, "lateral": 0.0},
    "strafe_left": {"throttle": 0.0, "steering": 0.0, "brake": 0.0,
                    "lift": 0.0, "lateral": -0.6},
    "strafe_right": {"throttle": 0.0, "steering": 0.0, "brake": 0.0,
                     "lift": 0.0, "lateral": 0.6},
}


def _sanitize_command(command: dict[str, Any]) -> dict[str, float]:
    """
    Ensure every command has valid joystick-style fields.

    Output contract:
        throttle: 0.0 to 1.0
        steering: -1.0 to 1.0
        brake: 0.0 to 1.0
        lift: -1.0 to 1.0      (+up; 0 for 2D vehicles)
        lateral: -1.0 to 1.0   (+right; 0 for 2D vehicles)
    """
    throttle = float(command.get("throttle", 0.0))
    steering = float(command.get("steering", 0.0))
    brake = float(command.get("brake", 0.0))
    lift = float(command.get("lift", 0.0))
    lateral = float(command.get("lateral", 0.0))

    throttle = max(0.0, min(1.0, throttle))
    steering = max(-1.0, min(1.0, steering))
    brake = max(0.0, min(1.0, brake))
    lift = max(-1.0, min(1.0, lift))
    lateral = max(-1.0, min(1.0, lateral))

    return {
        "throttle": throttle,
        "steering": steering,
        "brake": brake,
        "lift": lift,
        "lateral": lateral,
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
        command["throttle"] = min(command["throttle"], SAFE_SLOW_MAX_THROTTLE)
        command["brake"] = max(command["brake"], 0.2)

    return command


def compute_command_3d(
    state: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, float]:
    """
    Convert a high-level agent state into a 3D joystick-style command.

    Identical to controller.compute_command for any 2D state (lift/lateral come
    out 0.0); adds altitude/strafe for copter states and for any config that
    sets lift/lateral on a state.
    """
    state_name = state.get("state", "unknown")

    controller_config = {}
    if config:
        controller_config = config.get("controller", {}) or {}

    default_command = DEFAULT_COMMANDS.get(state_name, DEFAULT_COMMANDS["unknown"])
    configured_command = controller_config.get(state_name, default_command)

    command = _sanitize_command(configured_command)
    command = _apply_state_safety_limits(state_name=state_name, command=command)

    return command
