def compute_command(state_info: dict, config: dict | None = None) -> dict:
    """
    Convert high-level state into joystick-style command.
    """

    state = state_info["state"]

    if config is not None:
        control_config = config.get("control", {})
        if state in control_config:
            return control_config[state]

    fallback_commands = {
        "stop": {
            "throttle": 0.0,
            "steering": 0.0,
            "brake": 1.0,
        },
        "avoid_obstacle": {
            "throttle": 0.1,
            "steering": -0.5,
            "brake": 0.3,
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
        "drive_forward": {
            "throttle": 0.5,
            "steering": 0.0,
            "brake": 0.0,
        },
        "safe_slow": {
            "throttle": 0.1,
            "steering": 0.0,
            "brake": 0.2,
        },
    }

    return fallback_commands.get(
        state,
        {
            "throttle": 0.0,
            "steering": 0.0,
            "brake": 0.5,
        },
    )