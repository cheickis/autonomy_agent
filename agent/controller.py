def compute_command(state_info: dict, config: dict | None = None) -> dict:
    """
    Convert high-level state into joystick-style command.
    """

    state = state_info["state"]

    if config is not None:
        control_config = config.get("control", {})
        if state in control_config:
            return dict(control_config[state])

    safety_fallbacks = {
        "stop": {
            "throttle": 0.0,
            "steering": 0.0,
            "brake": 1.0,
        },
        "safe_slow": {
            "throttle": 0.1,
            "steering": 0.0,
            "brake": 0.2,
        },
    }

    return safety_fallbacks.get(
        state,
        {
            "throttle": 0.0,
            "steering": 0.0,
            "brake": 0.5,
        },
    )