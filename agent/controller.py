def compute_command(state_info: dict) -> dict:
    """
    Convert high-level state into joystick-style command.
    """

    state = state_info["state"]

    if state == "stop":
        return {
            "throttle": 0.0,
            "steering": 0.0,
            "brake": 1.0,
        }

    if state == "avoid_obstacle":
        return {
            "throttle": 0.1,
            "steering": -0.5,
            "brake": 0.3,
        }

    if state == "turn_left":
        return {
            "throttle": 0.3,
            "steering": -0.6,
            "brake": 0.0,
        }

    if state == "turn_right":
        return {
            "throttle": 0.3,
            "steering": 0.6,
            "brake": 0.0,
        }

    if state == "drive_forward":
        return {
            "throttle": 0.5,
            "steering": 0.0,
            "brake": 0.0,
        }

    return {
        "throttle": 0.1,
        "steering": 0.0,
        "brake": 0.2,
    }