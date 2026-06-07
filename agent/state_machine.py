def update_state(perception: dict, telemetry: dict) -> dict:
    """
    Convert perception + telemetry into a high-level driving state.
    """

    cue = perception["cue"]
    confidence = perception["confidence"]
    speed = telemetry["speed"]

    if confidence < 0.5:
        state = "safe_slow"
    elif cue == "stop":
        state = "stop"
    elif cue == "obstacle":
        state = "avoid_obstacle"
    elif cue == "left":
        state = "turn_left"
    elif cue == "right":
        state = "turn_right"
    elif cue == "go":
        state = "drive_forward"
    else:
        state = "safe_slow"

    return {
        "state": state,
        "speed": speed,
        "cue": cue,
        "confidence": confidence,
    }