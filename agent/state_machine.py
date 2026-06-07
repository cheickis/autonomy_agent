def update_state(perception: dict, telemetry: dict, config: dict | None = None) -> dict:
    """
    Convert perception + telemetry into a high-level driving state.
    """

    cue = perception["cue"]
    confidence = perception["confidence"]
    speed = telemetry["speed"]

    min_confidence = 0.5
    if config is not None:
        min_confidence = config.get("perception", {}).get("min_confidence", 0.5)

    if confidence < min_confidence:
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