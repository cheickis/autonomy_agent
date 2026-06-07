def should_call_reasoner(
    perception: dict,
    telemetry: dict | None = None,
    config: dict | None = None,
) -> bool:
    config = config or {}

    reasoning_config = config.get("reasoning", {})
    enabled = reasoning_config.get("enabled", False)

    if not enabled:
        return False

    min_confidence = reasoning_config.get("min_confidence", 0.7)
    semantic_cues = reasoning_config.get(
        "semantic_cues",
        ["puzzle", "sign", "unknown"],
    )

    confidence = perception.get("confidence", 1.0)
    cue = perception.get("cue")

    if confidence < min_confidence:
        return True

    if cue in semantic_cues:
        return True

    return False