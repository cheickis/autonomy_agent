from agent.reasoning_state import ReasoningState


def test_reasoning_state_initially_empty():
    state = ReasoningState()

    latest = state.get_latest()

    assert latest["available"] is False
    assert latest["action"] is None
    assert latest["confidence"] == 0.0
    assert latest["frame_id"] is None


def test_reasoning_state_update():
    state = ReasoningState()

    result = {
        "action": "turn_left",
        "confidence": 0.82,
        "reason": "The sign indicates a left turn.",
        "source": "vlm_stub",
    }

    state.update(result, frame_id=12)

    latest = state.get_latest()

    assert latest["available"] is True
    assert latest["action"] == "turn_left"
    assert latest["confidence"] == 0.82
    assert latest["reason"] == "The sign indicates a left turn."
    assert latest["source"] == "vlm_stub"
    assert latest["frame_id"] == 12