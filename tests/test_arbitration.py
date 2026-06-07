from agent.arbitration import arbitrate_state


def test_arbitration_uses_fast_state_when_no_reasoning_available():
    state_info = {
        "state": "drive_forward",
    }

    latest_reasoning = {
        "available": False,
        "action": None,
        "confidence": 0.0,
    }

    result = arbitrate_state(
        state_info=state_info,
        latest_reasoning=latest_reasoning,
    )

    assert result["state"] == "drive_forward"
    assert result["arbitration"]["used_reasoning"] is False
    assert result["arbitration"]["reason"] == "no_reasoning_available"


def test_arbitration_uses_reasoning_when_confident_valid_and_fresh():
    state_info = {
        "state": "drive_forward",
    }

    latest_reasoning = {
        "available": True,
        "action": "turn_left",
        "confidence": 0.9,
        "frame_id": 12,
    }

    telemetry = {
        "step": 13,
    }

    result = arbitrate_state(
        state_info=state_info,
        latest_reasoning=latest_reasoning,
        telemetry=telemetry,
    )

    assert result["state"] == "turn_left"
    assert result["arbitration"]["used_reasoning"] is True
    assert result["arbitration"]["reason"] == "reasoning_override"
    assert result["arbitration"]["original_state"] == "drive_forward"


def test_arbitration_rejects_old_reasoning():
    state_info = {
        "state": "drive_forward",
    }

    latest_reasoning = {
        "available": True,
        "action": "turn_left",
        "confidence": 0.9,
        "frame_id": 12,
    }

    telemetry = {
        "step": 20,
    }

    config = {
        "arbitration": {
            "min_reasoning_confidence": 0.75,
            "max_reasoning_age_steps": 3,
        }
    }

    result = arbitrate_state(
        state_info=state_info,
        latest_reasoning=latest_reasoning,
        telemetry=telemetry,
        config=config,
    )

    assert result["state"] == "drive_forward"
    assert result["arbitration"]["used_reasoning"] is False
    assert result["arbitration"]["reason"] == "reasoning_result_too_old"


def test_arbitration_rejects_low_confidence_reasoning():
    state_info = {
        "state": "drive_forward",
    }

    latest_reasoning = {
        "available": True,
        "action": "turn_left",
        "confidence": 0.4,
        "frame_id": 12,
    }

    telemetry = {
        "step": 13,
    }

    result = arbitrate_state(
        state_info=state_info,
        latest_reasoning=latest_reasoning,
        telemetry=telemetry,
    )

    assert result["state"] == "drive_forward"
    assert result["arbitration"]["used_reasoning"] is False
    assert result["arbitration"]["reason"] == "reasoning_confidence_too_low"


def test_arbitration_rejects_invalid_reasoning_action():
    state_info = {
        "state": "drive_forward",
    }

    latest_reasoning = {
        "available": True,
        "action": "fly_up",
        "confidence": 0.95,
        "frame_id": 12,
    }

    telemetry = {
        "step": 13,
    }

    result = arbitrate_state(
        state_info=state_info,
        latest_reasoning=latest_reasoning,
        telemetry=telemetry,
    )

    assert result["state"] == "drive_forward"
    assert result["arbitration"]["used_reasoning"] is False
    assert result["arbitration"]["reason"] == "invalid_reasoning_action"


def test_arbitration_keeps_safety_state_over_reasoning():
    state_info = {
        "state": "avoid_obstacle",
    }

    latest_reasoning = {
        "available": True,
        "action": "drive_forward",
        "confidence": 0.99,
        "frame_id": 12,
    }

    telemetry = {
        "step": 13,
    }

    result = arbitrate_state(
        state_info=state_info,
        latest_reasoning=latest_reasoning,
        telemetry=telemetry,
    )

    assert result["state"] == "avoid_obstacle"
    assert result["arbitration"]["used_reasoning"] is False
    assert result["arbitration"]["reason"] == "safety_state_has_priority"