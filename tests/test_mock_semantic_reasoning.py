from agent.arbitration import arbitrate_state
from agent.reasoner import VLMReasoner
from agent.reasoning_gate import should_call_reasoner


def test_mock_semantic_demo_triggers_gate_inside_demo_range():
    config = {
        "reasoning": {
            "enabled": True,
            "min_confidence": 0.7,
            "mock_semantic_demo": True,
            "semantic_cues": ["puzzle", "sign", "unknown"],
        }
    }

    perception = {
        "cue": "go",
        "confidence": 0.95,
    }

    telemetry = {
        "step": 12,
    }

    assert should_call_reasoner(
        perception,
        telemetry,
        config=config,
    ) is True


def test_mock_semantic_demo_does_not_trigger_gate_outside_demo_range():
    config = {
        "reasoning": {
            "enabled": True,
            "min_confidence": 0.7,
            "mock_semantic_demo": True,
            "semantic_cues": ["puzzle", "sign", "unknown"],
        }
    }

    perception = {
        "cue": "go",
        "confidence": 0.95,
    }

    telemetry = {
        "step": 30,
    }

    assert should_call_reasoner(
        perception,
        telemetry,
        config=config,
    ) is False


def test_mock_reasoner_returns_turn_left_inside_demo_range():
    config = {
        "reasoning": {
            "enabled": True,
            "mock_semantic_demo": True,
        }
    }

    reasoner = VLMReasoner(
        enabled=True,
        config=config,
    )

    result = reasoner.analyze(
        frame=None,
        telemetry={"step": 12},
    )

    assert result["action"] == "turn_left"
    assert result["confidence"] == 0.92
    assert result["source"] == "mock_vlm"


def test_mock_reasoning_can_override_fast_state_through_arbitration():
    config = {
        "arbitration": {
            "min_reasoning_confidence": 0.75,
            "max_reasoning_age_steps": 3,
        }
    }

    fast_state = {
        "state": "drive_forward",
    }

    latest_reasoning = {
        "available": True,
        "action": "turn_left",
        "confidence": 0.92,
        "reason": "Mock semantic sign indicates turn left.",
        "source": "mock_vlm",
        "frame_id": 12,
    }

    telemetry = {
        "step": 13,
    }

    result = arbitrate_state(
        state_info=fast_state,
        latest_reasoning=latest_reasoning,
        telemetry=telemetry,
        config=config,
    )

    assert result["state"] == "turn_left"
    assert result["arbitration"]["used_reasoning"] is True
    assert result["arbitration"]["reason"] == "reasoning_override"