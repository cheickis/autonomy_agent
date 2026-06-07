from agent.reasoning_gate import should_call_reasoner


def test_reasoning_gate_disabled_even_with_low_confidence():
    perception = {
        "cue": "unknown",
        "confidence": 0.1,
    }

    config = {
        "reasoning": {
            "enabled": False,
            "min_confidence": 0.7,
            "semantic_cues": ["puzzle", "sign", "unknown"],
        }
    }

    assert should_call_reasoner(perception, config=config) is False


def test_reasoning_gate_enabled_low_confidence():
    perception = {
        "cue": "go",
        "confidence": 0.4,
    }

    config = {
        "reasoning": {
            "enabled": True,
            "min_confidence": 0.7,
            "semantic_cues": ["puzzle", "sign", "unknown"],
        }
    }

    assert should_call_reasoner(perception, config=config) is True


def test_reasoning_gate_enabled_semantic_cue():
    perception = {
        "cue": "puzzle",
        "confidence": 0.95,
    }

    config = {
        "reasoning": {
            "enabled": True,
            "min_confidence": 0.7,
            "semantic_cues": ["puzzle", "sign", "unknown"],
        }
    }

    assert should_call_reasoner(perception, config=config) is True


def test_reasoning_gate_enabled_high_confidence_normal_cue():
    perception = {
        "cue": "go",
        "confidence": 0.95,
    }

    config = {
        "reasoning": {
            "enabled": True,
            "min_confidence": 0.7,
            "semantic_cues": ["puzzle", "sign", "unknown"],
        }
    }

    assert should_call_reasoner(perception, config=config) is False