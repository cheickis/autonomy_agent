import pytest
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]   # tests/ -> repo root

from adapters.mock_adapter import MockAdapter
from agent.config import load_config
from agent.controller import compute_command
from agent.state_machine import update_state
from agent.reasoning_gate import should_call_reasoner

@pytest.fixture
def config():
    return load_config(REPO_ROOT / "config" / "settings.yaml")


def test_go_command(config):
    perception = {"cue": "go", "confidence": 0.9}
    telemetry = {"speed": 0.0}

    state = update_state(perception, telemetry, config=config)
    command = compute_command(state, config=config)

    assert state["state"] == "drive_forward"
    assert command["throttle"] > 0
    assert command["brake"] == 0.0


def test_stop_command(config):
    perception = {"cue": "stop", "confidence": 0.95}
    telemetry = {"speed": 1.0}

    state = update_state(perception, telemetry, config=config)
    command = compute_command(state, config=config)

    assert state["state"] == "stop"
    assert command["throttle"] == 0.0
    assert command["brake"] == 1.0


def test_left_command(config):
    perception = {"cue": "left", "confidence": 0.85}
    telemetry = {"speed": 1.0}

    state = update_state(perception, telemetry, config=config)
    command = compute_command(state, config=config)

    assert state["state"] == "turn_left"
    assert command["steering"] < 0


def test_right_command(config):
    perception = {"cue": "right", "confidence": 0.85}
    telemetry = {"speed": 1.0}

    state = update_state(perception, telemetry, config=config)
    command = compute_command(state, config=config)

    assert state["state"] == "turn_right"
    assert command["steering"] > 0


def test_low_confidence_safe_slow(config):
    perception = {"cue": "go", "confidence": 0.2}
    telemetry = {"speed": 1.0}

    state = update_state(perception, telemetry, config=config)
    command = compute_command(state, config=config)

    assert state["state"] == "safe_slow"
    assert command["throttle"] <= 0.1
    assert command["brake"] > 0


def test_mock_adapter_uses_scenario_duration_config():
    config = {
        "mock": {
            "scenario_duration_steps": 2,
            "max_speed": 5.0,
        }
    }

    adapter = MockAdapter(config=config)

    assert adapter.get_telemetry()["scenario"] == "go"

    adapter.send_command(throttle=0.0, steering=0.0, brake=0.0)
    assert adapter.get_telemetry()["scenario"] == "go"

    adapter.send_command(throttle=0.0, steering=0.0, brake=0.0)
    assert adapter.get_telemetry()["scenario"] == "left"


def test_mock_adapter_uses_max_speed_config():
    config = {
        "mock": {
            "scenario_duration_steps": 30,
            "max_speed": 0.2,
        }
    }

    adapter = MockAdapter(config=config)

    for _ in range(20):
        adapter.send_command(throttle=1.0, steering=0.0, brake=0.0)

    assert adapter.get_telemetry()["speed"] <= 0.2

def test_mock_mission_status_initially_active():
    adapter = MockAdapter()

    status = adapter.get_mission_status()

    assert status["active"] is True
    assert status["completed"] is False
    assert status["failed"] is False


def test_mock_mission_status_completes_after_150_steps():
    adapter = MockAdapter()

    for _ in range(150):
        adapter.send_command(throttle=0.0, steering=0.0, brake=0.0)

    status = adapter.get_mission_status()

    assert status["active"] is False
    assert status["completed"] is True
    assert status["failed"] is False
    assert status["reason"] == "mock_mission_complete"




def test_reasoning_gate_disabled():
    perception = {"cue": "unknown", "confidence": 0.1}
    config = {"reasoning": {"enabled": False}}

    assert should_call_reasoner(perception, config=config) is False


def test_reasoning_gate_low_confidence_enabled():
    perception = {"cue": "go", "confidence": 0.4}
    config = {"reasoning": {"enabled": True, "min_confidence": 0.7}}

    assert should_call_reasoner(perception, config=config) is True


def test_reasoning_gate_semantic_cue_enabled():
    perception = {"cue": "puzzle", "confidence": 0.95}
    config = {
        "reasoning": {
            "enabled": True,
            "min_confidence": 0.7,
            "semantic_cues": ["puzzle", "sign", "unknown"],
        }
    }

    assert should_call_reasoner(perception, config=config) is True