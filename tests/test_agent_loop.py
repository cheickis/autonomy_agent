from agent.controller import compute_command
from agent.state_machine import update_state
from adapters.mock_adapter import MockAdapter

def test_go_command():
    perception = {"cue": "go", "confidence": 0.9}
    telemetry = {"speed": 0.0}

    state = update_state(perception, telemetry)
    command = compute_command(state)

    assert state["state"] == "drive_forward"
    assert command["throttle"] > 0
    assert command["brake"] == 0.0


def test_stop_command():
    perception = {"cue": "stop", "confidence": 0.95}
    telemetry = {"speed": 1.0}

    state = update_state(perception, telemetry)
    command = compute_command(state)

    assert state["state"] == "stop"
    assert command["throttle"] == 0.0
    assert command["brake"] == 1.0


def test_left_command():
    perception = {"cue": "left", "confidence": 0.85}
    telemetry = {"speed": 1.0}

    state = update_state(perception, telemetry)
    command = compute_command(state)

    assert state["state"] == "turn_left"
    assert command["steering"] < 0


def test_right_command():
    perception = {"cue": "right", "confidence": 0.85}
    telemetry = {"speed": 1.0}

    state = update_state(perception, telemetry)
    command = compute_command(state)

    assert state["state"] == "turn_right"
    assert command["steering"] > 0


def test_low_confidence_safe_slow():
    perception = {"cue": "go", "confidence": 0.2}
    telemetry = {"speed": 1.0}

    state = update_state(perception, telemetry)
    command = compute_command(state)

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