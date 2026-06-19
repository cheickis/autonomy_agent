"""
Tests for agent/controller_3d.py — the 3D superset of agent/controller.py.

Two guarantees: (1) for any 2D state, compute_command_3d matches the original
compute_command exactly on throttle/steering/brake and adds lift=lateral=0; and
(2) the new 3D states and config-supplied lift/lateral come through clamped.
"""

from __future__ import annotations

import pytest

from agent.controller import compute_command
from agent.controller_3d import compute_command_3d


@pytest.mark.parametrize("state_name", [
    "drive_forward", "safe_slow", "turn_left", "turn_right",
    "avoid_obstacle", "stop", "emergency_stop", "unknown",
])
def test_2d_states_match_original_controller(state_name):
    state = {"state": state_name}
    old = compute_command(state)
    new = compute_command_3d(state)
    assert new["throttle"] == pytest.approx(old["throttle"])
    assert new["steering"] == pytest.approx(old["steering"])
    assert new["brake"] == pytest.approx(old["brake"])
    assert new["lift"] == 0.0
    assert new["lateral"] == 0.0


def test_climb_state_lifts():
    cmd = compute_command_3d({"state": "climb"})
    assert cmd["lift"] > 0.0
    assert cmd["lateral"] == 0.0


def test_descend_state_drops():
    cmd = compute_command_3d({"state": "descend"})
    assert cmd["lift"] < 0.0


def test_strafe_states():
    assert compute_command_3d({"state": "strafe_right"})["lateral"] > 0.0
    assert compute_command_3d({"state": "strafe_left"})["lateral"] < 0.0


def test_config_lift_lateral_clamped():
    config = {"controller": {"drive_forward": {
        "throttle": 0.5, "lift": 5.0, "lateral": -9.0}}}
    cmd = compute_command_3d({"state": "drive_forward"}, config=config)
    assert cmd["lift"] == 1.0       # clamped to [-1, 1]
    assert cmd["lateral"] == -1.0


def test_unknown_state_falls_back_safely():
    cmd = compute_command_3d({"state": "nonexistent"})
    assert cmd["throttle"] == 0.0
    assert cmd["brake"] == 1.0
    assert cmd["lift"] == 0.0
    assert cmd["lateral"] == 0.0
