# tests/test_mavlink_command_safety.py
# Tests the MANUAL_CONTROL command math without SITL: a stub pymavlink
# records what would be sent. Covers the allow_reverse safety clamp:
# stop (throttle 0, brake 1) must send z=0, never z=-1000 (full reverse).

from __future__ import annotations

import sys
import types

import pytest


class FakeMavlinkModule:
    MAV_DATA_STREAM_ALL = 0
    MAV_MODE_FLAG_SAFETY_ARMED = 128
    MAV_CMD_COMPONENT_ARM_DISARM = 400


class FakeMavSender:
    def __init__(self, recorder: list):
        self._recorder = recorder

    def manual_control_send(self, target, x, y, z, r, buttons):
        self._recorder.append({"x": x, "y": y, "z": z, "r": r})

    def request_data_stream_send(self, *args):
        pass

    def command_long_send(self, *args):
        pass


class FakeConnection:
    def __init__(self, recorder: list):
        self.target_system = 1
        self.target_component = 1
        self.mav = FakeMavSender(recorder)

    def wait_heartbeat(self, timeout=None):
        return True

    def recv_match(self, **kwargs):
        return None

    def mode_mapping(self):
        return {"MANUAL": 0}

    def set_mode(self, mode_id):
        pass

    def close(self):
        pass


@pytest.fixture()
def adapter_factory(monkeypatch):
    recorder: list = []

    fake_mavutil = types.SimpleNamespace(
        mavlink=FakeMavlinkModule(),
        mavlink_connection=lambda conn: FakeConnection(recorder),
        mode_string_v10=lambda hb: "MANUAL",
    )
    fake_pkg = types.ModuleType("pymavlink")
    fake_pkg.mavutil = fake_mavutil
    monkeypatch.setitem(sys.modules, "pymavlink", fake_pkg)
    monkeypatch.setitem(sys.modules, "pymavlink.mavutil", fake_mavutil)

    from adapters.mavlink_rover_adapter import MavlinkRoverAdapter

    def make(**mavlink_overrides):
        config = {
            "mavlink": {
                "connection": "fake:",
                "wait_for_gps": False,   # skip blocking bring-up in tests
                "arm_on_start": False,
                "mode_on_start": None,
                "video_source": "none",
                **mavlink_overrides,
            }
        }
        adapter = MavlinkRoverAdapter(config=config)
        adapter._stop.set()  # silence the telemetry thread immediately
        return adapter, recorder

    return make


def test_stop_does_not_reverse(adapter_factory):
    adapter, sent = adapter_factory()
    adapter.send_command(throttle=0.0, steering=0.0, brake=1.0)  # stop state
    assert sent[-1]["z"] == 0, (
        f"stop commanded z={sent[-1]['z']}: full brake must mean STOP, "
        "not reverse, with allow_reverse false"
    )


def test_safe_slow_does_not_reverse(adapter_factory):
    adapter, sent = adapter_factory()
    adapter.send_command(throttle=0.1, steering=0.0, brake=0.2)  # safe_slow
    assert sent[-1]["z"] == 0


def test_forward_drive_passes_through(adapter_factory):
    adapter, sent = adapter_factory()
    adapter.send_command(throttle=0.45, steering=0.0, brake=0.0)
    assert sent[-1]["z"] == 450
    assert sent[-1]["y"] == 0


def test_steering_maps_to_y_axis(adapter_factory):
    adapter, sent = adapter_factory()
    adapter.send_command(throttle=0.25, steering=-0.55, brake=0.0)  # turn_left
    assert sent[-1]["y"] == -550
    assert sent[-1]["z"] == 250
    assert sent[-1]["x"] == 0x7FFF and sent[-1]["r"] == 0x7FFF


def test_close_sends_neutral_and_disarm_when_armed(adapter_factory):
    adapter, sent = adapter_factory()
    adapter._armed = True
    disarms = []
    adapter.mav.mav.command_long_send = lambda *a: disarms.append(a)
    adapter.send_command(throttle=0.45, steering=0.0, brake=0.0)
    adapter.close()
    # Last manual_control must be neutral (y=0 steering, z=0 throttle)...
    assert sent[-1]["y"] == 0 and sent[-1]["z"] == 0
    # ...and a disarm (param1=0 on ARM_DISARM) must have been sent.
    assert len(disarms) == 1
    assert disarms[0][3] == 0  # confirmation byte slot precedes params
    assert disarms[0][4] == 0  # param1 = 0 -> disarm


def test_close_skips_disarm_when_never_armed(adapter_factory):
    adapter, sent = adapter_factory()
    adapter._armed = False
    disarms = []
    adapter.mav.mav.command_long_send = lambda *a: disarms.append(a)
    adapter.close()
    assert sent[-1]["y"] == 0 and sent[-1]["z"] == 0  # neutral still sent
    assert disarms == []


def test_allow_reverse_true_restores_old_behavior(adapter_factory):
    adapter, sent = adapter_factory(allow_reverse=True)
    adapter.send_command(throttle=0.0, steering=0.0, brake=1.0)
    assert sent[-1]["z"] == -1000  # explicit opt-in only
