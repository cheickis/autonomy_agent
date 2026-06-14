"""
Tests for adapters/ros_rover_adapter.py

These run with NO live ROS / rosbridge: roslibpy is faked via sys.modules, so
the adapter wires up against a fake client. The pure mapping/decoding logic is
tested directly.
"""

from __future__ import annotations

import base64
import sys
import types

import numpy as np
import pytest


# ---- fake roslibpy ------------------------------------------------------

class _FakeMessage:
    def __init__(self, data):
        self.data = data


class _FakeTopic:
    def __init__(self, ros, name, message_type):
        self.ros = ros
        self.name = name
        self.message_type = message_type
        self.advertised = False
        self.published: list = []
        self.callback = None

    def advertise(self):
        self.advertised = True

    def unadvertise(self):
        self.advertised = False

    def subscribe(self, cb):
        self.callback = cb

    def publish(self, msg):
        self.published.append(msg)


class _FakeRos:
    def __init__(self, host, port, connected=True):
        self.host = host
        self.port = port
        self._connected = connected
        self.ran = False
        self.terminated = False

    def run(self):
        self.ran = True

    @property
    def is_connected(self):
        return self._connected

    def terminate(self):
        self.terminated = True


def _make_fake_roslibpy(connected=True):
    mod = types.ModuleType("roslibpy")
    mod.Message = _FakeMessage
    mod.Topic = _FakeTopic
    mod.Ros = lambda host, port: _FakeRos(host, port, connected=connected)
    return mod


@pytest.fixture
def adapter_factory(monkeypatch):
    """Build a RosRoverAdapter against a fake roslibpy, fast connect timeout."""
    def _factory(connected=True, extra_config=None):
        monkeypatch.setitem(sys.modules, "roslibpy", _make_fake_roslibpy(connected))
        from adapters.ros_rover_adapter import RosRoverAdapter

        cfg = {"ros_rover": {"connect_timeout_seconds": 0.2}}
        if extra_config:
            cfg["ros_rover"].update(extra_config)
        return RosRoverAdapter(cfg)

    return _factory


# ---- pure helpers -------------------------------------------------------

def test_yaw_from_quaternion_zero():
    from adapters.ros_rover_adapter import RosRoverAdapter

    assert RosRoverAdapter._yaw_from_quaternion(0.0, 1.0) == pytest.approx(0.0)


def test_yaw_from_quaternion_ninety_deg():
    from adapters.ros_rover_adapter import RosRoverAdapter

    z = np.sin(np.pi / 4)
    w = np.cos(np.pi / 4)
    assert RosRoverAdapter._yaw_from_quaternion(z, w) == pytest.approx(np.pi / 2)


def test_decode_compressed_roundtrip():
    import cv2
    from adapters.ros_rover_adapter import RosRoverAdapter

    img = np.zeros((48, 64, 3), dtype=np.uint8)
    img[:, :, 2] = 255  # red in BGR
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    out = RosRoverAdapter._decode_compressed(b64)
    assert out is not None
    assert out.shape == (48, 64, 3)


def test_decode_compressed_none_and_empty():
    from adapters.ros_rover_adapter import RosRoverAdapter

    assert RosRoverAdapter._decode_compressed(None) is None
    assert RosRoverAdapter._decode_compressed("") is None
    assert RosRoverAdapter._decode_compressed(123) is None


# ---- command mapping / safety ------------------------------------------

def test_twist_forward(adapter_factory):
    a = adapter_factory()
    t = a._twist_from_command(throttle=1.0, steering=0.0, brake=0.0)
    assert t["linear"]["x"] == pytest.approx(a.max_linear)
    assert t["linear"]["y"] == 0.0
    assert t["angular"]["z"] == pytest.approx(0.0)


def test_twist_partial_throttle_scales(adapter_factory):
    a = adapter_factory(extra_config={"max_linear": 0.4})
    t = a._twist_from_command(throttle=0.5, steering=0.0, brake=0.0)
    assert t["linear"]["x"] == pytest.approx(0.2)


def test_twist_brake_dominance_stops_not_reverses(adapter_factory):
    a = adapter_factory()  # allow_reverse defaults False
    t = a._twist_from_command(throttle=0.0, steering=0.0, brake=1.0)
    assert t["linear"]["x"] == 0.0  # STOP, never negative


def test_twist_reverse_when_allowed(adapter_factory):
    a = adapter_factory(extra_config={"allow_reverse": True, "max_linear": 0.3})
    t = a._twist_from_command(throttle=0.0, steering=0.0, brake=1.0)
    assert t["linear"]["x"] == pytest.approx(-0.3)


def test_twist_steering_scaled_and_clamped(adapter_factory):
    a = adapter_factory(extra_config={"max_angular": 1.5})
    t = a._twist_from_command(throttle=0.0, steering=2.0, brake=0.0)  # >1 clamps
    assert t["angular"]["z"] == pytest.approx(1.5)


# ---- runtime contract / wiring -----------------------------------------

def test_connect_advertises_cmd_vel(adapter_factory):
    a = adapter_factory()
    assert a._failed is False
    assert a._cmd_pub.advertised is True
    assert a._cmd_pub.name == "/cmd_vel"
    assert a._ros.ran is True


def test_send_command_publishes_twist_and_increments_step(adapter_factory):
    a = adapter_factory()
    a.send_command(throttle=1.0, steering=0.0, brake=0.0)
    assert a.step == 1
    assert len(a._cmd_pub.published) == 1
    msg = a._cmd_pub.published[-1]
    assert msg.data["linear"]["x"] == pytest.approx(a.max_linear)


def test_send_command_noop_when_failed(adapter_factory):
    a = adapter_factory(connected=False)  # connect fails -> _failed True
    assert a._failed is True
    a.send_command(0.5, 0.2, 0.0)
    assert a.step == 0  # no publish, no increment


def test_mission_status_running_then_completed(adapter_factory):
    a = adapter_factory(extra_config={"max_steps": 2})
    assert a.get_mission_status()["active"] is True
    a.send_command(0.5, 0.0, 0.0)
    a.send_command(0.5, 0.0, 0.0)
    status = a.get_mission_status()
    assert status["completed"] is True
    assert status["reason"] == "max_steps_reached"


def test_mission_status_failed_when_disconnected(adapter_factory):
    a = adapter_factory(connected=False)
    status = a.get_mission_status()
    assert status["failed"] is True
    assert status["reason"] == "no_rosbridge"


def test_telemetry_shape_after_odom(adapter_factory):
    a = adapter_factory()
    a._odom_cb(
        {
            "twist": {"twist": {"linear": {"x": 0.42}}},
            "pose": {"pose": {"orientation": {"z": 0.0, "w": 1.0}}},
        }
    )
    tel = a.get_telemetry()
    assert tel["speed"] == pytest.approx(0.42)
    assert tel["heading"] == pytest.approx(0.0)
    assert tel["step"] == 0
    assert tel["cue"] == "unknown"
    assert tel["scenario"] == "ros_rover"
    assert tel["adapter"] == "ros_rover"


def test_battery_callback(adapter_factory):
    a = adapter_factory()
    a._battery_cb({"data": 11.7})
    assert a.get_telemetry()["battery_voltage"] == pytest.approx(11.7)


def test_get_frame_blank_when_no_frame(adapter_factory):
    a = adapter_factory()
    frame = a.get_frame()
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (a.image_height, a.image_width, 3)


def test_get_frame_after_color_callback(adapter_factory):
    import cv2

    a = adapter_factory()
    img = np.full((48, 64, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    a._color_cb({"data": b64})
    frame = a.get_frame()
    assert frame.shape == (a.image_height, a.image_width, 3)  # resized by normalize


def test_close_sends_zero_twist(adapter_factory):
    a = adapter_factory()
    a.close()
    last = a._cmd_pub.published[-1]
    assert last.data["linear"]["x"] == 0.0
    assert last.data["angular"]["z"] == 0.0
    assert a._ros.terminated is True
