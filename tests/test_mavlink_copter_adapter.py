"""
Tests for adapters/mavlink_copter_adapter.py

No live SITL: pymavlink is faked via sys.modules. The safety-critical control
mapping (_body_velocity_setpoint) is tested directly; bring-up, send, and close
wiring are tested against a fake autopilot that flies instantly.
"""

from __future__ import annotations

import sys
import time
import types
from types import SimpleNamespace

import pytest


ARMED_FLAG = 128  # fake MAV_MODE_FLAG_SAFETY_ARMED


# ---- fake pymavlink -----------------------------------------------------

class _FakeMavSub:
    def __init__(self, parent):
        self.parent = parent

    def request_data_stream_send(self, *a):
        pass

    def command_long_send(self, *a):
        self.parent.command_longs.append(a)

    def set_position_target_local_ned_send(self, *a):
        self.parent.setpoints.append(a)


class _FakeMav:
    def __init__(self, *, heartbeat=True):
        self.target_system = 1
        self.target_component = 1
        self.mav = _FakeMavSub(self)
        self._heartbeat_ok = heartbeat
        self.armed = False
        self.mode_name = "STABILIZE"
        self.closed = False
        self.set_modes = []
        self.command_longs = []
        self.setpoints = []
        self._rev = {4: "GUIDED", 9: "LAND"}

    def wait_heartbeat(self, timeout=None):
        return self._heartbeat_ok

    def mode_mapping(self):
        return {"GUIDED": 4, "LAND": 9}

    def set_mode(self, mode_id):
        self.set_modes.append(mode_id)
        self.mode_name = self._rev.get(mode_id, self.mode_name)
        if self.mode_name == "LAND":
            self.armed = False  # simulate a quick landing + disarm

    def arducopter_arm(self):
        self.armed = True

    def motors_armed_wait(self):
        pass

    def _hb(self):
        base = ARMED_FLAG if self.armed else 0
        return SimpleNamespace(base_mode=base, _mode=self.mode_name,
                               get_type=lambda: "HEARTBEAT")

    def recv_match(self, type=None, blocking=False, timeout=0.0):
        if isinstance(type, list):
            time.sleep(0.02)  # telemetry thread: idle without busy-spinning
            return None
        if type == "HEARTBEAT":
            return self._hb()
        if type == "VFR_HUD":
            return SimpleNamespace(alt=80.0, groundspeed=0.0,
                                   get_type=lambda: "VFR_HUD")
        if type == "LOCAL_POSITION_NED":
            # -z = 5.0 m above the takeoff point (relative, what hold uses).
            return SimpleNamespace(z=-5.0, vx=0.0, vy=0.0,
                                   get_type=lambda: "LOCAL_POSITION_NED")
        if type == "GPS_RAW_INT":
            return SimpleNamespace(fix_type=3, get_type=lambda: "GPS_RAW_INT")
        if type == "EKF_STATUS_REPORT":
            # All flags healthy: the EKF-ready wait returns immediately.
            return SimpleNamespace(flags=0xFFFF,
                                   get_type=lambda: "EKF_STATUS_REPORT")
        if type == "STATUSTEXT":
            return None
        return None

    def close(self):
        self.closed = True


def _make_fake_pymavlink(heartbeat=True):
    mavlink = SimpleNamespace(
        MAV_DATA_STREAM_ALL=0,
        MAV_CMD_NAV_TAKEOFF=22,
        MAV_FRAME_BODY_NED=8,
        MAV_MODE_FLAG_SAFETY_ARMED=ARMED_FLAG,
    )
    fake_mav = _FakeMav(heartbeat=heartbeat)
    mavutil = SimpleNamespace(
        mavlink=mavlink,
        mavlink_connection=lambda conn: fake_mav,
        mode_string_v10=lambda hb: hb._mode,
    )
    pkg = types.ModuleType("pymavlink")
    pkg.mavutil = mavutil
    pkg._fake_mav = fake_mav  # for test assertions
    return pkg


@pytest.fixture
def adapter_factory(monkeypatch):
    def _factory(heartbeat=True, extra_config=None):
        fake = _make_fake_pymavlink(heartbeat=heartbeat)
        monkeypatch.setitem(sys.modules, "pymavlink", fake)
        from adapters.mavlink_copter_adapter import MavlinkCopterAdapter

        cfg = {"mavlink": {"wait_for_gps": False}}
        if extra_config:
            cfg["mavlink"].update(extra_config)
        adapter = MavlinkCopterAdapter(cfg)
        return adapter, fake._fake_mav

    return _factory


# ---- pure control mapping (safety-critical) -----------------------------

def _vel(**kw):
    from adapters.mavlink_copter_adapter import MavlinkCopterAdapter

    base = dict(throttle=0.0, steering=0.0, brake=0.0, alt_error=0.0,
                max_speed=1.0, max_yaw_rate=0.5, alt_hold_gain=0.5,
                max_climb=0.5, allow_reverse=False)
    base.update(kw)
    return MavlinkCopterAdapter._body_velocity_setpoint(
        base.pop("throttle"), base.pop("steering"), base.pop("brake"),
        base.pop("alt_error"), **base,
    )


def test_forward_maps_to_body_vx():
    vx, vy, vz, yaw_rate = _vel(throttle=1.0)
    assert vx == pytest.approx(1.0)
    assert vy == 0.0
    assert yaw_rate == pytest.approx(0.0)


def test_partial_throttle_scales():
    vx, *_ = _vel(throttle=0.5, max_speed=2.0)
    assert vx == pytest.approx(1.0)


def test_brake_hovers_not_reverses():
    vx, *_ = _vel(throttle=0.0, brake=1.0)  # allow_reverse False
    assert vx == 0.0  # HOVER, never negative


def test_reverse_when_allowed():
    vx, *_ = _vel(throttle=0.0, brake=1.0, allow_reverse=True, max_speed=1.5)
    assert vx == pytest.approx(-1.5)


def test_steering_maps_to_yaw_rate_and_clamps():
    _, _, _, yaw_rate = _vel(steering=2.0, max_yaw_rate=0.4)  # >1 clamps to 1
    assert yaw_rate == pytest.approx(0.4)


def test_altitude_hold_climbs_when_low():
    # alt_error = takeoff - current > 0 means too low -> climb -> vz negative (NED up)
    _, _, vz, _ = _vel(alt_error=5.0, alt_hold_gain=0.5, max_climb=0.5)
    assert vz == pytest.approx(-0.5)  # clamped climb up


def test_altitude_hold_descends_when_high():
    _, _, vz, _ = _vel(alt_error=-5.0, alt_hold_gain=0.5, max_climb=0.5)
    assert vz == pytest.approx(0.5)   # descend


def test_type_mask_is_velocity_plus_yawrate():
    from adapters.mavlink_copter_adapter import MavlinkCopterAdapter
    assert MavlinkCopterAdapter.TYPE_MASK_VEL_YAWRATE == 0b0000010111000111


# ---- bring-up / wiring --------------------------------------------------

def test_bringup_reaches_armed_and_not_failed(adapter_factory):
    adapter, mav = adapter_factory()
    assert adapter._failed is False
    assert adapter._armed is True
    assert 4 in mav.set_modes        # GUIDED
    assert len(mav.command_longs) == 1  # NAV_TAKEOFF


def test_no_heartbeat_fails(adapter_factory):
    adapter, _ = adapter_factory(heartbeat=False)
    assert adapter._failed is True
    status = adapter.get_mission_status()
    assert status["failed"] is True
    assert status["reason"] == "no_heartbeat"


def test_send_command_emits_body_velocity_setpoint(adapter_factory):
    adapter, mav = adapter_factory(extra_config={"max_speed_mps": 2.0,
                                                 "max_yaw_rate_rps": 1.0})
    adapter.send_command(throttle=1.0, steering=0.5, brake=0.0)
    assert adapter.step == 1
    assert len(mav.setpoints) == 1
    args = mav.setpoints[-1]
    # args: time,ts,tc,frame,mask,x,y,z,vx,vy,vz,afx,afy,afz,yaw,yaw_rate
    assert args[4] == adapter.TYPE_MASK_VEL_YAWRATE
    assert args[8] == pytest.approx(2.0)   # vx = throttle * max_speed
    assert args[15] == pytest.approx(0.5)  # yaw_rate = steering * max_yaw_rate


def test_send_command_noop_when_failed(adapter_factory):
    adapter, mav = adapter_factory(heartbeat=False)
    adapter.send_command(0.5, 0.0, 0.0)
    assert adapter.step == 0
    assert len(mav.setpoints) == 0


def test_telemetry_envelope(adapter_factory):
    adapter, _ = adapter_factory()
    tel = adapter.get_telemetry()
    assert tel["adapter"] == "mavlink_copter"
    assert tel["scenario"] == "mavlink_copter"
    assert tel["cue"] == "unknown"
    assert tel["step"] == 0


def test_mission_status_completed_at_max_steps(adapter_factory):
    adapter, _ = adapter_factory(extra_config={"max_steps": 1})
    adapter.send_command(0.5, 0.0, 0.0)
    status = adapter.get_mission_status()
    assert status["completed"] is True
    assert status["reason"] == "max_steps_reached"


def test_close_lands_then_disarms(adapter_factory):
    adapter, mav = adapter_factory()
    adapter.close()
    assert 9 in mav.set_modes   # LAND commanded
    assert mav.closed is True
