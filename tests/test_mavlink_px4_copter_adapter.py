"""
Tests for adapters/mavlink_px4_copter_adapter.py

No live PX4 SITL: pymavlink is faked via sys.modules. The fake autopilot enters
OFFBOARD and arms the instant the matching MAV_CMD_DO_SET_MODE / ARM_DISARM
command_long arrives, and reports a 5 m altitude so takeoff confirms at once.
The safety-critical control mapping (_body_velocity_setpoint) is tested directly.
"""

from __future__ import annotations

import sys
import time
import types
from types import SimpleNamespace

import pytest


ARMED_FLAG = 128            # fake MAV_MODE_FLAG_SAFETY_ARMED
CUSTOM_MODE_ENABLED = 1     # fake MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
CMD_DO_SET_MODE = 176
CMD_ARM_DISARM = 400
CMD_NAV_LAND = 21
PX4_MAIN_OFFBOARD = 6
PX4_MAIN_AUTO = 4


# ---- fake pymavlink -----------------------------------------------------

class _FakeMavSub:
    def __init__(self, parent):
        self.parent = parent

    def request_data_stream_send(self, *a):
        pass

    def command_long_send(self, target_sys, target_comp, command, conf, *params):
        self.parent.command_longs.append((command, params))
        if command == CMD_DO_SET_MODE:
            base, main_mode = params[0], params[1]
            if int(base) & CUSTOM_MODE_ENABLED:
                self.parent.main_mode = int(main_mode)
                if int(main_mode) == PX4_MAIN_AUTO:
                    self.parent.armed = False  # simulate AUTO.LAND -> disarm
        elif command == CMD_ARM_DISARM:
            self.parent.armed = bool(int(params[0]) == 1)

    def set_position_target_local_ned_send(self, *a):
        self.parent.setpoints.append(a)


class _FakeMav:
    def __init__(self, *, heartbeat=True):
        self.target_system = 1
        self.target_component = 1
        self.mav = _FakeMavSub(self)
        self._heartbeat_ok = heartbeat
        self.armed = False
        self.main_mode = 1  # MANUAL until OFFBOARD requested
        self.closed = False
        self.command_longs = []
        self.setpoints = []

    def wait_heartbeat(self, timeout=None):
        return self._heartbeat_ok

    def _hb(self):
        base = CUSTOM_MODE_ENABLED | (ARMED_FLAG if self.armed else 0)
        custom = self.main_mode << 16
        return SimpleNamespace(base_mode=base, custom_mode=custom,
                               get_type=lambda: "HEARTBEAT")

    def recv_match(self, type=None, blocking=False, timeout=0.0):
        if isinstance(type, list):
            time.sleep(0.02)  # telemetry thread: idle without busy-spinning
            return None
        if type == "HEARTBEAT":
            return self._hb()
        if type == "LOCAL_POSITION_NED":
            # -z = 5.0 m above takeoff -> takeoff confirms immediately.
            return SimpleNamespace(z=-5.0, x=0.0, y=0.0, vx=0.0, vy=0.0,
                                   get_type=lambda: "LOCAL_POSITION_NED")
        if type == "STATUSTEXT":
            return None
        return None

    def close(self):
        self.closed = True


def _make_fake_pymavlink(heartbeat=True):
    mavlink = SimpleNamespace(
        MAV_DATA_STREAM_ALL=0,
        MAV_CMD_DO_SET_MODE=CMD_DO_SET_MODE,
        MAV_CMD_COMPONENT_ARM_DISARM=CMD_ARM_DISARM,
        MAV_CMD_NAV_LAND=CMD_NAV_LAND,
        MAV_FRAME_BODY_NED=8,
        MAV_MODE_FLAG_SAFETY_ARMED=ARMED_FLAG,
        MAV_MODE_FLAG_CUSTOM_MODE_ENABLED=CUSTOM_MODE_ENABLED,
    )
    fake_mav = _FakeMav(heartbeat=heartbeat)
    mavutil = SimpleNamespace(
        mavlink=mavlink,
        mavlink_connection=lambda conn: fake_mav,
    )
    pkg = types.ModuleType("pymavlink")
    pkg.mavutil = mavutil
    pkg._fake_mav = fake_mav
    return pkg


@pytest.fixture
def adapter_factory(monkeypatch):
    def _factory(heartbeat=True, extra_config=None):
        fake = _make_fake_pymavlink(heartbeat=heartbeat)
        monkeypatch.setitem(sys.modules, "pymavlink", fake)
        from adapters.mavlink_px4_copter_adapter import MavlinkPx4CopterAdapter

        cfg = {"mavlink": {"priming_seconds": 0.02, "setpoint_hz": 50.0}}
        if extra_config:
            cfg["mavlink"].update(extra_config)
        adapter = MavlinkPx4CopterAdapter(cfg)
        return adapter, fake._fake_mav

    return _factory


# ---- pure 3D control mapping (safety-critical) --------------------------

def _vel(**kw):
    from adapters.mavlink_px4_copter_adapter import MavlinkPx4CopterAdapter

    base = dict(throttle=0.0, steering=0.0, brake=0.0, lateral=0.0,
                alt_error=0.0, max_speed=1.0, max_strafe=0.7, max_yaw_rate=0.5,
                alt_hold_gain=0.5, max_climb=0.5, allow_reverse=False)
    base.update(kw)
    return MavlinkPx4CopterAdapter._body_velocity_setpoint(
        base.pop("throttle"), base.pop("steering"), base.pop("brake"),
        base.pop("lateral"), base.pop("alt_error"), **base,
    )


def test_forward_maps_to_body_vx():
    vx, vy, vz, yaw_rate = _vel(throttle=1.0)
    assert vx == pytest.approx(1.0)
    assert vy == 0.0
    assert yaw_rate == 0.0


def test_lateral_maps_to_body_vy_and_clamps():
    _, vy, _, _ = _vel(lateral=2.0, max_strafe=0.7)   # >1 clamps
    assert vy == pytest.approx(0.7)
    _, vy_left, _, _ = _vel(lateral=-1.0, max_strafe=0.7)
    assert vy_left == pytest.approx(-0.7)


def test_brake_hovers_not_reverses():
    vx, *_ = _vel(throttle=0.0, brake=1.0)
    assert vx == 0.0


def test_reverse_when_allowed():
    vx, *_ = _vel(brake=1.0, allow_reverse=True, max_speed=1.5)
    assert vx == pytest.approx(-1.5)


def test_altitude_hold_climbs_when_low():
    _, _, vz, _ = _vel(alt_error=5.0, alt_hold_gain=0.5, max_climb=0.5)
    assert vz == pytest.approx(-0.5)  # NED up = negative


def test_altitude_hold_descends_when_high():
    _, _, vz, _ = _vel(alt_error=-5.0, alt_hold_gain=0.5, max_climb=0.5)
    assert vz == pytest.approx(0.5)


def test_type_mask_is_velocity_plus_yawrate():
    from adapters.mavlink_px4_copter_adapter import MavlinkPx4CopterAdapter
    assert MavlinkPx4CopterAdapter.TYPE_MASK_VEL_YAWRATE == 0b0000010111000111


# ---- PX4 bring-up handshake ---------------------------------------------

def test_bringup_sets_offboard_then_arms(adapter_factory):
    adapter, mav = adapter_factory()
    assert adapter._failed is False
    assert adapter._armed is True
    cmd_ids = [c[0] for c in mav.command_longs]
    assert CMD_DO_SET_MODE in cmd_ids   # OFFBOARD via DO_SET_MODE
    assert CMD_ARM_DISARM in cmd_ids
    # OFFBOARD must be requested before ARM (PX4 order requirement).
    assert cmd_ids.index(CMD_DO_SET_MODE) < cmd_ids.index(CMD_ARM_DISARM)
    # The DO_SET_MODE asked for the OFFBOARD main mode.
    set_mode = next(c for c in mav.command_longs if c[0] == CMD_DO_SET_MODE)
    assert int(set_mode[1][1]) == PX4_MAIN_OFFBOARD
    adapter.close()


def test_no_heartbeat_fails(adapter_factory):
    adapter, _ = adapter_factory(heartbeat=False)
    assert adapter._failed is True
    status = adapter.get_mission_status()
    assert status["failed"] is True
    assert status["reason"] == "no_heartbeat"


def test_setpoint_thread_streams_continuously(adapter_factory):
    # The dedicated thread must keep emitting even with no new command.
    adapter, mav = adapter_factory()
    before = len(mav.setpoints)
    time.sleep(0.1)
    after = len(mav.setpoints)
    assert after > before
    assert mav.setpoints[-1][4] == adapter.TYPE_MASK_VEL_YAWRATE
    adapter.close()


def test_send_command_updates_desired_and_streams(adapter_factory):
    adapter, mav = adapter_factory(extra_config={"max_speed_mps": 2.0,
                                                 "max_strafe_mps": 1.0,
                                                 "max_yaw_rate_rps": 1.0})
    adapter.send_command(throttle=1.0, steering=0.5, brake=0.0, lateral=1.0)
    assert adapter.step == 1
    assert adapter._desired["throttle"] == 1.0
    assert adapter._desired["lateral"] == 1.0
    time.sleep(0.1)  # let the stream pick up the new desired
    args = mav.setpoints[-1]
    # args: time,ts,tc,frame,mask,x,y,z,vx,vy,vz,afx,afy,afz,yaw,yaw_rate
    assert args[8] == pytest.approx(2.0)   # vx = throttle * max_speed
    assert args[9] == pytest.approx(1.0)   # vy = lateral * max_strafe
    assert args[15] == pytest.approx(0.5)  # yaw_rate = steering * max_yaw_rate
    adapter.close()


def test_send_command_noop_when_failed(adapter_factory):
    adapter, _ = adapter_factory(heartbeat=False)
    adapter.send_command(0.5, 0.0, 0.0)
    assert adapter.step == 0


def test_lift_integrates_into_target_altitude(adapter_factory):
    adapter, _ = adapter_factory(extra_config={"max_climb_mps": 1.0,
                                               "max_alt_m": 30.0})
    start = adapter.target_alt
    adapter.send_command(0.0, 0.0, 0.0, lift=1.0)  # full climb intent
    time.sleep(0.2)
    assert adapter.target_alt > start   # altitude target rose
    adapter.send_command(0.0, 0.0, 0.0, lift=0.0)  # release -> hold
    held = adapter.target_alt
    time.sleep(0.1)
    assert adapter.target_alt == pytest.approx(held, abs=1e-6)
    adapter.close()


def test_telemetry_envelope(adapter_factory):
    adapter, _ = adapter_factory()
    tel = adapter.get_telemetry()
    assert tel["adapter"] == "mavlink_px4_copter"
    assert tel["scenario"] == "mavlink_px4_copter"
    assert tel["cue"] == "unknown"
    adapter.close()


def test_mission_status_completed_at_max_steps(adapter_factory):
    adapter, _ = adapter_factory(extra_config={"max_steps": 1})
    adapter.send_command(0.5, 0.0, 0.0)
    status = adapter.get_mission_status()
    assert status["completed"] is True
    assert status["reason"] == "max_steps_reached"
    adapter.close()


def test_close_commands_auto_land(adapter_factory):
    adapter, mav = adapter_factory()
    adapter.close()
    # A DO_SET_MODE to AUTO (land sub-mode) is issued on shutdown.
    land = [c for c in mav.command_longs
            if c[0] == CMD_DO_SET_MODE and int(c[1][1]) == PX4_MAIN_AUTO]
    assert land, "expected AUTO.LAND on close"
    assert mav.closed is True
