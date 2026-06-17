# tests/test_mavlink_rover_ekf.py
#
# Unit tests for the GPS-denied EKF readiness gate. Like the shm tests, they hit
# the pure static checker directly, so they need NO pymavlink connection, NO
# SITL, and NO GPS. They pin the contract that matters for a jammed run:
#   - the baseline bar is a healthy, initialised ATTITUDE solution (all a
#     MANUAL-mode, vision-reactive rover needs to drive),
#   - an uninitialised filter is never accepted,
#   - absolute (GPS) position is never required,
#   - velocity and relative position are opt-in for modes that navigate.

from __future__ import annotations

from adapters.mavlink_rover_adapter import MavlinkRoverAdapter as A

# Flag bit references, matching the adapter's inlined EKF_STATUS_FLAGS values.
ATT = 1
VEL = 2
POS_REL = 8
POS_ABS = 16
CONST_POS = 128
UNINIT = 1024


def test_attitude_alone_is_ready_without_gps():
    # Constant-position mode without GPS: attitude healthy, no velocity/position
    # flags. This is the case that must arm, and the case the old velocity
    # requirement would have hung on.
    assert A._ekf_flags_ready(ATT | CONST_POS) is True


def test_attitude_is_required():
    assert A._ekf_flags_ready(VEL) is False
    assert A._ekf_flags_ready(0) is False


def test_uninitialized_is_never_ready_even_with_other_bits():
    assert A._ekf_flags_ready(ATT | VEL | POS_REL | UNINIT) is False


def test_absolute_position_is_never_required():
    # Must not depend on POS_HORIZ_ABS; that needs GPS, which is denied.
    assert A._ekf_flags_ready(ATT) is True


def test_require_velocity_demands_velocity_flag():
    assert A._ekf_flags_ready(ATT, require_velocity=True) is False
    assert A._ekf_flags_ready(ATT | VEL, require_velocity=True) is True


def test_require_position_demands_relative_position():
    assert A._ekf_flags_ready(ATT, require_position=True) is False
    assert A._ekf_flags_ready(ATT | POS_REL, require_position=True) is True


def test_require_both_velocity_and_position():
    assert A._ekf_flags_ready(
        ATT | VEL, require_velocity=True, require_position=True
    ) is False
    assert A._ekf_flags_ready(
        ATT | VEL | POS_REL, require_velocity=True, require_position=True
    ) is True
