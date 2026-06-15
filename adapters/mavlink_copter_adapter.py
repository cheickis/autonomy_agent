# adapters/mavlink_copter_adapter.py

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from agent.frame_utils import blank_frame, normalize_frame


class MavlinkCopterAdapter:
    """
    Copter sibling of MavlinkRoverAdapter for the organizers' ArduPilot SITL +
    Gazebo Harmonic + pymavlink stack (MAVLink over UDP multicast).

    THE KEY IDEA: the copter is made to look like a rover to the agent. After
    takeoff it holds a fixed altitude, and the same throttle/steering/brake
    command drives a 2D ground-plane motion:
        throttle -> body forward velocity (vx, m/s)
        steering -> yaw rate (rad/s)
        brake    -> stop (hover in place); never reverse unless allow_reverse
    The drone's extra degree of freedom (altitude) is absorbed here and never
    reaches the agent. So the decision pipeline is identical for rover and copter.

    CONTROL (verified against the judge's voice-driven-uxs idiom):
        GUIDED mode, then arm, then NAV_TAKEOFF to takeoff_alt, then drive with
        SET_POSITION_TARGET_LOCAL_NED velocity + yaw_rate in the BODY frame.
        (NOT MANUAL_CONTROL: copter joystick axes are attitude, which is the
        wrong abstraction for autonomous vision nav.)

    BRING-UP:
        connect + heartbeat -> request streams -> (optional GPS wait) ->
        GUIDED confirmed -> arm -> takeoff to altitude confirmed. Every stage
        failure sets _failed + _fail_reason so get_mission_status reports it.

    NO-GPS: the real challenge denies GPS. Set wait_for_gps false and run SITL
    with EKF in non-GPS mode (optical flow + rangefinder); nav stays body-frame
    so no lat/lon is needed. Default here is true so it flies against the
    GPS-enabled voice-driven-uxs stack out of the box; flip it for the event.

    SAFE SHUTDOWN: a copter must LAND, not disarm in the air. close() commands
    LAND and waits for disarm before dropping the link.

    Runtime contract: get_frame / get_telemetry / send_command /
    get_mission_status / close
    """

    # SET_POSITION_TARGET_LOCAL_NED type_mask: use velocity + yaw_rate,
    # ignore position, acceleration, and yaw angle. (1 = ignore)
    #   ignore x,y,z (0,1,2) | ignore afx,afy,afz (6,7,8) | ignore yaw (10)
    TYPE_MASK_VEL_YAWRATE = 0b0000010111000111  # 1479

    def __init__(self, config: dict[str, Any] | None = None):
        from pymavlink import mavutil  # lazy: only the mavlink adapters need it

        self.mavutil = mavutil
        self.config = config or {}
        c = self.config.get("mavlink", {}) or {}

        self.connection_string = str(c.get("connection", "mcast:"))
        self.heartbeat_timeout = float(c.get("heartbeat_timeout_seconds", 15.0))
        self.gps_fix_timeout = float(c.get("gps_fix_timeout_seconds", 60.0))
        self.wait_for_gps = bool(c.get("wait_for_gps", True))
        self.mode_timeout = float(c.get("mode_timeout_seconds", 10.0))
        self.arm_timeout = float(c.get("arm_timeout_seconds", 20.0))
        self.ekf_ready_timeout = float(c.get("ekf_ready_timeout_seconds", 30.0))
        self.takeoff_alt = float(c.get("takeoff_alt_m", 5.0))
        self.takeoff_timeout = float(c.get("takeoff_timeout_seconds", 30.0))
        self.max_steps = int(c.get("max_steps", 10000))

        # Indoor/arena-safe motion caps.
        self.max_speed = float(c.get("max_speed_mps", 1.0))       # body fwd vel
        self.max_yaw_rate = float(c.get("max_yaw_rate_rps", 0.5))  # rad/s
        self.alt_hold_gain = float(c.get("alt_hold_gain", 0.5))
        self.max_climb = float(c.get("max_climb_mps", 0.5))
        self.allow_reverse = bool(c.get("allow_reverse", False))

        self.video_source = str(c.get("video_source", "none")).lower()
        self.video_url = str(c.get("video_url", ""))
        self.video_device = int(c.get("video_device", 0))
        self.video_path = str(c.get("video_path", "/dev/shm/gz_frame.npy"))
        self.image_width = int(c.get("image_width", 640))
        self.image_height = int(c.get("image_height", 480))

        self.step = 0
        self._telemetry_lock = threading.Lock()
        self._telemetry: dict[str, Any] = {"speed": 0.0, "alt": 0.0}
        self._failed = False
        self._fail_reason: str | None = None
        self._armed = False
        self._mode: str | None = None
        self._stop = threading.Event()
        self._rx_thread: threading.Thread | None = None
        self._capture = None
        self._gz_source = None

        self._connect()
        self._open_video()

        if not self._failed:
            self._rx_thread = threading.Thread(target=self._telemetry_loop, daemon=True)
            self._rx_thread.start()

    # ---- setup ------------------------------------------------------------

    def _fail(self, reason: str, message: str) -> None:
        self._failed = True
        self._fail_reason = reason
        print(f"[copter] FAILED ({reason}): {message}")

    def _connect(self) -> None:
        print(f"[copter] connecting: {self.connection_string}")
        self.mav = self.mavutil.mavlink_connection(self.connection_string)

        if not self.mav.wait_heartbeat(timeout=self.heartbeat_timeout):
            self._fail("no_heartbeat",
                       f"no heartbeat within {self.heartbeat_timeout}s. Is SITL up?")
            return
        print(f"[copter] heartbeat from system {self.mav.target_system}")

        self.mav.mav.request_data_stream_send(
            self.mav.target_system, self.mav.target_component,
            self.mavutil.mavlink.MAV_DATA_STREAM_ALL, 4, 1,
        )

        if self.wait_for_gps and not self._wait_gps_fix():
            return
        if not self._set_mode_confirmed("GUIDED"):
            return
        if not self._arm():
            return
        self._takeoff()

    def _wait_gps_fix(self) -> bool:
        print("[copter] waiting for GPS 3D fix...")
        deadline = time.time() + self.gps_fix_timeout
        while time.time() < deadline:
            msg = self.mav.recv_match(type="GPS_RAW_INT", blocking=True, timeout=2.0)
            if msg is not None and msg.fix_type >= 3:
                print(f"[copter] GPS OK (fix={msg.fix_type})")
                return True
        self._fail("no_gps_fix",
                   f"no 3D fix within {self.gps_fix_timeout}s. For the GPS-denied "
                   "event set wait_for_gps false and run EKF in non-GPS mode.")
        return False

    def _set_mode_confirmed(self, mode_name: str) -> bool:
        mapping = self.mav.mode_mapping() or {}
        mode_id = mapping.get(mode_name)
        if mode_id is None:
            self._fail("unknown_mode",
                       f"mode {mode_name!r} not in {sorted(mapping)}.")
            return False
        self.mav.set_mode(mode_id)
        deadline = time.time() + self.mode_timeout
        while time.time() < deadline:
            hb = self.mav.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if hb is None:
                continue
            if self.mavutil.mode_string_v10(hb) == mode_name:
                self._mode = mode_name
                print(f"[copter] mode -> {mode_name} (confirmed)")
                return True
        self._fail("mode_not_confirmed",
                   f"{mode_name} not confirmed within {self.mode_timeout}s.")
        return False

    def _wait_ekf_ready(self) -> bool:
        """Wait for the EKF to report a healthy estimate before arming.

        GUIDED denies arming until the estimator is ready, which is why arming
        the instant GPS locks fails on a copter (the rover has no such check).
        GPS flights need an absolute fix; the GPS-denied event relies on the
        relative (optical-flow) estimate only. Best effort: returns True on
        healthy flags, False on timeout, in which case the caller still attempts
        to arm and surfaces whatever pre-arm reason the autopilot reports.
        """
        m = self.mavutil.mavlink
        att = getattr(m, "EKF_ATTITUDE", 1)
        vel = getattr(m, "EKF_VELOCITY_HORIZ", 2)
        pos_rel = getattr(m, "EKF_POS_HORIZ_REL", 8)
        pos_abs = getattr(m, "EKF_POS_HORIZ_ABS", 16)
        needed = att | vel | (pos_abs if self.wait_for_gps else pos_rel)

        print("[copter] waiting for EKF...")
        deadline = time.time() + self.ekf_ready_timeout
        while time.time() < deadline:
            msg = self.mav.recv_match(
                type="EKF_STATUS_REPORT", blocking=True, timeout=1.0
            )
            if msg is None:
                continue
            if (int(msg.flags) & needed) == needed:
                print("[copter] EKF ready")
                return True
        print("[copter] EKF wait timed out; attempting arm anyway")
        return False

    def _arm(self) -> bool:
        # A copter must not arm before the EKF settles, or GUIDED denies it.
        self._wait_ekf_ready()

        print("[copter] arming...")
        try:
            self.mav.arducopter_arm()
        except Exception as exc:
            self._fail("arm_failed", f"{exc!r}")
            return False

        # Wait for the armed flag, surface any pre-arm reason instead of hanging,
        # and re-issue arm periodically in case the first request landed while
        # the autopilot was still finishing pre-arm.
        deadline = time.time() + self.arm_timeout
        last_retry = time.time()
        last_prearm = ""
        while time.time() < deadline:
            st = self.mav.recv_match(
                type="STATUSTEXT", blocking=False, timeout=0.0
            )
            if st is not None:
                text = str(getattr(st, "text", "")).strip()
                if text and text != last_prearm:
                    print(f"[copter] {text}")
                    last_prearm = text

            hb = self.mav.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if hb is not None and (
                hb.base_mode & self.mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
            ):
                self._armed = True
                print("[copter] armed (confirmed)")
                return True

            if time.time() - last_retry > 3.0:
                self.mav.arducopter_arm()
                last_retry = time.time()

        self._fail(
            "arm_timeout",
            f"not armed within {self.arm_timeout}s. "
            f"Last pre-arm message: {last_prearm or 'none'}. "
            "EKF may still be settling, or a pre-arm check is failing; raise "
            "arm_timeout_seconds / ekf_ready_timeout_seconds, or fix the check.",
        )
        return False

    def _takeoff(self) -> bool:
        print(f"[copter] takeoff to {self.takeoff_alt} m...")
        self.mav.mav.command_long_send(
            self.mav.target_system, self.mav.target_component,
            self.mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
            0, 0, 0, 0, 0, 0, 0, self.takeoff_alt,
        )
        deadline = time.time() + self.takeoff_timeout
        while time.time() < deadline:
            # Relative altitude (height above the takeoff point), NOT MSL. NED z
            # is measured from the EKF origin set at arming, so -z is height AGL
            # and is valid GPS or GPS-denied.
            msg = self.mav.recv_match(
                type="LOCAL_POSITION_NED", blocking=True, timeout=1.0
            )
            if msg is not None and float(-msg.z) >= 0.95 * self.takeoff_alt:
                print(f"[copter] reached {float(-msg.z):.1f} m")
                return True
        self._fail("takeoff_not_confirmed",
                   f"did not reach {self.takeoff_alt} m within {self.takeoff_timeout}s.")
        return False

    def _open_video(self) -> None:
        if self.video_source == "none":
            return
        if self.video_source == "shm":
            # Frames arrive via the out-of-process gz bridge writing video_path.
            return
        if self.video_source == "gz":
            try:
                from adapters.gz_video_source import GzVideoSource
                topic = str((self.config.get("mavlink", {}) or {}).get("video_topic", "/camera"))
                self._gz_source = GzVideoSource(topic=topic)
            except Exception as exc:
                print(f"[copter] gz video source failed: {exc!r}")
                self._gz_source = None
            return
        try:
            import cv2
            if self.video_source == "udp" and self.video_url:
                self._capture = cv2.VideoCapture(self.video_url, cv2.CAP_GSTREAMER)
            elif self.video_source == "device":
                self._capture = cv2.VideoCapture(self.video_device)
            if self._capture is not None and not self._capture.isOpened():
                print(f"[copter] video source failed to open: {self.video_source}")
                self._capture = None
        except Exception as exc:
            print(f"[copter] video init failed: {exc!r}")
            self._capture = None

    # ---- background telemetry ---------------------------------------------

    def _telemetry_loop(self) -> None:
        while not self._stop.is_set():
            try:
                msg = self.mav.recv_match(
                    type=["LOCAL_POSITION_NED", "VFR_HUD", "ATTITUDE", "HEARTBEAT"],
                    blocking=True, timeout=1.0,
                )
            except Exception:
                continue
            if msg is None:
                continue
            mtype = msg.get_type()
            with self._telemetry_lock:
                if mtype == "VFR_HUD":
                    self._telemetry["speed"] = float(msg.groundspeed)
                    # Do NOT read VFR_HUD.alt: it is MSL. Altitude comes from
                    # LOCAL_POSITION_NED (-z), height above the takeoff point,
                    # which is what altitude hold needs.
                elif mtype == "LOCAL_POSITION_NED":
                    self._telemetry["alt"] = float(-msg.z)  # NED: up = -z
                    self._telemetry["vx"] = float(msg.vx)
                    self._telemetry["vy"] = float(msg.vy)
                elif mtype == "ATTITUDE":
                    self._telemetry["yaw_rad"] = float(msg.yaw)
                elif mtype == "HEARTBEAT":
                    self._armed = bool(
                        msg.base_mode & self.mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                    )
                    self._telemetry["armed"] = self._armed
                    self._telemetry["mode"] = self.mavutil.mode_string_v10(msg)

    # ---- pure control mapping (unit-tested directly) ----------------------

    @staticmethod
    def _body_velocity_setpoint(
        throttle: float, steering: float, brake: float, alt_error: float, *,
        max_speed: float, max_yaw_rate: float, alt_hold_gain: float,
        max_climb: float, allow_reverse: bool,
    ) -> tuple[float, float, float, float]:
        """Map joystick command -> (vx, vy, vz, yaw_rate) in the BODY frame.

        Net forward = throttle - brake. With allow_reverse false (default), a
        net-negative effort clamps to 0: brake means HOVER, not fly backward.
        vz holds altitude: alt_error = takeoff_alt - current_alt; in NED, up is
        negative, so a positive error (too low) yields a negative vz (climb).
        """
        def clamp(v: float, lo: float, hi: float) -> float:
            return max(lo, min(hi, v))

        forward = clamp(float(throttle) - float(brake), -1.0, 1.0)
        if not allow_reverse and forward < 0.0:
            forward = 0.0
        steer = clamp(float(steering), -1.0, 1.0)

        vx = forward * max_speed
        vy = 0.0
        vz = -clamp(alt_hold_gain * float(alt_error), -max_climb, max_climb)
        yaw_rate = steer * max_yaw_rate
        return vx, vy, vz, yaw_rate

    # ---- runtime contract -------------------------------------------------

    def get_frame(self) -> np.ndarray:
        if self.video_source == "shm":
            try:
                frame = np.load(self.video_path)
                return normalize_frame(frame=frame, width=self.image_width,
                                       height=self.image_height)
            except Exception:
                return blank_frame(width=self.image_width, height=self.image_height)
        if self._gz_source is not None:
            frame = self._gz_source.latest()
            if frame is not None:
                return normalize_frame(frame=frame, width=self.image_width,
                                       height=self.image_height)
            return blank_frame(width=self.image_width, height=self.image_height)
        if self._capture is not None:
            ok, frame = self._capture.read()
            if ok and frame is not None:
                return normalize_frame(frame=frame, width=self.image_width,
                                       height=self.image_height)
        return blank_frame(width=self.image_width, height=self.image_height)

    def get_telemetry(self) -> dict[str, Any]:
        with self._telemetry_lock:
            telemetry = dict(self._telemetry)
        telemetry.update({
            "step": self.step,
            "speed": float(telemetry.get("speed", 0.0)),
            "cue": "unknown",
            "scenario": "mavlink_copter",
            "adapter": "mavlink_copter",
        })
        return telemetry

    def send_command(self, throttle: float, steering: float, brake: float) -> None:
        if self._failed:
            return
        with self._telemetry_lock:
            current_alt = float(self._telemetry.get("alt", self.takeoff_alt))
        alt_error = self.takeoff_alt - current_alt

        vx, vy, vz, yaw_rate = self._body_velocity_setpoint(
            throttle, steering, brake, alt_error,
            max_speed=self.max_speed, max_yaw_rate=self.max_yaw_rate,
            alt_hold_gain=self.alt_hold_gain, max_climb=self.max_climb,
            allow_reverse=self.allow_reverse,
        )
        try:
            self.mav.mav.set_position_target_local_ned_send(
                0, self.mav.target_system, self.mav.target_component,
                self.mavutil.mavlink.MAV_FRAME_BODY_NED,
                self.TYPE_MASK_VEL_YAWRATE,
                0.0, 0.0, 0.0,          # position (ignored)
                vx, vy, vz,             # velocity (used)
                0.0, 0.0, 0.0,          # acceleration (ignored)
                0.0, yaw_rate,          # yaw (ignored), yaw_rate (used)
            )
        except Exception as exc:
            print(f"[copter] setpoint send failed: {exc!r}")
        self.step += 1

    def get_mission_status(self) -> dict[str, Any]:
        if self._failed:
            return {"active": False, "completed": False, "failed": True,
                    "reason": self._fail_reason or "mavlink_copter_failure"}
        completed = self.step >= self.max_steps
        return {"active": not completed, "completed": completed, "failed": False,
                "reason": "max_steps_reached" if completed else "running"}

    # ---- cleanup ----------------------------------------------------------

    def _land_and_disarm(self) -> None:
        """Best effort: a copter must land, not disarm in the air."""
        try:
            mapping = self.mav.mode_mapping() or {}
            land_id = mapping.get("LAND")
            if land_id is not None:
                self.mav.set_mode(land_id)
                print("[copter] LAND commanded")
        except Exception as exc:
            print(f"[copter] LAND command failed: {exc!r}")
            return
        deadline = time.time() + 30.0
        while time.time() < deadline:
            hb = self.mav.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if hb is None:
                continue
            armed = bool(hb.base_mode & self.mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            if not armed:
                print("[copter] disarmed after landing")
                return

    def close(self) -> None:
        if self._armed and not self._failed:
            self._land_and_disarm()
        self._stop.set()
        if self._rx_thread is not None and self._rx_thread.is_alive():
            self._rx_thread.join(timeout=2.0)
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass
        if self._gz_source is not None:
            try:
                self._gz_source.close()
            except Exception:
                pass
        try:
            self.mav.close()
        except Exception:
            pass
