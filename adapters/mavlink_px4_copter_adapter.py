# adapters/mavlink_px4_copter_adapter.py

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from agent.frame_utils import blank_frame, normalize_frame


class MavlinkPx4CopterAdapter:
    """
    Quadcopter adapter for the hackathon stack: **PX4 SITL (Unreal Engine 5)**,
    driven in **OFFBOARD** mode over MAVLink. This is the deploy target named in
    the technical guide; it is NOT interchangeable with the ArduPilot
    `MavlinkCopterAdapter` (different mode model, different bring-up handshake).

    WHY A SEPARATE ADAPTER (PX4 != ArduPilot):
      - Mode: PX4 has no "GUIDED". The autonomous setpoint-following mode is
        OFFBOARD, set via MAV_CMD_DO_SET_MODE with PX4 custom-mode bits, not via
        mode_mapping()["GUIDED"].
      - Engage order: PX4 REFUSES to enter OFFBOARD unless a stream of setpoints
        is ALREADY flowing faster than ~2 Hz. So we prime the setpoint stream
        first, THEN switch to OFFBOARD, THEN arm. (ArduPilot is GUIDED -> arm ->
        NAV_TAKEOFF, which PX4 rejects.)
      - Takeoff: in OFFBOARD there is no NAV_TAKEOFF; you climb by streaming
        setpoints. We raise the target altitude and let the stream fly there.
      - Continuity: PX4 drops OFFBOARD the instant setpoints (or, in Hard mode,
        the external position estimate) pause. So setpoints are emitted by a
        DEDICATED high-rate thread, decoupled from the agent's decision loop;
        `send_command` only updates the desired target. This is the guide's
        "decouple slow thinking from fast reflexes" applied to the control link.

    3D CONTROL VOCABULARY (climb + strafe):
        throttle -> body forward velocity   (vx, m/s)
        brake    -> cancels forward (hover); never reverse unless allow_reverse
        steering -> yaw rate                 (rad/s)
        lateral  -> body lateral velocity    (vy, m/s; +right)
        lift     -> vertical RATE intent; integrated into a target altitude that
                    is then held when lift returns to 0 (so the agent can climb
                    or descend through gates and the altitude sticks).
    A 2D caller that never sets lift/lateral gets the same altitude-holding,
    ground-plane behaviour as the ArduPilot adapter.

    HARD MODE (no GPS) SEAM:
        PX4 will not accept position/velocity setpoints until its EKF2 has a
        position estimate. With no GPS you must stream your own (VISION_POSITION_
        ESTIMATE / ODOMETRY) from a VIO/optical-flow source. That estimator is a
        separate module; this adapter exposes `publish_vision_estimate(...)` and a
        dedicated stream so it can be plugged in without touching control. Until
        it is wired, run Easy mode (GPS) by leaving external_vision false.

    SAFE SHUTDOWN: a copter must LAND, not disarm in the air. close() commands
    AUTO.LAND (or MAV_CMD_NAV_LAND) and waits for disarm before dropping the link.

    Runtime contract: get_frame / get_telemetry / send_command /
    get_mission_status / close
    """

    # ---- PX4 custom-mode constants (stable PX4 enum values, safe to inline) --
    PX4_MAIN_MODE_AUTO = 4
    PX4_MAIN_MODE_OFFBOARD = 6
    PX4_SUB_MODE_AUTO_LAND = 6

    # SET_POSITION_TARGET_LOCAL_NED type_mask: use velocity + yaw_rate, ignore
    # position, acceleration, and yaw angle. (bit set = ignore)
    #   ignore x,y,z (0,1,2) | ignore afx,afy,afz (6,7,8) | ignore yaw (10)
    TYPE_MASK_VEL_YAWRATE = 0b0000010111000111  # 1479

    def __init__(self, config: dict[str, Any] | None = None):
        from pymavlink import mavutil  # lazy: only the mavlink adapters need it

        self.mavutil = mavutil
        self.config = config or {}
        c = self.config.get("mavlink", {}) or {}

        # PX4 SITL exposes the offboard MAVLink port on 14540 (QGC uses 14550).
        self.connection_string = str(c.get("connection", "udp:127.0.0.1:14540"))
        self.heartbeat_timeout = float(c.get("heartbeat_timeout_seconds", 30.0))
        self.mode_timeout = float(c.get("mode_timeout_seconds", 10.0))
        self.arm_timeout = float(c.get("arm_timeout_seconds", 20.0))
        self.takeoff_alt = float(c.get("takeoff_alt_m", 5.0))
        self.takeoff_timeout = float(c.get("takeoff_timeout_seconds", 40.0))
        self.max_steps = int(c.get("max_steps", 10000))

        # Setpoint stream: a dedicated thread emits the latest target at this
        # rate, independent of the agent loop. Must stay well above PX4's ~2 Hz
        # offboard floor; 20 Hz is a safe default.
        self.setpoint_hz = float(c.get("setpoint_hz", 20.0))
        self.priming_seconds = float(c.get("priming_seconds", 1.0))

        # Indoor/arena-safe motion caps.
        self.max_speed = float(c.get("max_speed_mps", 1.0))        # body fwd vel
        self.max_strafe = float(c.get("max_strafe_mps", 0.7))      # body lateral
        self.max_yaw_rate = float(c.get("max_yaw_rate_rps", 0.5))  # rad/s
        self.alt_hold_gain = float(c.get("alt_hold_gain", 0.5))
        self.max_climb = float(c.get("max_climb_mps", 0.5))
        self.min_alt = float(c.get("min_alt_m", 0.5))
        self.max_alt = float(c.get("max_alt_m", 30.0))
        self.allow_reverse = bool(c.get("allow_reverse", False))

        # Hard-mode external-vision seam (off until the VIO module is wired).
        self.external_vision = bool(c.get("external_vision", False))
        self.vision_hz = float(c.get("vision_hz", 20.0))

        self.video_source = str(c.get("video_source", "none")).lower()
        self.video_url = str(c.get("video_url", ""))
        self.video_device = int(c.get("video_device", 0))
        self.video_path = str(c.get("video_path", "/dev/shm/px4_frame.npy"))
        self.image_width = int(c.get("image_width", 640))
        self.image_height = int(c.get("image_height", 480))

        self.step = 0
        self._telemetry_lock = threading.Lock()
        self._telemetry: dict[str, Any] = {"speed": 0.0, "alt": 0.0}

        # Shared desired command (read by the setpoint thread every cycle).
        self._cmd_lock = threading.Lock()
        self._desired = {"throttle": 0.0, "steering": 0.0, "brake": 0.0,
                         "lift": 0.0, "lateral": 0.0}
        # Integrated altitude target; starts on the ground and is raised to
        # takeoff_alt once armed, then nudged by `lift`.
        self.target_alt = 0.0

        # Latest external pose to publish in Hard mode (set by the VIO module).
        self._vision_lock = threading.Lock()
        self._vision: dict[str, float] | None = None

        self._failed = False
        self._fail_reason: str | None = None
        self._armed = False
        self._offboard = False
        self._stop = threading.Event()
        self._rx_thread: threading.Thread | None = None
        self._sp_thread: threading.Thread | None = None
        self._ev_thread: threading.Thread | None = None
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
        print(f"[px4] FAILED ({reason}): {message}")

    def _connect(self) -> None:
        print(f"[px4] connecting: {self.connection_string}")
        self.mav = self.mavutil.mavlink_connection(self.connection_string)

        if not self.mav.wait_heartbeat(timeout=self.heartbeat_timeout):
            self._fail("no_heartbeat",
                       f"no heartbeat within {self.heartbeat_timeout}s. Is PX4 SITL up?")
            return
        print(f"[px4] heartbeat from system {self.mav.target_system}")

        # Start the external-vision stream first if Hard mode is configured: PX4
        # needs a position estimate before it will accept setpoints at all.
        if self.external_vision:
            self._ev_thread = threading.Thread(
                target=self._vision_loop, daemon=True)
            self._ev_thread.start()

        # Prime the setpoint stream BEFORE requesting OFFBOARD (PX4 requirement),
        # then keep it running for the whole flight.
        self._sp_thread = threading.Thread(target=self._setpoint_loop, daemon=True)
        self._sp_thread.start()
        print(f"[px4] priming setpoint stream for {self.priming_seconds}s...")
        time.sleep(self.priming_seconds)

        if not self._set_offboard():
            return
        if not self._arm():
            return
        self._takeoff()

    def _set_offboard(self) -> bool:
        """Switch PX4 into OFFBOARD via MAV_CMD_DO_SET_MODE custom-mode bits."""
        base = self.mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        self.mav.mav.command_long_send(
            self.mav.target_system, self.mav.target_component,
            self.mavutil.mavlink.MAV_CMD_DO_SET_MODE,
            0,
            float(base), float(self.PX4_MAIN_MODE_OFFBOARD), 0, 0, 0, 0, 0,
        )
        deadline = time.time() + self.mode_timeout
        while time.time() < deadline:
            hb = self.mav.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if hb is None:
                continue
            if self._heartbeat_main_mode(hb) == self.PX4_MAIN_MODE_OFFBOARD:
                self._offboard = True
                print("[px4] mode -> OFFBOARD (confirmed)")
                return True
        self._fail("offboard_not_confirmed",
                   f"OFFBOARD not confirmed within {self.mode_timeout}s. "
                   "Are setpoints streaming, and (Hard mode) is the external "
                   "position estimate flowing? PX4 rejects OFFBOARD otherwise.")
        return False

    def _heartbeat_main_mode(self, hb: Any) -> int:
        """PX4 packs the main mode into bits 16-23 of HEARTBEAT.custom_mode."""
        try:
            if not (hb.base_mode
                    & self.mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED):
                return -1
            return (int(hb.custom_mode) >> 16) & 0xFF
        except Exception:
            return -1

    def _arm(self) -> bool:
        print("[px4] arming...")
        deadline = time.time() + self.arm_timeout
        last_retry = 0.0
        last_status = ""
        while time.time() < deadline:
            now = time.time()
            if now - last_retry > 2.0:
                self.mav.mav.command_long_send(
                    self.mav.target_system, self.mav.target_component,
                    self.mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                    0, 1, 0, 0, 0, 0, 0, 0,
                )
                last_retry = now

            st = self.mav.recv_match(type="STATUSTEXT", blocking=False, timeout=0.0)
            if st is not None:
                text = str(getattr(st, "text", "")).strip()
                if text and text != last_status:
                    print(f"[px4] {text}")
                    last_status = text

            hb = self.mav.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if hb is not None and (
                hb.base_mode & self.mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
            ):
                self._armed = True
                print("[px4] armed (confirmed)")
                return True

        self._fail(
            "arm_timeout",
            f"not armed within {self.arm_timeout}s. "
            f"Last status: {last_status or 'none'}. PX4 refuses to arm in "
            "OFFBOARD without a healthy position estimate (Hard mode: external "
            "vision) and a live setpoint stream.",
        )
        return False

    def _takeoff(self) -> bool:
        """Climb in OFFBOARD by raising the target altitude; the setpoint thread
        flies there. No NAV_TAKEOFF: that is an Auto-mode command PX4 ignores in
        OFFBOARD."""
        print(f"[px4] takeoff to {self.takeoff_alt} m (offboard climb)...")
        with self._cmd_lock:
            self.target_alt = self.takeoff_alt
        # Read LOCAL_POSITION_NED directly here: the telemetry thread is not
        # started until bring-up finishes, so we cannot rely on it yet. The
        # setpoint thread is meanwhile streaming the climb toward target_alt.
        deadline = time.time() + self.takeoff_timeout
        while time.time() < deadline:
            msg = self.mav.recv_match(
                type="LOCAL_POSITION_NED", blocking=True, timeout=1.0
            )
            if msg is None:
                continue
            alt = float(-msg.z)  # NED: up = -z, height above takeoff point
            # Seed the shared altitude so the setpoint thread holds (not climbs)
            # the instant the telemetry thread takes over.
            with self._telemetry_lock:
                self._telemetry["alt"] = alt
            if alt >= 0.95 * self.takeoff_alt:
                print(f"[px4] reached {alt:.1f} m")
                return True
        self._fail("takeoff_not_confirmed",
                   f"did not reach {self.takeoff_alt} m within {self.takeoff_timeout}s.")
        return False

    def _open_video(self) -> None:
        if self.video_source in ("none", ""):
            return
        if self.video_source == "shm":
            # Frames arrive via an out-of-process bridge writing video_path
            # (e.g. the WebRTC ingest, once wired).
            return
        if self.video_source == "gz":
            try:
                from adapters.gz_video_source import GzVideoSource
                topic = str((self.config.get("mavlink", {}) or {}).get("video_topic", "/camera"))
                self._gz_source = GzVideoSource(topic=topic)
            except Exception as exc:
                print(f"[px4] gz video source failed: {exc!r}")
                self._gz_source = None
            return
        try:
            import cv2
            if self.video_source == "udp" and self.video_url:
                self._capture = cv2.VideoCapture(self.video_url, cv2.CAP_GSTREAMER)
            elif self.video_source == "device":
                self._capture = cv2.VideoCapture(self.video_device)
            if self._capture is not None and not self._capture.isOpened():
                print(f"[px4] video source failed to open: {self.video_source}")
                self._capture = None
        except Exception as exc:
            print(f"[px4] video init failed: {exc!r}")
            self._capture = None

    # ---- background loops -------------------------------------------------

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
                elif mtype == "LOCAL_POSITION_NED":
                    self._telemetry["alt"] = float(-msg.z)  # NED: up = -z
                    self._telemetry["x"] = float(msg.x)
                    self._telemetry["y"] = float(msg.y)
                    self._telemetry["vx"] = float(msg.vx)
                    self._telemetry["vy"] = float(msg.vy)
                elif mtype == "ATTITUDE":
                    self._telemetry["yaw_rad"] = float(msg.yaw)
                elif mtype == "HEARTBEAT":
                    self._armed = bool(
                        msg.base_mode & self.mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                    )
                    self._offboard = (
                        self._heartbeat_main_mode(msg) == self.PX4_MAIN_MODE_OFFBOARD
                    )
                    self._telemetry["armed"] = self._armed
                    self._telemetry["offboard"] = self._offboard

    def _setpoint_loop(self) -> None:
        """Emit the latest desired setpoint at a fixed high rate, forever. This
        is what keeps PX4 in OFFBOARD; it must never pause while flying."""
        period = 1.0 / max(self.setpoint_hz, 1.0)
        last = time.time()
        while not self._stop.is_set():
            now = time.time()
            dt = now - last
            last = now

            with self._cmd_lock:
                d = dict(self._desired)
                # Integrate the vertical-rate intent into the held target alt.
                if d["lift"] != 0.0:
                    self.target_alt += d["lift"] * self.max_climb * dt
                    self.target_alt = max(self.min_alt, min(self.max_alt, self.target_alt))
                target_alt = self.target_alt

            with self._telemetry_lock:
                current_alt = float(self._telemetry.get("alt", 0.0))
            alt_error = target_alt - current_alt

            vx, vy, vz, yaw_rate = self._body_velocity_setpoint(
                d["throttle"], d["steering"], d["brake"], d["lateral"], alt_error,
                max_speed=self.max_speed, max_strafe=self.max_strafe,
                max_yaw_rate=self.max_yaw_rate, alt_hold_gain=self.alt_hold_gain,
                max_climb=self.max_climb, allow_reverse=self.allow_reverse,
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
                print(f"[px4] setpoint send failed: {exc!r}")

            sleep = period - (time.time() - now)
            if sleep > 0:
                time.sleep(sleep)

    def _vision_loop(self) -> None:
        """Hard-mode seam: stream the latest external pose to EKF2 as
        VISION_POSITION_ESTIMATE so PX4 can localize without GPS. The pose is
        supplied by the (separate) VIO/optical-flow module via
        publish_vision_estimate(); until that is wired this loop simply idles."""
        period = 1.0 / max(self.vision_hz, 1.0)
        while not self._stop.is_set():
            with self._vision_lock:
                v = dict(self._vision) if self._vision is not None else None
            if v is not None:
                try:
                    usec = int(v.get("usec", 0))
                    self.mav.mav.vision_position_estimate_send(
                        usec,
                        float(v.get("x", 0.0)), float(v.get("y", 0.0)),
                        float(v.get("z", 0.0)),
                        float(v.get("roll", 0.0)), float(v.get("pitch", 0.0)),
                        float(v.get("yaw", 0.0)),
                    )
                except Exception as exc:
                    print(f"[px4] vision estimate send failed: {exc!r}")
            time.sleep(period)

    def publish_vision_estimate(
        self, *, x: float, y: float, z: float, yaw: float = 0.0,
        roll: float = 0.0, pitch: float = 0.0, usec: int = 0,
    ) -> None:
        """Called by the VIO module each time it has a fresh pose. NED metres,
        radians; z is down-positive. The vision thread relays it to PX4."""
        with self._vision_lock:
            self._vision = {"x": x, "y": y, "z": z, "roll": roll,
                            "pitch": pitch, "yaw": yaw, "usec": usec}

    # ---- pure control mapping (unit-tested directly) ----------------------

    @staticmethod
    def _body_velocity_setpoint(
        throttle: float, steering: float, brake: float, lateral: float,
        alt_error: float, *, max_speed: float, max_strafe: float,
        max_yaw_rate: float, alt_hold_gain: float, max_climb: float,
        allow_reverse: bool,
    ) -> tuple[float, float, float, float]:
        """Map a 3D joystick command -> (vx, vy, vz, yaw_rate) in the BODY frame.

        Net forward = throttle - brake; with allow_reverse false a net-negative
        effort clamps to 0 (brake = hover, not fly backward). vy is lateral
        strafe (+right). vz holds altitude from alt_error: in NED up is negative,
        so a positive error (too low) yields a negative vz (climb)."""
        def clamp(v: float, lo: float, hi: float) -> float:
            return max(lo, min(hi, v))

        forward = clamp(float(throttle) - float(brake), -1.0, 1.0)
        if not allow_reverse and forward < 0.0:
            forward = 0.0
        steer = clamp(float(steering), -1.0, 1.0)
        strafe = clamp(float(lateral), -1.0, 1.0)

        vx = forward * max_speed
        vy = strafe * max_strafe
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
            "scenario": "mavlink_px4_copter",
            "adapter": "mavlink_px4_copter",
        })
        return telemetry

    def send_command(
        self, throttle: float, steering: float, brake: float,
        lift: float = 0.0, lateral: float = 0.0,
    ) -> None:
        """Update the desired target. The setpoint thread does the actual,
        continuous streaming to PX4 (so a slow decision tick never starves the
        offboard link)."""
        if self._failed:
            return
        with self._cmd_lock:
            self._desired = {
                "throttle": float(throttle), "steering": float(steering),
                "brake": float(brake), "lift": float(lift),
                "lateral": float(lateral),
            }
        self.step += 1

    def get_mission_status(self) -> dict[str, Any]:
        if self._failed:
            return {"active": False, "completed": False, "failed": True,
                    "reason": self._fail_reason or "mavlink_px4_failure"}
        completed = self.step >= self.max_steps
        return {"active": not completed, "completed": completed, "failed": False,
                "reason": "max_steps_reached" if completed else "running"}

    # ---- cleanup ----------------------------------------------------------

    def _land_and_disarm(self) -> None:
        """A copter must land, not disarm in the air. Command PX4 AUTO.LAND."""
        try:
            base = self.mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
            self.mav.mav.command_long_send(
                self.mav.target_system, self.mav.target_component,
                self.mavutil.mavlink.MAV_CMD_DO_SET_MODE,
                0, float(base), float(self.PX4_MAIN_MODE_AUTO),
                float(self.PX4_SUB_MODE_AUTO_LAND), 0, 0, 0, 0,
            )
            print("[px4] AUTO.LAND commanded")
        except Exception as exc:
            print(f"[px4] LAND command failed: {exc!r}")
            return
        deadline = time.time() + 40.0
        while time.time() < deadline:
            hb = self.mav.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if hb is None:
                continue
            if not (hb.base_mode & self.mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
                print("[px4] disarmed after landing")
                return

    def close(self) -> None:
        if self._armed and not self._failed:
            self._land_and_disarm()
        self._stop.set()
        for t in (self._sp_thread, self._ev_thread, self._rx_thread):
            if t is not None and t.is_alive():
                t.join(timeout=2.0)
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
