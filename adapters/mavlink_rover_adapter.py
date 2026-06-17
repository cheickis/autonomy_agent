# adapters/mavlink_rover_adapter.py

from __future__ import annotations

import os
import threading
import time
from typing import Any

import numpy as np

from agent.frame_utils import blank_frame, normalize_frame


class MavlinkRoverAdapter:
    """
    Adapter for the organizers' Calgary-style local sim stack:
    ArduPilot SITL (+ optional Gazebo) controlled over MAVLink via pymavlink.

    AXIS MAPPING (verified against ArduPilot master,
    Rover/GCS_MAVLink_Rover.cpp handle_manual_control_axes):

        Rover consumes MANUAL_CONTROL **y** (steering) and **z** (throttle).
        x and r are IGNORED by Rover. Range is -1000..1000, neutral 0,
        mapped linearly across the RC channel (manual_override in
        GCS_Common.cpp). Unused axes must be 0x7FFF.

        Copter consumes the axes DIFFERENTLY (x/y pitch/roll, z throttle,
        r yaw). This adapter is Rover-only; do not point it at a copter.

    BRING-UP (mirrors the organizers' own demo scripts):
        1. connect + heartbeat
        2. request data streams
        3. confirm a position/estimator precondition for arming:
             - GPS present: wait for a 3D fix (wait_for_gps)
             - GPS denied:  wait for EKF (non-GPS) readiness instead of
                            skipping the check (require_ekf_ready)
        4. set mode via mode_mapping() and CONFIRM from heartbeat
        5. arm and CONFIRM armed bit, with named failure reasons

    Every stage failure sets self._failed + self._fail_reason so
    get_mission_status() reports it instead of the agent driving a
    vehicle that silently ignored its commands.

    Frame source is configurable because camera transport varies:
        video_source: "shm"     -> read BGR .npy written by
                                   tools/gz_frame_bridge.py. The bridge owns the
                                   gz bindings under system python; this agent
                                   stays in the uv venv. PROVEN copter path.
        video_source: "gz"      -> in-process gz-transport. Needs the gz bindings
                                   visible to THIS process, which the uv venv
                                   does NOT have. Use "shm" instead under uv.
        video_source: "udp"     -> GStreamer/UDP H.264 (cv2.VideoCapture)
        video_source: "device"  -> local camera index
        video_source: "none"    -> blank frames (control-only bring-up)
    Note: the Calgary stack has NO camera at all; use "none" against it. For
    Gazebo with a camera, prefer "shm" so the agent needs no gz bindings.

    Runtime contract:
        get_frame / get_telemetry / send_command / get_mission_status / close
    """

    def __init__(self, config: dict[str, Any] | None = None):
        from pymavlink import mavutil  # lazy: only this adapter needs it

        self.mavutil = mavutil
        self.config = config or {}
        c = self.config.get("mavlink", {}) or {}

        self.connection_string = str(c.get("connection", "mcast:"))
        self.heartbeat_timeout = float(c.get("heartbeat_timeout_seconds", 15.0))
        self.gps_fix_timeout = float(c.get("gps_fix_timeout_seconds", 60.0))
        self.wait_for_gps = bool(c.get("wait_for_gps", True))
        # GPS-denied bring-up. This is OPT-IN (default False) so existing
        # configs that set wait_for_gps false (e.g. control-only bring-up)
        # behave exactly as before: skip the gate and proceed. The jammed
        # profile turns it ON (config/mavlink_rover_gpsdenied.yaml). When on,
        # we do NOT skip verification; we confirm the estimator is healthy
        # without GPS by watching EKF_STATUS_REPORT instead of a 3D fix. Arming
        # itself still depends on the vehicle's ARMING_CHECK / EKF source
        # params, which the organizers' --add-param-file must relax.
        self.require_ekf_ready = bool(c.get("require_ekf_ready", False))
        self.ekf_ready_timeout = float(c.get("ekf_ready_timeout_seconds", 30.0))
        # Readiness is graded for MANUAL-mode, vision-reactive driving: the
        # genuine precondition is a healthy, initialised attitude solution.
        # A horizontal velocity/position estimate is NOT needed to drive via
        # direct throttle/steering, and a GPS-denied rover with no other aiding
        # runs the EKF in constant-position mode where those flags may never
        # set. So velocity and position are opt-in (default False); turn them on
        # only for modes that actually navigate.
        self.ekf_require_velocity = bool(c.get("ekf_require_velocity", False))
        self.ekf_require_position = bool(c.get("ekf_require_position", False))
        self.arm_on_start = bool(c.get("arm_on_start", False))
        self.arm_timeout = float(c.get("arm_timeout_seconds", 20.0))
        self.mode_on_start = c.get("mode_on_start")  # e.g. "MANUAL"
        # SAFETY: with allow_reverse false (default), brake > throttle clamps
        # to 0 (stop). Without this, stop/emergency_stop (throttle 0, brake 1)
        # commanded z=-1000: FULL REVERSE on a real rover.
        self.allow_reverse = bool(c.get("allow_reverse", False))
        self.mode_timeout = float(c.get("mode_timeout_seconds", 10.0))
        self.max_steps = int(c.get("max_steps", 10000))

        self.video_source = str(c.get("video_source", "none")).lower()
        self.video_url = str(c.get("video_url", ""))
        self.video_device = int(c.get("video_device", 0))
        self.shm_path = str(c.get("shm_path", "/dev/shm/gz_frame.npy"))
        self.image_width = int(c.get("image_width", 640))
        self.image_height = int(c.get("image_height", 480))

        self.step = 0
        self._telemetry_lock = threading.Lock()
        self._telemetry: dict[str, Any] = {"speed": 0.0}
        self._failed = False
        self._fail_reason: str | None = None
        self._armed = False
        self._mode: str | None = None
        self._stop = threading.Event()
        self._rx_thread: threading.Thread | None = None

        self._capture = None
        self._connect()
        self._open_video()

        if not self._failed:
            self._rx_thread = threading.Thread(
                target=self._telemetry_loop, daemon=True
            )
            self._rx_thread.start()

    # ---- setup ------------------------------------------------------------

    def _fail(self, reason: str, message: str) -> None:
        self._failed = True
        self._fail_reason = reason
        print(f"[mavlink] FAILED ({reason}): {message}")

    def _connect(self) -> None:
        print(f"[mavlink] connecting: {self.connection_string}")
        self.mav = self.mavutil.mavlink_connection(self.connection_string)

        if not self.mav.wait_heartbeat(timeout=self.heartbeat_timeout):
            self._fail(
                "no_heartbeat",
                f"no heartbeat within {self.heartbeat_timeout}s. "
                "Is SITL running? Check connection string.",
            )
            return
        print(f"[mavlink] heartbeat from system {self.mav.target_system}")

        # Ask for the standard streams (matches the organizers' demos).
        self.mav.mav.request_data_stream_send(
            self.mav.target_system,
            self.mav.target_component,
            self.mavutil.mavlink.MAV_DATA_STREAM_ALL,
            4,
            1,
        )

        # Arming needs a position/estimator precondition. With GPS we wait for
        # a 3D fix; with GPS denied we still verify the estimator is healthy,
        # just via EKF_STATUS_REPORT rather than a fix, so bring-up never
        # silently skips its own check.
        if self.wait_for_gps:
            if not self._wait_gps_fix():
                return
        elif self.require_ekf_ready:
            if not self._wait_ekf_ready():
                return

        if self.mode_on_start and not self._set_mode_confirmed(
            str(self.mode_on_start)
        ):
            return

        if self.arm_on_start:
            self._arm_confirmed()

    def _wait_gps_fix(self) -> bool:
        """Block until GPS 3D fix; arming needs a position estimate."""
        print("[mavlink] waiting for GPS 3D fix...")
        deadline = time.time() + self.gps_fix_timeout
        while time.time() < deadline:
            msg = self.mav.recv_match(
                type="GPS_RAW_INT", blocking=True, timeout=2.0
            )
            if msg is not None and msg.fix_type >= 3:
                print(
                    f"[mavlink] GPS OK (fix={msg.fix_type}, "
                    f"sats={msg.satellites_visible})"
                )
                return True
        self._fail(
            "no_gps_fix",
            f"no 3D fix within {self.gps_fix_timeout}s. "
            "SITL may still be booting; check its console.",
        )
        return False

    # MAVLink EKF_STATUS_FLAGS bits (fixed enum values, safe to inline).
    _EKF_ATTITUDE = 1
    _EKF_VELOCITY_HORIZ = 2
    _EKF_POS_HORIZ_REL = 8
    _EKF_POS_HORIZ_ABS = 16
    _EKF_UNINITIALIZED = 1024

    @staticmethod
    def _ekf_flags_ready(
        flags: int,
        require_velocity: bool = False,
        require_position: bool = False,
    ) -> bool:
        """Is the estimator healthy enough to arm WITHOUT GPS?

        Pure function so it is testable with no MAVLink connection. The baseline
        bar is a usable attitude solution with the filter past initialisation.
        That is the genuine precondition for MANUAL-mode, vision-reactive
        driving: you steer on pixels with direct throttle/steering, you do not
        navigate, so you do not need a horizontal velocity or position estimate.

        We deliberately do NOT require POS_HORIZ_ABS at any setting: absolute
        position needs GPS, which is exactly what is denied. In GPS-denied
        flight ArduPilot runs the EKF in constant-position mode and may not
        raise the velocity or relative-position flags at all, so requiring them
        by default would hang the arm. Turn require_velocity / require_position
        on only for modes that actually navigate.
        """
        cls = MavlinkRoverAdapter
        if flags & cls._EKF_UNINITIALIZED:
            return False
        ok = bool(flags & cls._EKF_ATTITUDE)
        if require_velocity:
            ok = ok and bool(flags & cls._EKF_VELOCITY_HORIZ)
        if require_position:
            ok = ok and bool(flags & cls._EKF_POS_HORIZ_REL)
        return ok

    def _wait_ekf_ready(self) -> bool:
        """GPS-denied readiness: confirm the EKF is healthy without a fix.

        Mirrors _wait_gps_fix but keys off EKF_STATUS_REPORT instead of
        GPS_RAW_INT, so the bring-up still verifies its own precondition when
        GPS is jammed rather than silently skipping the check.
        """
        print("[mavlink] GPS denied: waiting for EKF (non-GPS) readiness...")
        deadline = time.time() + self.ekf_ready_timeout
        last_flags = 0
        while time.time() < deadline:
            msg = self.mav.recv_match(
                type="EKF_STATUS_REPORT", blocking=True, timeout=2.0
            )
            if msg is None:
                continue
            last_flags = int(msg.flags)
            if self._ekf_flags_ready(
                last_flags,
                self.ekf_require_velocity,
                self.ekf_require_position,
            ):
                print(
                    f"[mavlink] EKF ready without GPS (flags={last_flags}, "
                    "attitude solution healthy)"
                )
                return True
        self._fail(
            "ekf_not_ready",
            f"EKF not healthy within {self.ekf_ready_timeout}s "
            f"(last flags={last_flags}). The estimator never reported a healthy "
            "attitude solution. Check that the GPS-denied param file relaxed "
            "the GPS arming checks and EKF source set.",
        )
        return False

    def _set_mode_confirmed(self, mode_name: str) -> bool:
        """Set mode via mode_mapping and confirm from heartbeat."""
        mapping = self.mav.mode_mapping() or {}
        mode_id = mapping.get(mode_name)
        if mode_id is None:
            self._fail(
                "unknown_mode",
                f"mode {mode_name!r} not in mapping {sorted(mapping)}. "
                "Wrong vehicle type? (copters have no MANUAL mode)",
            )
            return False

        self.mav.set_mode(mode_id)

        deadline = time.time() + self.mode_timeout
        while time.time() < deadline:
            hb = self.mav.recv_match(
                type="HEARTBEAT", blocking=True, timeout=1.0
            )
            if hb is None:
                continue
            current = self.mavutil.mode_string_v10(hb)
            if current == mode_name:
                self._mode = current
                print(f"[mavlink] mode -> {mode_name} (confirmed)")
                return True
        self._fail(
            "mode_not_confirmed",
            f"mode {mode_name} not confirmed within {self.mode_timeout}s.",
        )
        return False

    def _arm_confirmed(self) -> bool:
        """Arm and confirm the armed bit; surface STATUSTEXT on failure."""
        print("[mavlink] arming...")
        self.mav.mav.command_long_send(
            self.mav.target_system,
            self.mav.target_component,
            self.mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
            0,
            1, 0, 0, 0, 0, 0, 0,
        )

        deadline = time.time() + self.arm_timeout
        last_status = ""
        while time.time() < deadline:
            msg = self.mav.recv_match(
                type=["HEARTBEAT", "STATUSTEXT"], blocking=True, timeout=1.0
            )
            if msg is None:
                continue
            if msg.get_type() == "STATUSTEXT":
                last_status = msg.text
                continue
            armed = bool(
                msg.base_mode
                & self.mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
            )
            if armed:
                self._armed = True
                print("[mavlink] armed (confirmed)")
                return True
        self._fail(
            "arm_not_confirmed",
            f"not armed within {self.arm_timeout}s. "
            f"Last STATUSTEXT: {last_status!r}",
        )
        return False

    def _open_video(self) -> None:
        if self.video_source == "none":
            return

        if self.video_source == "shm":
            # PROVEN copter path: tools/gz_frame_bridge.py (system python3,
            # which owns the gz bindings) subscribes the camera topic and writes
            # each BGR frame atomically to a .npy in /dev/shm. This agent (uv
            # venv, NO gz bindings) just reads that file each tick. Decouples
            # gz-transport/protobuf entirely from the agent environment.
            self._shm_path = self.shm_path
            if not os.path.exists(self._shm_path):
                print(
                    f"[mavlink] shm frame file not present yet: "
                    f"{self._shm_path}. Start tools.gz_frame_bridge under "
                    "system python3 against the rover camera topic."
                )
            return

        if self.video_source == "gz":
            # Pattern-B-with-camera: frames come over gz-transport, not
            # MAVLink. UNTESTED without a live Gazebo; validate first with
            # tools/test_gz_video.py. Config: mavlink.video_topic.
            try:
                from adapters.gz_video_source import GzVideoSource

                topic = str(
                    (self.config.get("mavlink", {}) or {}).get(
                        "video_topic", "/camera"
                    )
                )
                self._gz_source = GzVideoSource(topic=topic)
            except Exception as exc:
                print(f"[mavlink] gz video source failed: {exc!r}")
                self._gz_source = None
            return

        try:
            import cv2

            if self.video_source == "udp" and self.video_url:
                self._capture = cv2.VideoCapture(
                    self.video_url, cv2.CAP_GSTREAMER
                )
            elif self.video_source == "device":
                self._capture = cv2.VideoCapture(self.video_device)

            if self._capture is not None and not self._capture.isOpened():
                print(
                    f"[mavlink] video source failed to open: "
                    f"{self.video_source}"
                )
                self._capture = None
        except Exception as exc:
            print(f"[mavlink] video init failed: {exc!r}")
            self._capture = None

    # ---- background telemetry ---------------------------------------------

    def _telemetry_loop(self) -> None:
        while not self._stop.is_set():
            try:
                msg = self.mav.recv_match(
                    type=[
                        "GLOBAL_POSITION_INT",
                        "VFR_HUD",
                        "ATTITUDE",
                        "HEARTBEAT",
                        "SYS_STATUS",
                    ],
                    blocking=True,
                    timeout=1.0,
                )
            except Exception:
                continue
            if msg is None:
                continue

            mtype = msg.get_type()
            with self._telemetry_lock:
                if mtype == "VFR_HUD":
                    self._telemetry["speed"] = float(msg.groundspeed)
                    self._telemetry["heading"] = float(msg.heading)
                elif mtype == "GLOBAL_POSITION_INT":
                    self._telemetry["latitude"] = msg.lat / 1e7
                    self._telemetry["longitude"] = msg.lon / 1e7
                    self._telemetry["relative_alt_m"] = (
                        msg.relative_alt / 1000.0
                    )
                elif mtype == "ATTITUDE":
                    self._telemetry["yaw_rad"] = float(msg.yaw)
                elif mtype == "SYS_STATUS":
                    self._telemetry["battery_pct"] = int(
                        msg.battery_remaining
                    )
                elif mtype == "HEARTBEAT":
                    self._armed = bool(
                        msg.base_mode
                        & self.mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                    )
                    self._telemetry["armed"] = self._armed
                    self._telemetry["mode"] = self.mavutil.mode_string_v10(
                        msg
                    )

    # ---- runtime contract ---------------------------------------------------

    @staticmethod
    def _read_shm_frame(path: str) -> "np.ndarray | None":
        """Read the latest BGR frame written by tools/gz_frame_bridge.py.

        The bridge writes atomically (mkstemp + os.replace), so a read sees a
        complete file or nothing, never a partial one. Returns None if the file
        is missing or malformed; the caller then yields a blank frame for that
        tick. Pure helper, unit-tested directly without a live connection.
        """
        try:
            frame = np.load(path)
        except (FileNotFoundError, ValueError, OSError, EOFError):
            return None
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            return None
        if frame.shape[2] != 3:
            return None
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        return frame

    def get_frame(self) -> np.ndarray:
        if getattr(self, "_shm_path", None) is not None:
            frame = self._read_shm_frame(self._shm_path)
            if frame is not None:
                return normalize_frame(
                    frame=frame,
                    width=self.image_width,
                    height=self.image_height,
                )
            return blank_frame(
                width=self.image_width, height=self.image_height
            )

        if getattr(self, "_gz_source", None) is not None:
            frame = self._gz_source.latest()
            if frame is not None:
                return normalize_frame(
                    frame=frame,
                    width=self.image_width,
                    height=self.image_height,
                )
            return blank_frame(
                width=self.image_width, height=self.image_height
            )

        if self._capture is not None:
            ok, frame = self._capture.read()
            if ok and frame is not None:
                return normalize_frame(
                    frame=frame,
                    width=self.image_width,
                    height=self.image_height,
                )
        return blank_frame(width=self.image_width, height=self.image_height)

    def get_telemetry(self) -> dict[str, Any]:
        with self._telemetry_lock:
            telemetry = dict(self._telemetry)

        telemetry.update(
            {
                "step": self.step,
                "speed": float(telemetry.get("speed", 0.0)),
                "cue": "unknown",
                "scenario": "mavlink_rover",
                "adapter": "mavlink",
            }
        )
        return telemetry

    def send_command(
        self, throttle: float, steering: float, brake: float
    ) -> None:
        """
        Joystick-style -> Rover MANUAL_CONTROL.

        Rover reads ONLY y (steering) and z (throttle). Net forward effort
        = throttle - brake. With allow_reverse false (default), a net
        negative effort clamps to 0: brake dominance means STOP. Set
        mavlink.allow_reverse: true only if reversing is intended.
        Unused axes are 0x7FFF.
        """
        if self._failed:
            return

        forward = max(-1.0, min(1.0, float(throttle) - float(brake)))
        if not self.allow_reverse and forward < 0.0:
            forward = 0.0  # brake dominance means STOP, not reverse
        steer = max(-1.0, min(1.0, float(steering)))

        try:
            self.mav.mav.manual_control_send(
                self.mav.target_system,
                0x7FFF,                # x: ignored by Rover
                int(steer * 1000),     # y: steering, -1000..1000
                int(forward * 1000),   # z: throttle, -1000..1000
                0x7FFF,                # r: ignored by Rover
                0,                     # buttons
            )
        except Exception as exc:
            print(f"[mavlink] manual_control failed: {exc!r}")

        self.step += 1

    def get_mission_status(self) -> dict[str, Any]:
        if self._failed:
            return {
                "active": False,
                "completed": False,
                "failed": True,
                "reason": self._fail_reason or "mavlink_failure",
            }

        completed = self.step >= self.max_steps
        return {
            "active": not completed,
            "completed": completed,
            "failed": False,
            "reason": "max_steps_reached" if completed else "running",
        }

    # ---- cleanup ------------------------------------------------------------

    def _safe_shutdown(self) -> None:
        """Neutral command + disarm, best effort. Never raises."""
        try:
            self.mav.mav.manual_control_send(
                self.mav.target_system,
                0x7FFF, 0, 0, 0x7FFF, 0,   # y=0 steering, z=0 throttle
            )
        except Exception as exc:
            print(f"[mavlink] neutral command on close failed: {exc!r}")

        if not self._armed:
            return
        try:
            self.mav.mav.command_long_send(
                self.mav.target_system,
                self.mav.target_component,
                self.mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,
                0, 0, 0, 0, 0, 0, 0,        # param1=0 -> disarm
            )
            print("[mavlink] disarm sent on close")
        except Exception as exc:
            print(f"[mavlink] disarm on close failed: {exc!r}")

    def close(self) -> None:
        # SAFE SHUTDOWN: an agent that dies mid-run must leave the vehicle
        # stopped and disarmed, not coasting on its last command until a
        # failsafe guesses. Best effort: neutral control, then disarm.
        self._safe_shutdown()
        self._stop.set()
        if self._rx_thread is not None and self._rx_thread.is_alive():
            self._rx_thread.join(timeout=2.0)
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass
        if getattr(self, "_gz_source", None) is not None:
            try:
                self._gz_source.close()
            except Exception:
                pass
        try:
            self.mav.close()
        except Exception:
            pass
