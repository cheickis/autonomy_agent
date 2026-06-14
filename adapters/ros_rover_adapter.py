# adapters/ros_rover_adapter.py

from __future__ import annotations

import base64
import math
import threading
import time
from typing import Any

import numpy as np

from agent.frame_utils import blank_frame, normalize_frame


class RosRoverAdapter:
    """
    Adapter for the green ROSMASTER X3 Plus rover running ROS 2 Humble.

    Talks to the rover's existing ROS 2 graph over rosbridge_server using
    roslibpy (websocket), so the agent's uv environment never needs ROS
    Python bindings. Same decision pipeline as every other adapter.

    Rover-side contract (from rover_driver_node.py):
        sub  /cmd_vel  geometry_msgs/Twist
                       driver clamps linear.x to [-1, 1], angular.z to [-5, 5];
                       linear.y is mecanum strafe (left at 0 here).
        pub  /odom     nav_msgs/Odometry  (speed = twist.twist.linear.x,
                       heading = yaw from pose.pose.orientation z/w).
        pub  /battery  std_msgs/Float32.
        SAFETY: the driver has a 0.5s cmd_vel watchdog that zeros the motors
        if commands stop arriving, so a dropped link self-stops the rover.

    Camera comes from realsense2_camera as a compressed JPEG:
        /camera/camera/color/image_raw/compressed  sensor_msgs/CompressedImage

    SAFETY (mirrors the mavlink adapter): with allow_reverse false (default),
    a net-negative forward effort clamps to 0 (stop), so stop / emergency_stop
    (throttle 0, brake 1) means STOP, never reverse.

    Indoor speed cap: the driver allows linear.x up to 1.0, but for an indoor
    demo we scale the normalized command by max_linear (default 0.25 m/s) and
    the normalized steering by max_angular. Tune these in config/ros_rover.yaml.

    Runtime contract:
        get_frame / get_telemetry / send_command / get_mission_status / close
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        c = self.config.get("ros_rover", {}) or {}

        self.host = str(c.get("rosbridge_host", "localhost"))
        self.port = int(c.get("rosbridge_port", 9090))
        self.connect_timeout = float(c.get("connect_timeout_seconds", 15.0))

        self.cmd_vel_topic = str(c.get("cmd_vel_topic", "/cmd_vel"))
        self.odom_topic = str(c.get("odom_topic", "/odom"))
        self.battery_topic = str(c.get("battery_topic", "/battery"))
        self.color_topic = str(
            c.get("color_topic", "/camera/camera/color/image_raw/compressed")
        )

        self.max_linear = float(c.get("max_linear", 0.25))
        self.max_angular = float(c.get("max_angular", 1.0))
        self.allow_reverse = bool(c.get("allow_reverse", False))

        self.image_width = int(c.get("image_width", 640))
        self.image_height = int(c.get("image_height", 480))
        self.max_steps = int(c.get("max_steps", 10000))

        self.step = 0
        self._lock = threading.Lock()
        self._telemetry: dict[str, Any] = {"speed": 0.0}
        self._latest_frame: np.ndarray | None = None
        self._failed = False
        self._fail_reason: str | None = None

        self._roslibpy = None
        self._ros = None
        self._cmd_pub = None
        self._connect()

    # ---- setup ------------------------------------------------------------

    def _fail(self, reason: str, message: str) -> None:
        self._failed = True
        self._fail_reason = reason
        print(f"[ros_rover] FAILED ({reason}): {message}")

    def _connect(self) -> None:
        import roslibpy  # lazy: only this adapter needs it

        self._roslibpy = roslibpy
        print(f"[ros_rover] connecting rosbridge ws://{self.host}:{self.port}")
        self._ros = roslibpy.Ros(host=self.host, port=self.port)
        try:
            self._ros.run()  # starts roslibpy's background event-loop thread
        except Exception as exc:
            self._fail("rosbridge_connect_failed", f"{exc!r}")
            return

        deadline = time.time() + self.connect_timeout
        while time.time() < deadline and not self._ros.is_connected:
            time.sleep(0.1)
        if not self._ros.is_connected:
            self._fail(
                "no_rosbridge",
                f"no rosbridge connection within {self.connect_timeout}s. "
                f"Is rosbridge_server up on {self.host}:{self.port}? "
                "(ros2 launch rosbridge_server rosbridge_websocket_launch.xml)",
            )
            return
        print("[ros_rover] rosbridge connected")

        # Publisher: /cmd_vel
        self._cmd_pub = roslibpy.Topic(
            self._ros, self.cmd_vel_topic, "geometry_msgs/Twist"
        )
        self._cmd_pub.advertise()

        # Subscribers. NOTE: if rosbridge rejects the 2-part type names, switch
        # to the 3-part form, e.g. "geometry_msgs/msg/Twist".
        roslibpy.Topic(self._ros, self.odom_topic, "nav_msgs/Odometry").subscribe(
            self._odom_cb
        )
        roslibpy.Topic(
            self._ros, self.battery_topic, "std_msgs/Float32"
        ).subscribe(self._battery_cb)
        roslibpy.Topic(
            self._ros, self.color_topic, "sensor_msgs/CompressedImage"
        ).subscribe(self._color_cb)

    # ---- subscription callbacks (run on the roslibpy thread) --------------

    def _odom_cb(self, msg: dict[str, Any]) -> None:
        try:
            twist = msg["twist"]["twist"]
            speed = float(twist["linear"]["x"])
            q = msg["pose"]["pose"]["orientation"]
            heading = self._yaw_from_quaternion(
                float(q.get("z", 0.0)), float(q.get("w", 1.0))
            )
        except (KeyError, TypeError, ValueError):
            return
        with self._lock:
            self._telemetry["speed"] = speed
            self._telemetry["heading"] = heading

    def _battery_cb(self, msg: dict[str, Any]) -> None:
        try:
            volts = float(msg["data"])
        except (KeyError, TypeError, ValueError):
            return
        with self._lock:
            self._telemetry["battery_voltage"] = volts

    def _color_cb(self, msg: dict[str, Any]) -> None:
        frame = self._decode_compressed(msg.get("data"))
        if frame is None:
            return
        with self._lock:
            self._latest_frame = frame

    # ---- pure helpers (unit-tested directly) ------------------------------

    @staticmethod
    def _yaw_from_quaternion(z: float, w: float) -> float:
        # Ground rover: pure-yaw quaternion (x = y = 0).
        return math.atan2(2.0 * w * z, 1.0 - 2.0 * z * z)

    @staticmethod
    def _decode_compressed(data: Any) -> "np.ndarray | None":
        import cv2

        if data is None:
            return None
        if isinstance(data, str):
            raw = base64.b64decode(data)
        elif isinstance(data, (bytes, bytearray)):
            raw = bytes(data)
        elif isinstance(data, list):
            raw = bytes(bytearray(data))
        else:
            return None
        arr = np.frombuffer(raw, dtype=np.uint8)
        if arr.size == 0:
            return None
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)  # BGR, matches cv2 convention

    def _twist_from_command(
        self, throttle: float, steering: float, brake: float
    ) -> dict[str, Any]:
        """Joystick-style command -> Twist dict for /cmd_vel.

        Net forward = throttle - brake. With allow_reverse false (default), a
        net-negative effort clamps to 0: brake dominance means STOP, not
        reverse. Forward and steer are normalized to [-1, 1], then scaled by
        the indoor caps.
        """
        forward = max(-1.0, min(1.0, float(throttle) - float(brake)))
        if not self.allow_reverse and forward < 0.0:
            forward = 0.0
        steer = max(-1.0, min(1.0, float(steering)))
        return {
            "linear": {"x": forward * self.max_linear, "y": 0.0, "z": 0.0},
            "angular": {"x": 0.0, "y": 0.0, "z": steer * self.max_angular},
        }

    # ---- runtime contract -------------------------------------------------

    def get_frame(self) -> np.ndarray:
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
        if frame is not None:
            return normalize_frame(
                frame=frame, width=self.image_width, height=self.image_height
            )
        return blank_frame(width=self.image_width, height=self.image_height)

    def get_telemetry(self) -> dict[str, Any]:
        with self._lock:
            telemetry = dict(self._telemetry)
        telemetry.update(
            {
                "step": self.step,
                "speed": float(telemetry.get("speed", 0.0)),
                "cue": "unknown",
                "scenario": "ros_rover",
                "adapter": "ros_rover",
            }
        )
        return telemetry

    def send_command(
        self, throttle: float, steering: float, brake: float
    ) -> None:
        if self._failed or self._cmd_pub is None:
            return
        twist = self._twist_from_command(throttle, steering, brake)
        try:
            self._cmd_pub.publish(self._roslibpy.Message(twist))
        except Exception as exc:
            print(f"[ros_rover] cmd_vel publish failed: {exc!r}")
        self.step += 1

    def get_mission_status(self) -> dict[str, Any]:
        if self._failed:
            return {
                "active": False,
                "completed": False,
                "failed": True,
                "reason": self._fail_reason or "ros_rover_failure",
            }
        completed = self.step >= self.max_steps
        return {
            "active": not completed,
            "completed": completed,
            "failed": False,
            "reason": "max_steps_reached" if completed else "running",
        }

    # ---- cleanup ----------------------------------------------------------

    def close(self) -> None:
        # SAFE SHUTDOWN: leave the rover stopped. Publish a zero Twist; even if
        # that does not land, the driver's 0.5s watchdog zeros the motors.
        try:
            if self._cmd_pub is not None:
                self._cmd_pub.publish(
                    self._roslibpy.Message(
                        {
                            "linear": {"x": 0.0, "y": 0.0, "z": 0.0},
                            "angular": {"x": 0.0, "y": 0.0, "z": 0.0},
                        }
                    )
                )
                self._cmd_pub.unadvertise()
        except Exception as exc:
            print(f"[ros_rover] neutral command on close failed: {exc!r}")
        try:
            if self._ros is not None and self._ros.is_connected:
                self._ros.terminate()
        except Exception:
            pass
