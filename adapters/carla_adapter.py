# adapters/carla_adapter.py

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from agent.frame_utils import blank_frame, normalize_frame


class CarlaAdapter:
    """
    CARLA simulator adapter (CARLA 0.9.x Python API).

    Conforms to the runtime contract used by the autonomy loop:
        get_frame()
        get_telemetry()
        send_command(throttle, steering, brake)
        get_mission_status()
        get_depth()    # extra: metric depth for the fast-loop obstacle check
        close()        # extra: restore sim settings, destroy actors

    Notes:
      - Sensor callbacks run on CARLA's own thread, so the latest RGB/depth
        frames are guarded by locks.
      - In synchronous mode the world is ticked once per send_command, matching
        the one-decision-per-step model of the loop. Run the CARLA server with
        the same fixed timestep.
      - CARLA does not give you a semantic "cue", so telemetry cue is "unknown".
        Use the CV perception backend (and the VLM) with this adapter.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        import carla  # lazy import so the mock workflow never needs CARLA

        self.carla = carla
        self.config = config or {}
        carla_config = self.config.get("carla", {}) or {}

        host = str(carla_config.get("host", "127.0.0.1"))
        port = int(carla_config.get("port", 2000))
        timeout = float(carla_config.get("timeout_seconds", 10.0))

        self.image_width = int(carla_config.get("image_width", 640))
        self.image_height = int(carla_config.get("image_height", 480))
        self.fov = float(carla_config.get("fov", 90.0))
        self.synchronous = bool(carla_config.get("synchronous", True))
        self.fixed_delta_seconds = float(carla_config.get("fixed_delta_seconds", 0.05))
        self.max_steps = int(carla_config.get("max_steps", 1000))
        self.vehicle_filter = str(carla_config.get("vehicle_filter", "vehicle.tesla.model3"))
        self.use_depth = bool(carla_config.get("use_depth", False))
        self.spawn_index = int(carla_config.get("spawn_index", 0))

        self.client = carla.Client(host, port)
        self.client.set_timeout(timeout)
        self.world = self.client.get_world()

        self._original_settings = self.world.get_settings()
        if self.synchronous:
            settings = self.world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = self.fixed_delta_seconds
            self.world.apply_settings(settings)

        self.step = 0
        self.command_count = 0
        self.last_command: dict[str, float] = {
            "throttle": 0.0,
            "steering": 0.0,
            "brake": 0.0,
        }

        self._frame_lock = threading.Lock()
        self._latest_rgb: np.ndarray = blank_frame(
            width=self.image_width,
            height=self.image_height,
        )

        self._depth_lock = threading.Lock()
        self._latest_depth: np.ndarray | None = None

        self._collision = False

        self.vehicle = None
        self.camera = None
        self.depth_camera = None
        self.collision_sensor = None
        self._actors: list[Any] = []

        self._spawn()

    # ---- setup -----------------------------------------------------------

    def _spawn(self) -> None:
        carla = self.carla
        blueprint_library = self.world.get_blueprint_library()

        vehicle_bps = blueprint_library.filter(self.vehicle_filter)
        if not vehicle_bps:
            raise RuntimeError(f"No vehicle blueprint matched: {self.vehicle_filter}")
        vehicle_bp = vehicle_bps[0]

        spawn_points = self.world.get_map().get_spawn_points()
        if not spawn_points:
            raise RuntimeError("Map has no spawn points.")
        transform = spawn_points[self.spawn_index % len(spawn_points)]

        self.vehicle = self.world.spawn_actor(vehicle_bp, transform)
        self._actors.append(self.vehicle)

        camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))

        rgb_bp = blueprint_library.find("sensor.camera.rgb")
        rgb_bp.set_attribute("image_size_x", str(self.image_width))
        rgb_bp.set_attribute("image_size_y", str(self.image_height))
        rgb_bp.set_attribute("fov", str(self.fov))
        self.camera = self.world.spawn_actor(
            rgb_bp, camera_transform, attach_to=self.vehicle
        )
        self.camera.listen(self._on_rgb)
        self._actors.append(self.camera)

        if self.use_depth:
            depth_bp = blueprint_library.find("sensor.camera.depth")
            depth_bp.set_attribute("image_size_x", str(self.image_width))
            depth_bp.set_attribute("image_size_y", str(self.image_height))
            depth_bp.set_attribute("fov", str(self.fov))
            self.depth_camera = self.world.spawn_actor(
                depth_bp, camera_transform, attach_to=self.vehicle
            )
            self.depth_camera.listen(self._on_depth)
            self._actors.append(self.depth_camera)

        collision_bp = blueprint_library.find("sensor.other.collision")
        self.collision_sensor = self.world.spawn_actor(
            collision_bp, carla.Transform(), attach_to=self.vehicle
        )
        self.collision_sensor.listen(self._on_collision)
        self._actors.append(self.collision_sensor)

        # Warm up so the first get_frame has real data.
        if self.synchronous:
            self.world.tick()

    # ---- sensor callbacks (run on CARLA's thread) ------------------------

    def _on_rgb(self, image: Any) -> None:
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))
        bgr = array[:, :, :3]  # CARLA delivers BGRA; first three channels are BGR
        with self._frame_lock:
            self._latest_rgb = np.ascontiguousarray(bgr)

    def _on_depth(self, image: Any) -> None:
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4)).astype(np.float32)
        b = array[:, :, 0]
        g = array[:, :, 1]
        r = array[:, :, 2]
        normalized = (r + g * 256.0 + b * 256.0 * 256.0) / (256.0 ** 3 - 1.0)
        meters = 1000.0 * normalized  # CARLA encodes [0, 1000] m
        with self._depth_lock:
            self._latest_depth = meters

    def _on_collision(self, _event: Any) -> None:
        self._collision = True

    # ---- runtime contract ------------------------------------------------

    def get_frame(self) -> np.ndarray:
        with self._frame_lock:
            frame = self._latest_rgb
        return normalize_frame(
            frame=frame,
            width=self.image_width,
            height=self.image_height,
            assume_rgb=False,
        )

    def get_depth(self) -> np.ndarray | None:
        with self._depth_lock:
            if self._latest_depth is None:
                return None
            return self._latest_depth.copy()

    def get_telemetry(self) -> dict[str, Any]:
        velocity = self.vehicle.get_velocity()
        speed = float(
            (velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2) ** 0.5
        )

        return {
            "step": self.step,
            "speed": speed,
            "scenario": "carla",
            "cue": "unknown",
            "adapter": "carla",
            "collision": bool(self._collision),
            "last_command": dict(self.last_command),
        }

    def send_command(
        self,
        throttle: float,
        steering: float,
        brake: float,
    ) -> None:
        throttle = float(max(0.0, min(1.0, throttle)))
        steering = float(max(-1.0, min(1.0, steering)))
        brake = float(max(0.0, min(1.0, brake)))

        control = self.carla.VehicleControl(
            throttle=throttle,
            steer=steering,
            brake=brake,
        )
        self.vehicle.apply_control(control)

        self.last_command = {
            "throttle": throttle,
            "steering": steering,
            "brake": brake,
        }

        if self.synchronous:
            self.world.tick()

        self.command_count += 1
        self.step += 1

    def get_mission_status(self) -> dict[str, Any]:
        if self._collision:
            return {
                "active": False,
                "completed": False,
                "failed": True,
                "reason": "collision",
            }

        completed = self.command_count >= self.max_steps
        return {
            "active": not completed,
            "completed": completed,
            "failed": False,
            "reason": "carla_max_steps_reached" if completed else "running",
        }

    # ---- cleanup ---------------------------------------------------------

    def close(self) -> None:
        for actor in self._actors:
            try:
                if hasattr(actor, "stop"):
                    actor.stop()
            except Exception:
                pass
            try:
                actor.destroy()
            except Exception:
                pass
        self._actors = []

        try:
            self.world.apply_settings(self._original_settings)
        except Exception:
            pass
