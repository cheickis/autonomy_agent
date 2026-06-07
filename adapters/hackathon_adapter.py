# adapters/hackathon_adapter.py

from __future__ import annotations

from typing import Any

import numpy as np

from agent.frame_utils import blank_frame, normalize_frame


class HackathonAdapter:
    """
    Adapter for the final hackathon simulator API.

    Runtime contract used by the autonomy loop:

        get_frame()
        get_telemetry()
        send_command(throttle, steering, brake)
        get_mission_status()

    Current status:
        - Structurally valid
        - Uses safe placeholder data
        - Has robust frame normalization
        - Ready for real simulator API integration
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.hackathon_config = self.config.get("hackathon", {}) or {}

        self.max_steps = int(self.hackathon_config.get("max_steps", 150))
        self.image_width = int(self.hackathon_config.get("image_width", 640))
        self.image_height = int(self.hackathon_config.get("image_height", 480))
        self.assume_rgb = bool(self.hackathon_config.get("assume_rgb", False))
        self.use_real_api = bool(self.hackathon_config.get("use_real_api", False))

        self.step = 0
        self.connected = False

        self.last_command: dict[str, float] = {
            "throttle": 0.0,
            "steering": 0.0,
            "brake": 0.0,
        }

        self.last_valid_frame = blank_frame(
            width=self.image_width,
            height=self.image_height,
        )

        self._connect()

    def _connect(self) -> None:
        """
        Connect to the real simulator API if enabled.
        """
        if not self.use_real_api:
            self.connected = False
            return

        raise NotImplementedError(
            "Hackathon real simulator API is not implemented yet. "
            "Set hackathon.use_real_api=false or implement _connect()."
        )

    def get_frame(self) -> np.ndarray:
        """
        Return the latest simulator frame.

        Output:
            numpy.ndarray with shape (H, W, 3), dtype uint8
        """
        if self.use_real_api:
            raw_frame = self._fetch_frame_from_simulator()
        else:
            raw_frame = self._synthetic_frame()

        frame = normalize_frame(
            frame=raw_frame,
            width=self.image_width,
            height=self.image_height,
            assume_rgb=self.assume_rgb,
        )

        self.last_valid_frame = frame
        return frame

    def get_telemetry(self) -> dict[str, Any]:
        """
        Return normalized simulator telemetry.
        """
        if self.use_real_api:
            raw_telemetry = self._fetch_telemetry_from_simulator()
            return self._normalize_telemetry(raw_telemetry)

        return self._synthetic_telemetry()

    def send_command(
        self,
        throttle: float,
        steering: float,
        brake: float,
    ) -> None:
        """
        Send joystick-style command to simulator.
        """
        command = self._normalize_command(
            throttle=throttle,
            steering=steering,
            brake=brake,
        )

        self.last_command = command

        if self.use_real_api:
            self._send_command_to_simulator(command)
        else:
            self.step += 1

    def get_mission_status(self) -> dict[str, Any]:
        """
        Return mission status.
        """
        if self.use_real_api:
            raw_status = self._fetch_mission_status_from_simulator()
            return self._normalize_mission_status(raw_status)

        return self._synthetic_mission_status()

    def _normalize_command(
        self,
        throttle: float,
        steering: float,
        brake: float,
    ) -> dict[str, float]:
        return {
            "throttle": float(max(0.0, min(1.0, throttle))),
            "steering": float(max(-1.0, min(1.0, steering))),
            "brake": float(max(0.0, min(1.0, brake))),
        }

    def _normalize_telemetry(
        self,
        telemetry: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """
        Convert real simulator telemetry into the normalized format expected
        by the autonomy loop.
        """
        telemetry = telemetry or {}

        step = telemetry.get("step", self.step)
        speed = telemetry.get("speed", telemetry.get("velocity", 0.0))
        cue = telemetry.get("cue", "unknown")
        scenario = telemetry.get("scenario", "hackathon_real")

        try:
            step_int = int(step)
        except (TypeError, ValueError):
            step_int = self.step

        try:
            speed_float = float(speed)
        except (TypeError, ValueError):
            speed_float = 0.0

        normalized = dict(telemetry)
        normalized.update(
            {
                "step": step_int,
                "speed": speed_float,
                "cue": str(cue),
                "scenario": str(scenario),
                "adapter": "hackathon",
            }
        )

        self.step = max(self.step, step_int)

        return normalized

    def _normalize_mission_status(
        self,
        status: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """
        Convert real simulator mission status into the normalized format
        expected by the main loop.
        """
        status = status or {}

        completed = bool(status.get("completed", False))
        failed = bool(status.get("failed", False))

        active = status.get("active")

        if active is None:
            active = not completed and not failed

        return {
            "active": bool(active),
            "completed": completed,
            "failed": failed,
            "reason": str(status.get("reason", "running")),
        }

    def _synthetic_frame(self) -> np.ndarray:
        """
        Synthetic frame used before the real simulator API is available.
        """
        return blank_frame(
            width=self.image_width,
            height=self.image_height,
        )

    def _synthetic_telemetry(self) -> dict[str, Any]:
        """
        Synthetic telemetry used before the real simulator API is available.
        """
        speed = float(self.last_command.get("throttle", 0.0)) * 2.0

        return {
            "step": self.step,
            "speed": speed,
            "scenario": "hackathon_placeholder",
            "cue": "unknown",
            "adapter": "hackathon",
        }

    def _synthetic_mission_status(self) -> dict[str, Any]:
        """
        Synthetic mission status used before the real simulator API is available.
        """
        completed = self.step >= self.max_steps

        return {
            "active": not completed,
            "completed": completed,
            "failed": False,
            "reason": (
                "hackathon_placeholder_complete"
                if completed
                else "running"
            ),
        }

    def _fetch_frame_from_simulator(self) -> Any:
        """
        Fetch one image frame from the real simulator.

        TODO:
        Implement after receiving simulator API details.
        """
        raise NotImplementedError("Real frame fetching is not implemented yet.")

    def _fetch_telemetry_from_simulator(self) -> dict[str, Any]:
        """
        Fetch telemetry from the real simulator.

        TODO:
        Implement after receiving simulator API details.
        """
        raise NotImplementedError("Real telemetry fetching is not implemented yet.")

    def _send_command_to_simulator(
        self,
        command: dict[str, float],
    ) -> None:
        """
        Send joystick command to the real simulator.

        TODO:
        Implement after receiving simulator API details.
        """
        raise NotImplementedError("Real command sending is not implemented yet.")

    def _fetch_mission_status_from_simulator(self) -> dict[str, Any]:
        """
        Fetch mission status from the real simulator.

        TODO:
        Implement after receiving simulator API details.
        """
        raise NotImplementedError("Real mission status fetching is not implemented yet.")