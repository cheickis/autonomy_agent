# adapters/hackathon_adapter.py

from __future__ import annotations

from typing import Any

import numpy as np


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
        - Ready for real simulator API integration
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.hackathon_config = self.config.get("hackathon", {}) or {}

        self.max_steps = int(self.hackathon_config.get("max_steps", 150))
        self.image_width = int(self.hackathon_config.get("image_width", 640))
        self.image_height = int(self.hackathon_config.get("image_height", 480))
        self.use_real_api = bool(self.hackathon_config.get("use_real_api", False))

        self.step = 0
        self.connected = False

        self.last_command: dict[str, float] = {
            "throttle": 0.0,
            "steering": 0.0,
            "brake": 0.0,
        }

        self._connect()

    def _connect(self) -> None:
        """
        Connect to the real simulator API if enabled.

        Placeholder behavior:
            use_real_api=False keeps the adapter in synthetic mode.

        Later, this is where we will initialize:
            - HTTP client
            - WebSocket client
            - simulator session
            - authentication token
            - stream handles
        """
        if not self.use_real_api:
            self.connected = False
            return

        # TODO:
        # Replace with real simulator connection logic.
        #
        # Example future fields:
        #   self.base_url = self.hackathon_config["base_url"]
        #   self.session = requests.Session()
        #   response = self.session.get(f"{self.base_url}/health")
        #   response.raise_for_status()
        #
        # For now, fail clearly if someone enables real API without implementation.
        raise NotImplementedError(
            "Hackathon real simulator API is not implemented yet. "
            "Set hackathon.use_real_api=false or implement _connect()."
        )

    def get_frame(self) -> np.ndarray:
        """
        Return the latest simulator frame.

        Expected output:
            numpy.ndarray with shape (H, W, 3), dtype uint8
        """
        if self.use_real_api:
            return self._fetch_frame_from_simulator()

        return self._synthetic_frame()

    def get_telemetry(self) -> dict[str, Any]:
        """
        Return normalized simulator telemetry.

        Required normalized fields:
            step
            speed

        Helpful debug fields:
            scenario
            cue
            adapter
        """
        if self.use_real_api:
            return self._fetch_telemetry_from_simulator()

        return self._synthetic_telemetry()

    def send_command(
        self,
        throttle: float,
        steering: float,
        brake: float,
    ) -> None:
        """
        Send joystick-style command to simulator.

        Command contract:
            throttle: 0.0 to 1.0
            steering: -1.0 to 1.0
            brake: 0.0 to 1.0
        """
        command = {
            "throttle": float(max(0.0, min(1.0, throttle))),
            "steering": float(max(-1.0, min(1.0, steering))),
            "brake": float(max(0.0, min(1.0, brake))),
        }

        self.last_command = command

        if self.use_real_api:
            self._send_command_to_simulator(command)
        else:
            self.step += 1

    def get_mission_status(self) -> dict[str, Any]:
        """
        Return mission status.

        Required fields:
            active
            completed
            failed
            reason
        """
        if self.use_real_api:
            return self._fetch_mission_status_from_simulator()

        return self._synthetic_mission_status()

    def _synthetic_frame(self) -> np.ndarray:
        """
        Synthetic frame used before the real simulator API is available.
        """
        return np.zeros(
            (self.image_height, self.image_width, 3),
            dtype=np.uint8,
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

    def _fetch_frame_from_simulator(self) -> np.ndarray:
        """
        Fetch one image frame from the real simulator.

        TODO:
        Implement after receiving simulator API details.
        """
        raise NotImplementedError("Real frame fetching is not implemented yet.")

    def _fetch_telemetry_from_simulator(self) -> dict[str, Any]:
        """
        Fetch telemetry from the real simulator and normalize it.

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