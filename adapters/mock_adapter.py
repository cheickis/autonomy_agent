import numpy as np

from adapters.base import SimulatorAdapter


class MockAdapter(SimulatorAdapter):
    """
    Simple mock simulator.

    It generates fake frames and fake telemetry.
    """

    def __init__(self, config: dict | None = None) -> None:
        mock_config = {}
        if config is not None:
            mock_config = config.get("mock", {})

        self.scenario_duration_steps = mock_config.get("scenario_duration_steps", 30)
        self.max_speed = mock_config.get("max_speed", 5.0)

        self.step = 0
        self.speed = 0.0
        self.heading = 0.0
        self.x = 0.0
        self.y = 0.0
        self.last_command = {
            "throttle": 0.0,
            "steering": 0.0,
            "brake": 0.0,
        }

    def get_frame(self) -> np.ndarray:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        scenario = self._current_scenario()

        if scenario == "go":
            frame[:, :, 1] = 120
        elif scenario == "left":
            frame[:, :320, 2] = 180
        elif scenario == "right":
            frame[:, 320:, 2] = 180
        elif scenario == "stop":
            frame[:, :, 2] = 255
        elif scenario == "obstacle":
            frame[180:300, 260:380, :] = 255

        return frame

    def get_telemetry(self) -> dict:
        return {
            "step": self.step,
            "speed": self.speed,
            "heading": self.heading,
            "position": {
                "x": self.x,
                "y": self.y,
            },
            "scenario": self._current_scenario(),
            "last_command": self.last_command,
        }

    def send_command(self, throttle: float, steering: float, brake: float) -> None:
        throttle = self._clamp(throttle, 0.0, 1.0)
        steering = self._clamp(steering, -1.0, 1.0)
        brake = self._clamp(brake, 0.0, 1.0)

        self.last_command = {
            "throttle": throttle,
            "steering": steering,
            "brake": brake,
        }

        self.speed += throttle * 0.10
        self.speed -= brake * 0.25
        self.speed = self._clamp(self.speed, 0.0, self.max_speed)

        self.heading += steering * 0.05
        self.x += self.speed * 0.1
        self.y += steering * 0.02

        self.step += 1

    def _current_scenario(self) -> str:
        phase = (self.step // self.scenario_duration_steps) % 5

        scenarios = [
            "go",
            "left",
            "right",
            "obstacle",
            "stop",
        ]

        return scenarios[phase]

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))
    
    def get_mission_status(self) -> dict:
        completed = self.step >= 150

        return {
            "active": not completed,
            "completed": completed,
            "failed": False,
            "reason": "mock_mission_complete" if completed else None,
        }