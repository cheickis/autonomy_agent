# adapters/mock_adapter.py

from __future__ import annotations

from typing import Any

import numpy as np


DEFAULT_SCENARIOS = [
    "go",
    "left",
    "right",
    "obstacle",
    "stop",
]


class MockAdapter:
    """
    Mock simulator adapter.

    Supports:
    - YAML-driven scenarios
    - old 150-step mission completion behavior
    - max_speed config used by existing tests
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}

        mock_config = self.config.get("mock", {}) or {}

        self.scenario_duration_steps = int(
            mock_config.get("scenario_duration_steps", 30)
        )

        self.scenarios = mock_config.get("scenarios", DEFAULT_SCENARIOS)

        if not self.scenarios:
            self.scenarios = DEFAULT_SCENARIOS

        self.max_speed = float(mock_config.get("max_speed", 1.0))

        self.step = 0
        self.command_count = 0

        self.last_command = {
            "throttle": 0.0,
            "steering": 0.0,
            "brake": 0.0,
        }

        # Keep old behavior: default mission completes after 150 commands.
        self.max_steps = int(
            mock_config.get(
                "max_steps",
                self.scenario_duration_steps * len(self.scenarios),
            )
        )

    def _current_scenario(self) -> str:
        scenario_index = self.step // self.scenario_duration_steps
        scenario_index = min(scenario_index, len(self.scenarios) - 1)
        return str(self.scenarios[scenario_index])

    def _scenario_to_cue(self, scenario: str) -> str:
        if scenario in {"sign_left", "sign_right"}:
            return "sign"

        if scenario == "puzzle":
            return "puzzle"

        return scenario

    def get_frame(self) -> np.ndarray:
        scenario = self._current_scenario()

        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        brightness_by_scenario = {
            "go": 40,
            "left": 70,
            "right": 100,
            "obstacle": 130,
            "stop": 160,
            "sign_left": 190,
            "sign_right": 210,
            "puzzle": 230,
        }

        brightness = brightness_by_scenario.get(scenario, 20)
        frame[:, :, :] = brightness

        return frame

    def get_telemetry(self) -> dict[str, Any]:
        scenario = self._current_scenario()
        cue = self._scenario_to_cue(scenario)

        telemetry = {
            "step": self.step,
            "speed": self._mock_speed_for_scenario(scenario),
            "scenario": scenario,
            "cue": cue,
            "last_command": dict(self.last_command),
        }

        return telemetry

    def send_command(
        self,
        throttle: float,
        steering: float,
        brake: float,
    ) -> None:
        self.last_command = {
            "throttle": float(throttle),
            "steering": float(steering),
            "brake": float(brake),
        }

        self.command_count += 1
        self.step += 1

    def get_mission_status(self) -> dict[str, Any]:
        active = self.command_count < self.max_steps

        return {
            "active": active,
            "completed": not active,
            "failed": False,
            "reason": None if active else "mock_mission_complete",
        }

    def _mock_speed_for_scenario(self, scenario: str) -> float:
        if scenario in {"stop", "obstacle"}:
            return 0.0

        throttle = float(self.last_command.get("throttle", 0.0))
        brake = float(self.last_command.get("brake", 0.0))

        if brake > 0.0:
            return 0.0

        return min(self.max_speed, max(0.0, throttle * self.max_speed))