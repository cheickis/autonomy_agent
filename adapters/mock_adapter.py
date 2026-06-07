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

    This adapter simulates the official hackathon simulator API shape:

        get_frame()
        get_telemetry()
        send_command(throttle, steering, brake)
        get_mission_status()

    The scenario sequence can be driven from YAML config:

        mock:
          scenario_duration_steps: 20
          scenarios:
            - go
            - sign_left
            - obstacle
            - sign_right
            - stop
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

        self.step = 0
        self.last_command = {
            "throttle": 0.0,
            "steering": 0.0,
            "brake": 0.0,
        }

        self.max_steps = self.scenario_duration_steps * len(self.scenarios)

    def _current_scenario(self) -> str:
        scenario_index = self.step // self.scenario_duration_steps
        scenario_index = min(scenario_index, len(self.scenarios) - 1)
        return str(self.scenarios[scenario_index])

    def _scenario_to_cue(self, scenario: str) -> str:
        """
        Convert mock scenario names into perception-style cues.

        Basic cues:
            go, left, right, obstacle, stop

        Semantic demo cues:
            sign_left, sign_right, puzzle

        For semantic scenarios, the fast perception layer should see a semantic cue
        like "sign" or "puzzle", while the background reasoner can interpret the
        scenario-specific meaning.
        """
        if scenario == "sign_left":
            return "sign"

        if scenario == "sign_right":
            return "sign"

        if scenario == "puzzle":
            return "puzzle"

        return scenario

    def get_frame(self) -> np.ndarray:
        """
        Return a synthetic RGB frame.

        The frame content is simple on purpose. The current VLMReasoner is still
        a stub, so the useful scenario information is passed through frame_info
        and telemetry/logging rather than real image understanding.
        """
        scenario = self._current_scenario()

        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        # Add simple visual brightness changes so saved frames are not identical.
        if scenario == "go":
            frame[:, :, :] = 40
        elif scenario == "left":
            frame[:, :, :] = 70
        elif scenario == "right":
            frame[:, :, :] = 100
        elif scenario == "obstacle":
            frame[:, :, :] = 130
        elif scenario == "stop":
            frame[:, :, :] = 160
        elif scenario == "sign_left":
            frame[:, :, :] = 190
        elif scenario == "sign_right":
            frame[:, :, :] = 210
        elif scenario == "puzzle":
            frame[:, :, :] = 230
        else:
            frame[:, :, :] = 20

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

        self.step += 1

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

    def get_mission_status(self) -> dict[str, Any]:
        active = self.step < self.max_steps

        return {
            "active": active,
            "completed": not active,
            "failed": False,
            "reason": None if active else "mock_mission_complete",
        }

    def _mock_speed_for_scenario(self, scenario: str) -> float:
        if scenario in {"stop", "obstacle"}:
            return 0.0

        return 1.0