from __future__ import annotations

from typing import Any


class VLMReasoner:
    """
    Stub interface for future vision-language reasoning.

    For now, this class does not load a real model.

    It supports a mock semantic demo so we can test the full architecture:

        fast loop
        → reasoning gate
        → background worker
        → reasoning state
        → arbitration
        → controller

    Later, the analyze() method can be replaced with a real VLM call.
    """

    def __init__(
        self,
        enabled: bool = False,
        config: dict | None = None,
    ):
        self.enabled = enabled
        self.config = config or {}

    def analyze(
        self,
        frame: Any,
        telemetry: dict | None = None,
    ) -> dict:
        telemetry = telemetry or {}

        if not self.enabled:
            return {
                "action": None,
                "confidence": 0.0,
                "reason": "VLM disabled",
                "source": "vlm_stub",
            }

        reasoning_config = self.config.get("reasoning", {})
        mock_demo_enabled = reasoning_config.get("mock_semantic_demo", False)

        if mock_demo_enabled:
            return self._mock_semantic_demo(telemetry)

        return {
            "action": None,
            "confidence": 0.0,
            "reason": "VLM enabled but no model loaded yet",
            "source": "vlm_stub",
        }

    def _mock_semantic_demo(self, telemetry: dict) -> dict:
        """
        Deterministic mock reasoning behavior.

        This simulates a visual sign/puzzle that appears during the mock run.
        The fast perception may still say drive_forward, but the mock VLM can
        suggest a semantic navigation action such as turn_left.

        Default behavior:
          - steps 10 to 19: suggest turn_left with high confidence
          - otherwise: no semantic action
        """

        step = telemetry.get("step", -1)

        if 10 <= step < 20:
            return {
                "action": "turn_left",
                "confidence": 0.92,
                "reason": "Mock semantic sign indicates turn left.",
                "source": "mock_vlm",
            }

        return {
            "action": None,
            "confidence": 0.0,
            "reason": "No mock semantic cue detected.",
            "source": "mock_vlm",
        }