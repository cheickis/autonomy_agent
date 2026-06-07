# agent/reasoner.py

from __future__ import annotations

from typing import Any


class VLMReasoner:
    """
    Vision-language model reasoning interface.

    For now, this is a stub. It does not call a real VLM yet.

    The purpose is to test the architecture:
        - gated calls
        - background worker
        - reasoning state
        - arbitration
        - stale reasoning expiry
    """

    def __init__(
        self,
        enabled: bool = False,
        config: dict[str, Any] | None = None,
    ):
        self.enabled = enabled
        self.config = config or {}

    def analyze(
        self,
        frame: Any,
        telemetry: dict[str, Any] | None = None,
        perception: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.enabled:
            return self._no_action("reasoning_disabled")

        telemetry = telemetry or {}
        perception = perception or {}

        reasoning_config = self.config.get("reasoning", {}) or {}
        mock_semantic_demo = bool(
            reasoning_config.get("mock_semantic_demo", False)
        )

        if mock_semantic_demo:
            return self._mock_semantic_reasoning(
                telemetry=telemetry,
                perception=perception,
            )

        return self._no_action("no_real_vlm_configured")

    def _mock_semantic_reasoning(
        self,
        telemetry: dict[str, Any],
        perception: dict[str, Any],
    ) -> dict[str, Any]:
        scenario = telemetry.get("scenario", "unknown")
        step = telemetry.get("step", -1)

        if scenario == "sign_left":
            return {
                "available": True,
                "action": "turn_left",
                "confidence": 0.92,
                "reason": "Mock semantic sign indicates turn left.",
                "source": "mock_vlm",
                "frame_id": step,
            }

        if scenario == "sign_right":
            return {
                "available": True,
                "action": "turn_right",
                "confidence": 0.92,
                "reason": "Mock semantic sign indicates turn right.",
                "source": "mock_vlm",
                "frame_id": step,
            }

        if scenario == "puzzle":
            return {
                "available": True,
                "action": "turn_left",
                "confidence": 0.88,
                "reason": "Mock puzzle solution selects the left path.",
                "source": "mock_vlm",
                "frame_id": step,
            }

        return self._no_action("mock_semantic_no_action")

    def _no_action(self, reason: str) -> dict[str, Any]:
        return {
            "available": False,
            "action": None,
            "confidence": 0.0,
            "reason": reason,
            "source": "vlm_stub",
        }