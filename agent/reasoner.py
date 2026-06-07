from typing import Any


class VLMReasoner:
    def analyze(self, frame: Any, telemetry: dict | None = None) -> dict:
        return {
            "action": None,
            "confidence": 0.0,
            "reason": "VLM not enabled",
            "source": "vlm_stub",
        }