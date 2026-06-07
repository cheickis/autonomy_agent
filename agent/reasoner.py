from typing import Any


class VLMReasoner:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled

    def analyze(self, frame: Any, telemetry: dict | None = None) -> dict:
        if not self.enabled:
            return {
                "action": None,
                "confidence": 0.0,
                "reason": "VLM disabled",
                "source": "vlm_stub",
            }

        return {
            "action": None,
            "confidence": 0.0,
            "reason": "VLM enabled but no model loaded yet",
            "source": "vlm_stub",
        }