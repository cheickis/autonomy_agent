# agent/perception.py

from __future__ import annotations

from typing import Any


def analyze_frame(
    frame: Any,
    telemetry: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Lightweight perception layer.

    In the mock adapter, the cue comes from telemetry so we can test the full
    autonomy loop before connecting a real vision model.

    Later, this function can be replaced or extended with:
        - classical CV
        - object detector
        - segmentation model
        - VLM-assisted interpretation
    """
    telemetry = telemetry or {}

    cue = telemetry.get("cue", "unknown")
    scenario = telemetry.get("scenario", "unknown")

    confidence_by_cue = {
        "go": 0.90,
        "left": 0.85,
        "right": 0.85,
        "obstacle": 0.95,
        "stop": 0.98,
        "sign": 0.55,
        "puzzle": 0.50,
        "unknown": 0.30,
    }

    confidence = confidence_by_cue.get(cue, 0.30)

    return {
        "cue": cue,
        "confidence": confidence,
        "scenario": scenario,
    }