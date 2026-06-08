# agent/perception.py

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


# Confidence per cue for the telemetry-driven mock backend.
MOCK_CONFIDENCE_BY_CUE: dict[str, float] = {
    "go": 0.90,
    "left": 0.85,
    "right": 0.85,
    "obstacle": 0.95,
    "stop": 0.98,
    "sign": 0.55,
    "puzzle": 0.50,
    "unknown": 0.30,
}


class MockPerception:
    """
    Telemetry-driven perception used to test the full autonomy loop without a
    real vision model. The cue is read from telemetry (the mock writes the
    "answer" there). This is for development only; it cannot work on a real sim
    that does not hand you the answer in telemetry.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}

    def analyze(
        self,
        frame: Any,
        telemetry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        telemetry = telemetry or {}

        cue = telemetry.get("cue", "unknown")
        scenario = telemetry.get("scenario", "unknown")
        confidence = MOCK_CONFIDENCE_BY_CUE.get(cue, 0.30)

        return {
            "cue": cue,
            "confidence": confidence,
            "scenario": scenario,
            "backend": "mock",
        }


class CVPerception:
    """
    Baseline computer-vision perception for REAL frames (CARLA or hackathon sim).

    Intentionally simple and tunable. This is a working starting point so you
    can validate the full real-frame pipeline end to end before event day, not a
    final model. Expect to replace or extend the heuristics once you see
    CHALLENGE.md and the actual visual vocabulary.

    Input: a normalized BGR uint8 frame (see agent/frame_utils.normalize_frame).
    Output: {cue, confidence, scenario, backend}.

    Design intent: when the heuristics cannot confidently classify a frame, it
    returns cue="unknown" with low confidence. That deliberately trips the gated
    VLM reasoner: "I cannot tell, ask the reasoner."
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        perception_config = self.config.get("perception", {}) or {}
        cv_config = perception_config.get("cv", {}) or {}

        self.min_blob_fraction = float(cv_config.get("min_blob_fraction", 0.02))
        self.obstacle_brightness = float(cv_config.get("obstacle_brightness", 50.0))
        self.color_to_cue: dict[str, str] = dict(
            cv_config.get(
                "color_to_cue",
                {
                    "red": "stop",
                    "green": "go",
                    "blue": "left",
                    "yellow": "right",
                },
            )
        )

        self._prev_gray: np.ndarray | None = None

    def analyze(
        self,
        frame: Any,
        telemetry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        telemetry = telemetry or {}
        scenario = telemetry.get("scenario", "unknown")

        if not isinstance(frame, np.ndarray) or frame.size == 0:
            return self._result("unknown", 0.2, scenario)

        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Frame-differencing as a cheap "something changed" signal.
        motion = 0.0
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            motion = float(np.mean(cv2.absdiff(gray, self._prev_gray))) / 255.0
        self._prev_gray = gray

        # Obstacle heuristic: a dark region filling the lower-center of the view.
        height, width = gray.shape
        roi = gray[int(height * 0.5):, int(width * 0.25):int(width * 0.75)]
        roi_brightness = float(np.mean(roi)) if roi.size else 255.0

        if roi_brightness < self.obstacle_brightness:
            confidence = float(min(0.95, 0.6 + motion))
            return self._result("obstacle", confidence, scenario)

        # Color-blob detection: largest strong color blob maps to a cue.
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        best_cue: str | None = None
        best_fraction = 0.0

        for color, cue in self.color_to_cue.items():
            mask = self._color_mask(hsv, color)
            if mask is None:
                continue
            fraction = float(np.count_nonzero(mask)) / float(mask.size)
            if fraction > best_fraction:
                best_fraction = fraction
                best_cue = cue

        if best_cue is not None and best_fraction >= self.min_blob_fraction:
            confidence = float(min(0.95, 0.5 + best_fraction * 5.0))
            return self._result(best_cue, confidence, scenario)

        # Nothing confident -> low-confidence unknown -> trips the VLM gate.
        return self._result("unknown", 0.3, scenario)

    def _result(
        self,
        cue: str,
        confidence: float,
        scenario: Any,
    ) -> dict[str, Any]:
        return {
            "cue": cue,
            "confidence": float(confidence),
            "scenario": scenario,
            "backend": "cv",
        }

    @staticmethod
    def _color_mask(hsv: np.ndarray, color: str) -> np.ndarray | None:
        color = color.lower()

        if color == "red":
            lower1 = np.array([0, 100, 80])
            upper1 = np.array([10, 255, 255])
            lower2 = np.array([170, 100, 80])
            upper2 = np.array([180, 255, 255])
            return cv2.bitwise_or(
                cv2.inRange(hsv, lower1, upper1),
                cv2.inRange(hsv, lower2, upper2),
            )

        if color == "green":
            return cv2.inRange(hsv, np.array([40, 80, 60]), np.array([85, 255, 255]))

        if color == "blue":
            return cv2.inRange(hsv, np.array([95, 80, 60]), np.array([130, 255, 255]))

        if color == "yellow":
            return cv2.inRange(hsv, np.array([20, 100, 100]), np.array([35, 255, 255]))

        return None


class Perception:
    """
    Perception entry point. Selects a backend from config:

        perception:
          backend: mock   # telemetry-driven, development only
          backend: cv     # real CV on BGR frames (CARLA / hackathon)

    Hold a single instance across the run so the CV backend can keep
    frame-differencing state.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        backend = (self.config.get("perception", {}) or {}).get("backend", "mock")

        if str(backend).lower() == "cv":
            self.backend: Any = CVPerception(self.config)
        else:
            self.backend = MockPerception(self.config)

    def analyze(
        self,
        frame: Any,
        telemetry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.backend.analyze(frame=frame, telemetry=telemetry)


def analyze_frame(
    frame: Any,
    telemetry: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Backward-compatible stateless wrapper.

    Fine for the mock backend. For the CV backend prefer a persistent
    Perception(config) instance, since a fresh instance per call loses the
    frame-differencing history.
    """
    return Perception(config).analyze(frame=frame, telemetry=telemetry)
