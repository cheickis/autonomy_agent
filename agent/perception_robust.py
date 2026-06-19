# agent/perception_robust.py
#
# A renderer-robust fast-loop color cue, built to address the documented
# weakness of CVPerception: "thresholds tuned on one sim do not transfer to a
# different renderer." On the judge's FRESH renderer, fixed HSV cutoffs
# (S>=80, V>=60, ...) often match nothing, so every frame falls to the VLM and
# the agent spends the mission holding safe_slow.
#
# This backend keys on RELATIVE saturation instead of absolute cutoffs:
#   1. Find the "colorful" pixels (saturation above an adaptive, per-frame
#      threshold; value not near-black/near-white).
#   2. Take the dominant hue of those pixels (histogram peak).
#   3. Snap that hue to the nearest cue-color center.
# Because the saturation bar floats with each frame, it degrades gracefully
# across renderers, exposure, and white balance.
#
# It is a SEPARATE, opt-in module: it does not touch agent/perception.py.
# To use it, add ONE branch to the Perception factory in agent/perception.py:
#
#     from agent.perception_robust import RobustCVPerception
#     ...
#     elif str(backend).lower() == "cv_robust":
#         self.backend = RobustCVPerception(self.config)
#
# then set `perception.backend: cv_robust` in your event config. Same result
# dict shape as the other backends, so the rest of the pipeline is unchanged.

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


# Hue centers (OpenCV hue is 0-179). Red wraps, so it has two centers.
_HUE_CENTERS: dict[str, tuple[int, ...]] = {
    "red": (0, 179),
    "yellow": (30,),
    "green": (60,),
    "blue": (120,),
}


class RobustCVPerception:
    """Fast-loop perception with an adaptive (renderer-robust) color cue."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        perception_config = self.config.get("perception", {}) or {}
        cv_config = perception_config.get("cv", {}) or {}
        robust_config = perception_config.get("robust", {}) or {}

        # Geometry / obstacle reuse the same knobs as CVPerception.
        self.obstacle_brightness = float(cv_config.get("obstacle_brightness", 50.0))
        self.obstacle_distance_m = float(cv_config.get("obstacle_distance_m", 8.0))

        self.color_to_cue: dict[str, str] = dict(
            cv_config.get(
                "color_to_cue",
                {"red": "stop", "green": "go", "blue": "left", "yellow": "right"},
            )
        )

        # Adaptive color knobs.
        # A pixel is "colorful" if its saturation exceeds the larger of an
        # absolute floor and a per-frame percentile of saturation.
        self.sat_floor = int(robust_config.get("sat_floor", 60))
        self.sat_percentile = float(robust_config.get("sat_percentile", 85.0))
        self.value_min = int(robust_config.get("value_min", 40))
        self.value_max = int(robust_config.get("value_max", 250))
        # Need at least this fraction of the frame to be colorful to call a cue;
        # otherwise -> unknown -> trips the VLM gate.
        self.min_colorful_fraction = float(robust_config.get("min_colorful_fraction", 0.01))
        self.hue_tolerance = int(robust_config.get("hue_tolerance", 18))

        self._prev_gray: np.ndarray | None = None

    def analyze(
        self,
        frame: Any,
        telemetry: dict[str, Any] | None = None,
        depth: Any = None,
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

        motion = 0.0
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            motion = float(np.mean(cv2.absdiff(gray, self._prev_gray))) / 255.0
        self._prev_gray = gray

        # Obstacle first (safety), depth preferred.
        is_obstacle, obstacle_confidence = self._depth_obstacle(depth)
        if not is_obstacle and depth is None:
            is_obstacle, obstacle_confidence = self._brightness_obstacle(gray, motion)
        if is_obstacle:
            return self._result("obstacle", obstacle_confidence, scenario)

        cue, confidence = self._adaptive_color_cue(frame)
        if cue is not None:
            return self._result(cue, confidence, scenario)

        return self._result("unknown", 0.3, scenario)

    # ---- adaptive color ----------------------------------------------------

    def _adaptive_color_cue(self, frame: np.ndarray) -> tuple[str | None, float]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]

        # Per-frame saturation bar: the brighter-colored a renderer is, the
        # higher this floats; the duller it is, the lower it drops.
        adaptive_sat = max(self.sat_floor, float(np.percentile(s, self.sat_percentile)))

        colorful = (s >= adaptive_sat) & (v >= self.value_min) & (v <= self.value_max)
        colorful_fraction = float(np.count_nonzero(colorful)) / float(colorful.size)
        if colorful_fraction < self.min_colorful_fraction:
            return None, 0.0

        # Dominant hue among the colorful pixels.
        hue_values = h[colorful]
        hist = np.bincount(hue_values.astype(np.int64), minlength=180)
        dominant_hue = int(np.argmax(hist))

        color = self._nearest_color(dominant_hue)
        if color is None:
            return None, 0.0

        cue = self.color_to_cue.get(color)
        if cue is None:
            return None, 0.0

        # Confidence grows with how much of the frame is this color and how
        # peaked the hue is (a sharp peak is a real marker, not noise).
        peak_share = float(hist[dominant_hue]) / float(max(1, hue_values.size))
        confidence = float(min(0.92, 0.5 + colorful_fraction * 4.0 + peak_share * 0.2))
        return cue, confidence

    def _nearest_color(self, hue: int) -> str | None:
        best_color: str | None = None
        best_dist = 999
        for color, centers in _HUE_CENTERS.items():
            for center in centers:
                # Circular hue distance (0 and 179 are adjacent).
                dist = min(abs(hue - center), 180 - abs(hue - center))
                if dist < best_dist:
                    best_dist = dist
                    best_color = color
        if best_dist <= self.hue_tolerance:
            return best_color
        return None

    # ---- obstacle (same heuristics as CVPerception) ------------------------

    def _depth_obstacle(self, depth: Any) -> tuple[bool, float]:
        if not isinstance(depth, np.ndarray) or depth.size == 0:
            return False, 0.0
        height, width = depth.shape[:2]
        roi = depth[int(height * 0.4):, int(width * 0.30):int(width * 0.70)]
        if roi.size == 0:
            return False, 0.0
        valid = roi[roi > 0.1]
        if valid.size == 0:
            return False, 0.0
        nearest = float(np.percentile(valid, 5))
        if nearest < self.obstacle_distance_m:
            closeness = (self.obstacle_distance_m - nearest) / self.obstacle_distance_m
            confidence = float(min(0.98, 0.7 + 0.28 * max(0.0, closeness)))
            return True, confidence
        return False, 0.0

    def _brightness_obstacle(self, gray: np.ndarray, motion: float) -> tuple[bool, float]:
        height, width = gray.shape
        roi = gray[int(height * 0.5):, int(width * 0.25):int(width * 0.75)]
        roi_brightness = float(np.mean(roi)) if roi.size else 255.0
        if roi_brightness < self.obstacle_brightness:
            return True, float(min(0.95, 0.6 + motion))
        return False, 0.0

    def _result(self, cue: str, confidence: float, scenario: Any) -> dict[str, Any]:
        return {
            "cue": cue,
            "confidence": float(confidence),
            "scenario": scenario,
            "backend": "cv_robust",
        }
