# tests/test_inspect_green_hsv.py
#
# Tests for the green HSV diagnostic. Pure numpy, no frames on disk needed: we
# synthesise frames with known green content. They pin the two things the tool
# exists to tell apart, plus the HSV conversion itself:
#   - a pure-green pixel converts to the expected OpenCV HSV,
#   - a small green marker is detected by hue but correctly reported as a
#     COVERAGE miss against a high min_blob_fraction (the suspected real bug),
#   - a frame with no green is a HUE miss,
#   - a mostly-green frame fires.

from __future__ import annotations

import importlib.util
import os

import numpy as np

# Load the tool by path (it lives under tools/, not an importable package).
_HERE = os.path.dirname(__file__)
_TOOL = os.path.join(_HERE, "..", "tools", "inspect_green_hsv.py")
_spec = importlib.util.spec_from_file_location("inspect_green_hsv", _TOOL)
hsv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hsv)


def _green_marker_frame(h=480, w=640, frac=0.09):
    """Gray frame with a centered green square covering ~frac of the area."""
    frame = np.full((h, w, 3), 90, dtype=np.uint8)  # mid gray
    side = int((h * w * frac) ** 0.5)
    y0, x0 = (h - side) // 2, (w - side) // 2
    frame[y0:y0 + side, x0:x0 + side] = (0, 255, 0)  # BGR green
    return frame


def test_pure_green_pixel_hsv():
    px = np.array([[[0, 255, 0]]], dtype=np.uint8)  # BGR green
    out = hsv.bgr_to_hsv_opencv(px)[0, 0]
    assert abs(out[0] - 60) < 1.0     # hue ~60 in OpenCV 0..179
    assert abs(out[1] - 255) < 1.0    # fully saturated
    assert abs(out[2] - 255) < 1.0    # full value


def test_pure_red_pixel_hsv():
    px = np.array([[[0, 0, 255]]], dtype=np.uint8)  # BGR red
    out = hsv.bgr_to_hsv_opencv(px)[0, 0]
    assert out[0] < 1.0 or out[0] > 179.0  # hue ~0


def test_small_marker_is_coverage_miss_not_hue_miss():
    frame = _green_marker_frame(frac=0.09)
    rep = hsv.analyze_frame(frame, min_blob_fraction=0.6)
    assert rep["green_pixels"] > 0            # hue IS found
    assert not rep["would_fire"]              # but below 0.6
    assert 0.05 < rep["green_fraction"] < 0.15
    assert "COVERAGE MISS" in hsv.diagnosis(rep)


def test_same_marker_fires_with_realistic_threshold():
    frame = _green_marker_frame(frac=0.09)
    rep = hsv.analyze_frame(frame, min_blob_fraction=0.05)
    assert rep["would_fire"]
    assert "FIRES" in hsv.diagnosis(rep)


def test_no_green_is_hue_miss():
    frame = np.full((64, 64, 3), 90, dtype=np.uint8)  # flat gray, no green
    rep = hsv.analyze_frame(frame, min_blob_fraction=0.6)
    assert rep["green_pixels"] == 0
    assert not rep["would_fire"]
    assert "HUE MISS" in hsv.diagnosis(rep)


def test_mostly_green_fires():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[..., 1] = 255  # all green
    rep = hsv.analyze_frame(frame, min_blob_fraction=0.6)
    assert rep["would_fire"]
    assert rep["green_fraction"] > 0.9
