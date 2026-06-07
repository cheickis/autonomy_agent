# tests/test_frame_utils.py

from __future__ import annotations

import cv2
import numpy as np

from agent.frame_utils import blank_frame, normalize_frame


def test_blank_frame_shape_and_dtype():
    frame = blank_frame(width=320, height=240)

    assert frame.shape == (240, 320, 3)
    assert frame.dtype == np.uint8


def test_normalize_none_returns_blank_frame():
    frame = normalize_frame(None, width=320, height=240)

    assert frame.shape == (240, 320, 3)
    assert frame.dtype == np.uint8


def test_normalize_grayscale_frame():
    gray = np.zeros((100, 200), dtype=np.uint8)

    frame = normalize_frame(gray, width=320, height=240)

    assert frame.shape == (240, 320, 3)
    assert frame.dtype == np.uint8


def test_normalize_rgba_frame():
    rgba = np.zeros((100, 200, 4), dtype=np.uint8)

    frame = normalize_frame(
        rgba,
        width=320,
        height=240,
        assume_rgb=True,
    )

    assert frame.shape == (240, 320, 3)
    assert frame.dtype == np.uint8


def test_normalize_float_frame_0_to_1():
    float_frame = np.ones((100, 200, 3), dtype=np.float32) * 0.5

    frame = normalize_frame(float_frame, width=320, height=240)

    assert frame.shape == (240, 320, 3)
    assert frame.dtype == np.uint8
    assert frame.max() in {127, 128}


def test_normalize_encoded_jpeg_bytes():
    source = np.zeros((100, 200, 3), dtype=np.uint8)

    success, encoded = cv2.imencode(".jpg", source)

    assert success is True

    frame = normalize_frame(
        encoded.tobytes(),
        width=320,
        height=240,
    )

    assert frame.shape == (240, 320, 3)
    assert frame.dtype == np.uint8