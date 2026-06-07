# agent/frame_utils.py

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


DEFAULT_FRAME_WIDTH = 640
DEFAULT_FRAME_HEIGHT = 480


def blank_frame(
    width: int = DEFAULT_FRAME_WIDTH,
    height: int = DEFAULT_FRAME_HEIGHT,
) -> np.ndarray:
    """
    Create a safe black fallback frame.

    Output:
        numpy.ndarray, shape (height, width, 3), dtype uint8
    """
    return np.zeros((height, width, 3), dtype=np.uint8)


def decode_image_bytes(image_bytes: bytes) -> np.ndarray | None:
    """
    Decode compressed image bytes into a BGR image using OpenCV.

    Supports common encoded formats:
        jpg
        jpeg
        png
        bmp
    """
    if not image_bytes:
        return None

    buffer = np.frombuffer(image_bytes, dtype=np.uint8)

    if buffer.size == 0:
        return None

    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    if frame is None:
        return None

    return frame


def normalize_frame(
    frame: Any,
    width: int = DEFAULT_FRAME_WIDTH,
    height: int = DEFAULT_FRAME_HEIGHT,
    assume_rgb: bool = False,
) -> np.ndarray:
    """
    Normalize a simulator/camera frame into a safe OpenCV-style BGR frame.

    Output contract:
        numpy.ndarray
        shape: (height, width, 3)
        dtype: uint8

    Accepted inputs:
        - None
        - numpy ndarray, HxW
        - numpy ndarray, HxWx1
        - numpy ndarray, HxWx3
        - numpy ndarray, HxWx4
        - encoded image bytes

    Notes:
        - OpenCV uses BGR by default.
        - If assume_rgb=True, 3-channel input is converted RGB -> BGR.
    """
    if frame is None:
        return blank_frame(width=width, height=height)

    if isinstance(frame, bytes):
        decoded = decode_image_bytes(frame)

        if decoded is None:
            return blank_frame(width=width, height=height)

        frame = decoded

    if not isinstance(frame, np.ndarray):
        return blank_frame(width=width, height=height)

    if frame.size == 0:
        return blank_frame(width=width, height=height)

    normalized = frame

    if normalized.dtype != np.uint8:
        normalized = convert_to_uint8(normalized)

    if normalized.ndim == 2:
        normalized = cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)

    elif normalized.ndim == 3:
        channels = normalized.shape[2]

        if channels == 1:
            normalized = cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)

        elif channels == 3:
            if assume_rgb:
                normalized = cv2.cvtColor(normalized, cv2.COLOR_RGB2BGR)

        elif channels == 4:
            if assume_rgb:
                normalized = cv2.cvtColor(normalized, cv2.COLOR_RGBA2BGR)
            else:
                normalized = cv2.cvtColor(normalized, cv2.COLOR_BGRA2BGR)

        else:
            return blank_frame(width=width, height=height)

    else:
        return blank_frame(width=width, height=height)

    if normalized.shape[0] != height or normalized.shape[1] != width:
        normalized = cv2.resize(
            normalized,
            (width, height),
            interpolation=cv2.INTER_AREA,
        )

    return np.ascontiguousarray(normalized, dtype=np.uint8)


def convert_to_uint8(frame: np.ndarray) -> np.ndarray:
    """
    Convert non-uint8 images into uint8 safely.

    Handles:
        - float images in 0.0 to 1.0
        - float images in 0.0 to 255.0
        - integer images outside uint8
    """
    if np.issubdtype(frame.dtype, np.floating):
        finite_frame = np.nan_to_num(
            frame,
            nan=0.0,
            posinf=255.0,
            neginf=0.0,
        )

        max_value = float(np.max(finite_frame)) if finite_frame.size else 0.0

        if max_value <= 1.0:
            finite_frame = finite_frame * 255.0

        return np.clip(finite_frame, 0.0, 255.0).astype(np.uint8)

    return np.clip(frame, 0, 255).astype(np.uint8)