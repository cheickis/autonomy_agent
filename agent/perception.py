import numpy as np


def analyze_frame(frame: np.ndarray) -> dict:
    """
    Simple perception layer.

    Later this will use OpenCV / VLM.
    For now, it detects mock scenarios from pixel patterns.
    """

    red_mean = frame[:, :, 2].mean()
    green_mean = frame[:, :, 1].mean()
    white_block_mean = frame[180:300, 260:380, :].mean()

    left_red = frame[:, :320, 2].mean()
    right_red = frame[:, 320:, 2].mean()

    if red_mean > 200:
        cue = "stop"
        confidence = 0.95
    elif white_block_mean > 200:
        cue = "obstacle"
        confidence = 0.90
    elif left_red > 100 and right_red < 50:
        cue = "left"
        confidence = 0.85
    elif right_red > 100 and left_red < 50:
        cue = "right"
        confidence = 0.85
    elif green_mean > 80:
        cue = "go"
        confidence = 0.80
    else:
        cue = "unknown"
        confidence = 0.30

    return {
        "cue": cue,
        "confidence": confidence,
    }