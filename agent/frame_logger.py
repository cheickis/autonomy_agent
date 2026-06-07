from pathlib import Path
from typing import Any

import cv2
import numpy as np


class FrameLogger:
    def __init__(self, frame_dir: str = "logs/frames"):
        self.frame_dir = Path(frame_dir)
        self.frame_dir.mkdir(parents=True, exist_ok=True)

    def save_frame(self, frame: Any, step: int | None = None) -> str | None:
        if frame is None:
            return None

        if not isinstance(frame, np.ndarray):
            return None

        frame_id = step if step is not None else 0
        frame_path = self.frame_dir / f"frame_{frame_id:06d}.jpg"

        success = cv2.imwrite(str(frame_path), frame)

        if not success:
            return None

        return str(frame_path)