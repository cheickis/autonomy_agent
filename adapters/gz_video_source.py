# adapters/gz_video_source.py
#
# Subscribe to a Gazebo (gz-sim / Harmonic) camera Image topic over gz-transport
# and expose the latest frame as a BGR uint8 numpy array. No GStreamer, no
# OpenCV VideoCapture: this reads the gz Image message directly, which sidesteps
# the fact that the pip OpenCV wheel is built without GStreamer.
#
# REQUIRES the gz Python bindings (apt: python3-gz-transport13 + python3-gz-msgs10
# on Harmonic). Those are system packages, so the process that imports this must
# be able to see them. If `uv run python -c "import gz.transport13"` fails, run
# the agent so it can see system site-packages, or use the out-of-process bridge.
#
# Standalone smoke test (prints frame shape + mean brightness):
#   uv run python -m adapters.gz_video_source \
#     /world/iris_warehouse/model/iris_with_gimbal/model/gimbal/link/pitch_link/sensor/camera/image

from __future__ import annotations

import importlib
import os
import threading
import time
from typing import Optional

import numpy as np


class GzVideoSource:
    def __init__(self, topic: str):
        self.topic = topic
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._count = 0

        self._node, self._Image, self._fmt = self._load_bindings()
        ok = self._node.subscribe(self._Image, self.topic, self._on_image)
        if not ok:
            raise RuntimeError(
                f"gz subscribe returned False for {self.topic!r}. "
                f"Confirm the topic with `gz topic -l | grep image`."
            )

    @staticmethod
    def _load_bindings():
        # The gz message _pb2 files are generated against an older protobuf.
        # Force the pure-Python parser so a newer protobuf does not throw
        # "Descriptors cannot be created directly". Must be set BEFORE the gz
        # messages (which import protobuf) are imported below.
        os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

        # (transport, msgs) candidates, newest first. Harmonic = 13 / 10.
        candidates = [
            ("gz.transport13", "gz.msgs10"),
            ("gz.transport14", "gz.msgs11"),
            ("gz.transport12", "gz.msgs9"),
        ]
        errors = []
        for tmod, mmod in candidates:
            try:
                transport = importlib.import_module(tmod)
                image_pb2 = importlib.import_module(f"{mmod}.image_pb2")
                try:
                    pf = importlib.import_module(f"{mmod}.pixel_format_type_pb2")
                except Exception:
                    pf = None
                return transport.Node(), image_pb2.Image, pf
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{tmod}/{mmod}: {exc!r}")
        raise ImportError(
            "gz-transport Python bindings not found. On Harmonic install "
            "`python3-gz-transport13 python3-gz-msgs10`. Tried:\n  "
            + "\n  ".join(errors)
        )

    def _on_image(self, msg) -> None:
        frame = self._decode(msg)
        if frame is not None:
            with self._lock:
                self._frame = frame
                self._count += 1

    @staticmethod
    def _decode(msg) -> Optional[np.ndarray]:
        h, w = int(msg.height), int(msg.width)
        if h <= 0 or w <= 0 or not msg.data:
            return None
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        # Derive channel count from the row step when present, else from size.
        step = int(getattr(msg, "step", 0) or 0)
        chans = (step // w) if step else (raw.size // (h * w) if h * w else 0)
        if chans not in (1, 3, 4):
            chans = raw.size // (h * w) if h * w else 0
        if chans <= 0:
            return None
        try:
            img = raw[: h * w * chans].reshape(h, w, chans)
        except ValueError:
            return None

        if chans == 1:
            gray = img[:, :, 0]
            return np.stack([gray, gray, gray], axis=-1).copy()

        rgb = img[:, :, :3]
        # gz camera sensors publish RGB by default; our perception expects BGR.
        # If the pixel format explicitly says BGR, keep order; else reverse.
        fmt = int(getattr(msg, "pixel_format_type", 0) or 0)
        bgr_formats = {5, 8, 9, 10}  # BGRA_INT8, BGR_INT8/16/32 in gz.msgs
        if fmt in bgr_formats:
            return rgb.copy()
        return rgb[:, :, ::-1].copy()

    def latest(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def frame_count(self) -> int:
        with self._lock:
            return self._count

    def close(self) -> None:
        # gz Node cleans up its subscriptions on GC; drop the reference.
        self._node = None


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("usage: python -m adapters.gz_video_source <gz_image_topic>")
        raise SystemExit(2)

    src = GzVideoSource(topic=sys.argv[1])
    print(f"[gz] subscribed to {sys.argv[1]}; waiting for frames...")
    for _ in range(50):  # up to ~5 s
        time.sleep(0.1)
        f = src.latest()
        if f is not None:
            print(f"[gz] frame {src.frame_count()}: shape={f.shape} "
                  f"dtype={f.dtype} mean_brightness={float(f.mean()):.1f}")
            break
    else:
        print("[gz] NO FRAMES received in 5 s. Is the world running and the "
              "topic correct? Check `gz topic -l | grep image`.")
    src.close()