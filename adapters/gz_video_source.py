# adapters/gz_video_source.py
#
# Gazebo (gz-transport) camera source for the mavlink adapter.
#
# STATUS: UNTESTED AGAINST A LIVE GAZEBO. Written for the Pattern-B-with-
# camera gap (the Calgary stack has no camera; if Toronto adds one, e.g.
# iris_with_gimbal, frames arrive on a gz-transport topic, not MAVLink).
# Validate with tools/test_gz_video.py before trusting it: that script is
# the 15-minute go/no-go test for the team drill.
#
# Requires the Gazebo python bindings on the system (NOT pip):
#   Harmonic:  sudo apt install python3-gz-transport13 python3-gz-msgs10
#   Garden:    sudo apt install python3-gz-transport12 python3-gz-msgs9
#
# Find the topic on a running sim:  gz topic -l | grep -i image
# Typical:  /camera  or  /world/<world>/model/<model>/link/.../image

from __future__ import annotations

import threading
from typing import Any

import numpy as np


def _import_gz():
    """Try the known gz binding generations. Returns (transport, image_pb2)."""
    errors = []
    for t_name, m_name in (
        ("gz.transport13", "gz.msgs10"),   # Harmonic
        ("gz.transport12", "gz.msgs9"),    # Garden
        ("gz.transport11", "gz.msgs8"),    # Fortress
    ):
        try:
            transport = __import__(t_name, fromlist=["Node"])
            image_pb2 = __import__(
                f"{m_name}.image_pb2", fromlist=["Image"]
            )
            return transport, image_pb2
        except ImportError as exc:
            errors.append(f"{t_name}: {exc}")
    raise ImportError(
        "No gz-transport python bindings found. Install the apt package for "
        "your Gazebo version (e.g. python3-gz-transport13 python3-gz-msgs10 "
        "for Harmonic). Tried: " + "; ".join(errors)
    )


class GzVideoSource:
    """
    Subscribes to a gz-transport Image topic on a background callback and
    keeps the latest frame as BGR uint8 (the agent's frame contract).

    Usage:
        source = GzVideoSource(topic="/camera")
        frame = source.latest()        # np.ndarray BGR or None
        source.close()
    """

    def __init__(self, topic: str):
        transport, image_pb2 = _import_gz()
        self._Image = image_pb2.Image
        self.topic = topic

        self._lock = threading.Lock()
        self._latest: np.ndarray | None = None
        self._frames_received = 0

        self._node = transport.Node()
        ok = self._node.subscribe(self._Image, topic, self._on_image)
        if not ok:
            raise RuntimeError(
                f"gz subscribe failed for topic {topic!r}. "
                "Check `gz topic -l` for the real topic name."
            )
        print(f"[gz_video] subscribed to {topic}")

    # gz callback thread
    def _on_image(self, msg: Any) -> None:
        try:
            frame = self._decode(msg)
        except Exception as exc:
            # One bad frame must not kill the subscription.
            print(f"[gz_video] frame decode failed: {exc!r}")
            return
        if frame is None:
            return
        with self._lock:
            self._latest = frame
            self._frames_received += 1

    def _decode(self, msg: Any) -> np.ndarray | None:
        """gz Image -> BGR uint8. Handles the common pixel formats."""
        height = int(msg.height)
        width = int(msg.width)
        data = np.frombuffer(msg.data, dtype=np.uint8)

        # pixel_format_type values (gz.msgs PixelFormatType):
        #   3  RGB_INT8
        #   4  RGBA_INT8
        #   5  BGRA_INT8 (rare)
        #   6  BGR_INT8
        #   1  L_INT8 (grayscale)
        fmt = int(getattr(msg, "pixel_format_type", 3))

        if fmt == 3 and data.size == height * width * 3:
            rgb = data.reshape((height, width, 3))
            return np.ascontiguousarray(rgb[:, :, ::-1])     # RGB -> BGR
        if fmt == 6 and data.size == height * width * 3:
            return np.ascontiguousarray(data.reshape((height, width, 3)))
        if fmt == 4 and data.size == height * width * 4:
            rgba = data.reshape((height, width, 4))
            return np.ascontiguousarray(rgba[:, :, 2::-1])   # RGBA -> BGR
        if fmt == 5 and data.size == height * width * 4:
            bgra = data.reshape((height, width, 4))
            return np.ascontiguousarray(bgra[:, :, :3])
        if fmt == 1 and data.size == height * width:
            gray = data.reshape((height, width))
            return np.ascontiguousarray(np.stack([gray] * 3, axis=-1))

        print(
            f"[gz_video] unsupported pixel format {fmt} "
            f"(h={height} w={width} bytes={data.size}); frame dropped"
        )
        return None

    def latest(self) -> np.ndarray | None:
        with self._lock:
            if self._latest is None:
                return None
            return self._latest.copy()

    @property
    def frames_received(self) -> int:
        with self._lock:
            return self._frames_received

    def close(self) -> None:
        # gz-transport nodes clean up on GC; drop the reference explicitly.
        self._node = None
