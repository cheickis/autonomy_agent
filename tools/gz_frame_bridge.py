# tools/gz_frame_bridge.py
#
# Bridge a Gazebo camera Image topic into shared memory so the uv-venv agent
# can read real frames WITHOUT the gz bindings (which are system-only) or a
# GStreamer-enabled OpenCV. Run this with SYSTEM python3, from the repo root:
#
#   python3 -m tools.gz_frame_bridge \
#     /world/iris_warehouse/model/iris_with_gimbal/model/gimbal/link/pitch_link/sensor/camera/image
#
# It subscribes to the topic and writes each new BGR frame to a .npy at
# out_path (default /dev/shm/gz_frame.npy) atomically, so a reader never sees a
# half-written file. The agent's mavlink_copter adapter reads it via
# video_source: shm. Leave this running in its own terminal next to SITL.

from __future__ import annotations

import os
import sys
import tempfile
import time

import numpy as np

# Reuse the subscriber + decode. This import needs the gz bindings, which is
# exactly why the bridge runs under system python3, not inside the uv venv.
from adapters.gz_video_source import GzVideoSource


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python3 -m tools.gz_frame_bridge <gz_image_topic> [out_path]")
        raise SystemExit(2)

    topic = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/dev/shm/gz_frame.npy"
    out_dir = os.path.dirname(out_path) or "."

    src = GzVideoSource(topic=topic)
    print(f"[bridge] {topic} -> {out_path}; waiting for frames...")

    last_written = -1
    try:
        while True:
            time.sleep(0.05)  # ~20 Hz poll
            frame = src.latest()
            if frame is None:
                continue
            n = src.frame_count()
            if n == last_written:
                continue
            last_written = n

            fd, tmp = tempfile.mkstemp(dir=out_dir, suffix=".npy")
            try:
                with os.fdopen(fd, "wb") as fh:
                    np.save(fh, frame)
                os.replace(tmp, out_path)  # atomic on the same filesystem
            except Exception as exc:  # noqa: BLE001
                print(f"[bridge] write failed: {exc!r}")
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

            if n % 30 == 0:
                print(f"[bridge] frame {n}: shape={frame.shape} "
                      f"mean_brightness={float(frame.mean()):.1f}")
    except KeyboardInterrupt:
        print("\n[bridge] stopping")
    finally:
        src.close()


if __name__ == "__main__":
    main()
