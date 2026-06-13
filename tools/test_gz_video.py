# tools/test_gz_video.py
#
# 15-MINUTE GO/NO-GO for the gz-transport video source. Run this on a machine
# with a camera-equipped Gazebo world up (e.g. iris_with_gimbal) BEFORE
# trusting adapters/gz_video_source.py in an agent run.
#
#   1. Find the topic:   gz topic -l | grep -i image
#   2. Run with SYSTEM python (the gz bindings are apt packages built for the
#      distro python, NOT visible inside the uv venv):
#         python3.10 tools/test_gz_video.py --topic /camera
#
# Saves frames as .ppm (pure numpy, zero image-library dependencies, so a
# broken or custom system OpenCV cannot block validation). Ubuntu's default
# image viewer opens ppm files.
#
# PASS = "frames received" climbing and 3 saved frames that look like the sim.
# FAIL = zero frames (wrong topic, wrong gz bindings, or no camera in world)
#        or saved frames with wrong colors (pixel-format mapping needs a fix:
#        paste the printed format number).

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def save_ppm(frame_bgr, path) -> None:
    """Write a BGR uint8 frame as a binary PPM (P6). No image libs needed."""
    rgb = frame_bgr[:, :, ::-1]  # BGR -> RGB for PPM
    h, w = rgb.shape[:2]
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(rgb.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the gz video source.")
    parser.add_argument("--topic", default="/camera")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--out-dir", default="logs/gz_video_test")
    args = parser.parse_args()

    from adapters.gz_video_source import GzVideoSource

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source = GzVideoSource(topic=args.topic)
    print(f"listening on {args.topic} for {args.seconds}s...")

    saved = 0
    deadline = time.time() + args.seconds
    next_save = time.time() + 1.0

    while time.time() < deadline:
        time.sleep(0.2)
        n = source.frames_received
        print(f"\r  frames received: {n}", end="", flush=True)
        if time.time() >= next_save and saved < 3:
            frame = source.latest()
            if frame is not None:
                path = out_dir / f"gz_frame_{saved}.ppm"
                save_ppm(frame, path)
                print(f"\n  saved {path} shape={frame.shape}")
                saved += 1
                next_save = time.time() + 2.0

    print()
    total = source.frames_received
    source.close()

    print("==== RESULT ====")
    print(f"frames received: {total}   frames saved: {saved}")
    if total == 0:
        print("FAIL: no frames. Check `gz topic -l`, the gz python bindings")
        print("(python3-gz-transport13 + python3-gz-msgs10 on Harmonic), and")
        print("that the world actually has a camera.")
        raise SystemExit(1)
    print(f"PASS (plumbing). Now OPEN {out_dir}/gz_frame_*.ppm and check the")
    print("colors look right; wrong colors = pixel-format mapping fix needed.")


if __name__ == "__main__":
    main()