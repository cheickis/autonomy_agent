#!/usr/bin/env python3
# tools/inspect_green_hsv.py
#
# Diagnose why the green_marker CV detector never fired. Pure numpy, NO cv2:
# the dev box has a /usr/local OpenCV build that shadows the apt one and breaks
# `import cv2`, so this tool, like the gz validator, depends only on numpy
# (plus an optional Pillow read for png/jpg). HSV is computed in OpenCV
# convention (H 0..179, S 0..255, V 0..255) so the numbers map directly onto
# the cv color bands in your config.
#
# It answers two separate questions, because a non-firing detector is almost
# always one or the other:
#   1. HUE: are the marker pixels even inside the green band you configured?
#   2. COVERAGE: do they cover enough of the frame to clear min_blob_fraction?
# A green marker fills a small slice of the frame, so a min_blob_fraction tuned
# to avoid warehouse-floor false fires (e.g. 0.6) can reject every real marker
# while the hue band is perfectly correct. This tool shows you which it is.
#
# USAGE:
#   python tools/inspect_green_hsv.py <frame.npy | frame.png | dir/> \
#       [--h-min 40 --h-max 80 --s-min 60 --v-min 60 --min-blob-fraction 0.6] \
#       [--save-mask out_dir]
#
# Frames are read as BGR (the convention gz_frame_bridge writes and the agent
# consumes). If yours are RGB, pass --rgb.

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import numpy as np


def bgr_to_hsv_opencv(bgr: np.ndarray) -> np.ndarray:
    """Vectorised BGR -> HSV in OpenCV ranges (H 0..179, S 0..255, V 0..255).

    Matches cv2.cvtColor(..., COLOR_BGR2HSV) closely enough for threshold work.
    Input is HxWx3 uint8 BGR; output is HxWx3 float32 in the ranges above.
    """
    arr = bgr.astype(np.float32) / 255.0
    b, g, r = arr[..., 0], arr[..., 1], arr[..., 2]

    v = np.max(arr, axis=-1)
    minc = np.min(arr, axis=-1)
    delta = v - minc

    s = np.where(v > 0, delta / np.where(v == 0, 1.0, v), 0.0)

    # Hue in degrees [0, 360), guarding the delta==0 (gray) case.
    safe = np.where(delta == 0, 1.0, delta)
    h = np.zeros_like(v)
    rmax = (v == r) & (delta != 0)
    gmax = (v == g) & (delta != 0) & ~rmax
    bmax = (v == b) & (delta != 0) & ~rmax & ~gmax
    h[rmax] = (((g - b)[rmax] / safe[rmax]) % 6.0) * 60.0
    h[gmax] = (((b - r)[gmax] / safe[gmax]) + 2.0) * 60.0
    h[bmax] = (((r - g)[bmax] / safe[bmax]) + 4.0) * 60.0

    hsv = np.empty(bgr.shape, dtype=np.float32)
    hsv[..., 0] = h / 2.0          # OpenCV packs hue into 0..179
    hsv[..., 1] = s * 255.0
    hsv[..., 2] = v * 255.0
    return hsv


def green_mask(
    hsv: np.ndarray,
    h_min: float,
    h_max: float,
    s_min: float,
    v_min: float,
) -> np.ndarray:
    """Boolean mask of pixels inside the [h_min,h_max] hue band that are also
    saturated and bright enough. No hue wraparound: green never straddles 0/179
    (that is a red concern), so a simple min<=h<=max is correct here."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= h_min) & (h <= h_max) & (s >= s_min) & (v >= v_min)


def analyze_frame(
    bgr: np.ndarray,
    h_min: float = 40.0,
    h_max: float = 80.0,
    s_min: float = 60.0,
    v_min: float = 60.0,
    min_blob_fraction: float = 0.6,
) -> dict[str, Any]:
    """Report whether the green detector would fire, and why or why not."""
    hsv = bgr_to_hsv_opencv(bgr)
    mask = green_mask(hsv, h_min, h_max, s_min, v_min)
    total = mask.size
    green_px = int(mask.sum())
    fraction = green_px / total if total else 0.0

    if green_px:
        gh = hsv[..., 0][mask]
        gs = hsv[..., 1][mask]
        gv = hsv[..., 2][mask]
        hue_lo, hue_med, hue_hi = (
            float(np.percentile(gh, 5)),
            float(np.median(gh)),
            float(np.percentile(gh, 95)),
        )
        sat_med, val_med = float(np.median(gs)), float(np.median(gv))
    else:
        hue_lo = hue_med = hue_hi = sat_med = val_med = None

    return {
        "green_fraction": fraction,
        "green_pixels": green_px,
        "total_pixels": total,
        "would_fire": fraction >= min_blob_fraction,
        "min_blob_fraction": min_blob_fraction,
        "green_hue_p5": hue_lo,
        "green_hue_median": hue_med,
        "green_hue_p95": hue_hi,
        "green_sat_median": sat_med,
        "green_val_median": val_med,
        "mask": mask,
    }


def diagnosis(report: dict[str, Any]) -> str:
    """One line saying which of the two failure modes this frame shows."""
    frac = report["green_fraction"]
    thr = report["min_blob_fraction"]
    if report["would_fire"]:
        return "FIRES: green present and above the blob threshold."
    if report["green_pixels"] == 0:
        return (
            "HUE MISS: no pixels in the green band. The marker's hue is outside "
            "[h_min,h_max] (or s_min/v_min too high). Widen the band."
        )
    return (
        f"COVERAGE MISS: green hue IS present ({frac:.1%} of frame) but below "
        f"min_blob_fraction ({thr:.0%}). The band is fine; the threshold is too "
        f"high for a marker that only fills part of the view. Lower it toward "
        f"{max(frac * 0.5, 0.02):.2f}."
    )


def load_frame(path: str, rgb: bool = False) -> "np.ndarray | None":
    """Read a frame as BGR uint8. Supports .npy directly and png/jpg via Pillow
    (kept optional so the numpy-only path never breaks on the cv2-shadow box)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path)
    else:
        try:
            from PIL import Image
        except ImportError:
            print(
                f"[hsv] cannot read {path}: Pillow not installed and it is not "
                ".npy. Either save frames as .npy or `pip install Pillow`.",
                file=sys.stderr,
            )
            return None
        arr = np.array(Image.open(path).convert("RGB"))
        arr = arr[..., ::-1]  # PIL gives RGB; we work in BGR
    if not isinstance(arr, np.ndarray) or arr.ndim != 3 or arr.shape[2] != 3:
        print(f"[hsv] {path}: not an HxWx3 image, skipping", file=sys.stderr)
        return None
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if rgb:
        arr = arr[..., ::-1]
    return np.ascontiguousarray(arr)


def save_mask_ppm(mask: np.ndarray, out_path: str) -> None:
    """Write the mask as a binary PPM (green where it fired) with zero cv2/PIL
    dependency, mirroring the gz validator's pure-numpy PPM approach."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[mask] = (0, 255, 0)
    with open(out_path, "wb") as fh:
        fh.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
        fh.write(rgb.tobytes())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Green HSV detector diagnostic")
    ap.add_argument("path", help="frame (.npy/.png/.jpg) or a directory of them")
    ap.add_argument("--h-min", type=float, default=40.0)
    ap.add_argument("--h-max", type=float, default=80.0)
    ap.add_argument("--s-min", type=float, default=60.0)
    ap.add_argument("--v-min", type=float, default=60.0)
    ap.add_argument("--min-blob-fraction", type=float, default=0.6)
    ap.add_argument("--rgb", action="store_true", help="frames are RGB not BGR")
    ap.add_argument("--save-mask", metavar="DIR", default=None)
    args = ap.parse_args(argv)

    if os.path.isdir(args.path):
        names = sorted(
            f for f in os.listdir(args.path)
            if os.path.splitext(f)[1].lower() in (".npy", ".png", ".jpg", ".jpeg")
        )
        paths = [os.path.join(args.path, n) for n in names]
    else:
        paths = [args.path]

    if not paths:
        print("[hsv] no frames found", file=sys.stderr)
        return 2

    if args.save_mask:
        os.makedirs(args.save_mask, exist_ok=True)

    for p in paths:
        bgr = load_frame(p, rgb=args.rgb)
        if bgr is None:
            continue
        rep = analyze_frame(
            bgr,
            h_min=args.h_min,
            h_max=args.h_max,
            s_min=args.s_min,
            v_min=args.v_min,
            min_blob_fraction=args.min_blob_fraction,
        )
        name = os.path.basename(p)
        med = rep["green_hue_median"]
        med_s = f"{med:.0f}" if med is not None else "-"
        print(
            f"{name:<28} green={rep['green_fraction']:.1%} "
            f"hue_med={med_s:<4} would_fire={rep['would_fire']!s:<5} "
            f"| {diagnosis(rep)}"
        )
        if args.save_mask:
            out = os.path.join(
                args.save_mask, os.path.splitext(name)[0] + "_mask.ppm"
            )
            save_mask_ppm(rep["mask"], out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
