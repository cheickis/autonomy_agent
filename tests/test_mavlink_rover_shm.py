# tests/test_mavlink_rover_shm.py
#
# Unit tests for the shm video path added to MavlinkRoverAdapter. They hit the
# pure static reader directly, so they need NO pymavlink connection (its import
# is lazy, inside __init__), NO gz bindings, and NO live Gazebo. They pin the
# contract with tools/gz_frame_bridge.py: an atomically written BGR .npy reads
# back exactly, and a missing or malformed file degrades to None so the caller
# yields a blank frame instead of crashing.

from __future__ import annotations

import os
import tempfile

import numpy as np

from adapters.mavlink_rover_adapter import MavlinkRoverAdapter


def _write_npy_atomic(frame: np.ndarray, out_path: str) -> None:
    # Mirror tools/gz_frame_bridge.py exactly: mkstemp + np.save + os.replace.
    out_dir = os.path.dirname(out_path) or "."
    fd, tmp = tempfile.mkstemp(dir=out_dir, suffix=".npy")
    with os.fdopen(fd, "wb") as fh:
        np.save(fh, frame)
    os.replace(tmp, out_path)


def test_reads_valid_bgr_frame(tmp_path):
    frame = np.random.randint(0, 256, size=(480, 640, 3), dtype=np.uint8)
    out = str(tmp_path / "gz_frame.npy")
    _write_npy_atomic(frame, out)

    got = MavlinkRoverAdapter._read_shm_frame(out)
    assert got is not None
    assert got.shape == (480, 640, 3)
    assert got.dtype == np.uint8
    assert np.array_equal(got, frame)


def test_missing_file_returns_none(tmp_path):
    out = str(tmp_path / "does_not_exist.npy")
    assert MavlinkRoverAdapter._read_shm_frame(out) is None


def test_two_dimensional_frame_returns_none(tmp_path):
    out = str(tmp_path / "gray.npy")
    _write_npy_atomic(np.zeros((480, 640), dtype=np.uint8), out)
    assert MavlinkRoverAdapter._read_shm_frame(out) is None


def test_wrong_channel_count_returns_none(tmp_path):
    out = str(tmp_path / "rgba.npy")
    _write_npy_atomic(np.zeros((480, 640, 4), dtype=np.uint8), out)
    assert MavlinkRoverAdapter._read_shm_frame(out) is None


def test_non_uint8_is_clipped_and_coerced(tmp_path):
    out = str(tmp_path / "float.npy")
    _write_npy_atomic(np.full((8, 8, 3), 300.0, dtype=np.float32), out)

    got = MavlinkRoverAdapter._read_shm_frame(out)
    assert got is not None
    assert got.dtype == np.uint8
    assert int(got.max()) <= 255
