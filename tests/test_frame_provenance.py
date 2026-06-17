# tests/test_frame_provenance.py
#
# Unit tests for agent.provenance.frame_sha256, the per-decision pixel digest
# that binds each logged row to the exact frame it was made on. Pure helper, so
# no adapter, no agent loop, no live connection. They pin the properties the
# tamper-evident chain relies on: identical pixels hash identically, any pixel
# change flips the hash, the digest is a valid 64-char hex string, contiguity
# does not matter, and a missing/invalid frame degrades to None instead of
# raising inside the loop.

from __future__ import annotations

import numpy as np

from agent.provenance import frame_sha256


def test_same_pixels_same_hash():
    f = np.zeros((4, 4, 3), dtype=np.uint8)
    assert frame_sha256(f) == frame_sha256(f.copy())


def test_single_pixel_change_flips_hash():
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    b = a.copy()
    b[0, 0, 0] = 1
    assert frame_sha256(a) != frame_sha256(b)


def test_hash_is_64_char_hex():
    h = frame_sha256(np.zeros((2, 2, 3), dtype=np.uint8))
    assert isinstance(h, str)
    assert len(h) == 64
    int(h, 16)  # parses as hex


def test_contiguity_does_not_change_hash():
    # A non-contiguous view must hash the same as its C-contiguous copy,
    # because tobytes() normalises to C order. Without that, an array that
    # happened to be a view would log a different digest than the same pixels
    # stored contiguously.
    base = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    view = base[::-1]
    assert frame_sha256(view) == frame_sha256(np.ascontiguousarray(view))


def test_none_frame_returns_none():
    assert frame_sha256(None) is None


def test_non_array_returns_none():
    assert frame_sha256(object()) is None


# --- file_sha256: the saved-file digest the verifier recomputes ----------

import hashlib as _hashlib

from agent.provenance import file_sha256


def test_file_sha256_matches_hashlib(tmp_path):
    p = tmp_path / "frame.jpg"
    data = b"\xff\xd8\xff\xe0 fake jpeg bytes \x00\x01\x02"
    p.write_bytes(data)
    assert file_sha256(str(p)) == _hashlib.sha256(data).hexdigest()


def test_file_sha256_changes_when_bytes_change(tmp_path):
    p = tmp_path / "frame.jpg"
    p.write_bytes(b"original")
    before = file_sha256(str(p))
    p.write_bytes(b"swapped!")
    assert file_sha256(str(p)) != before


def test_file_sha256_missing_file_returns_none(tmp_path):
    assert file_sha256(str(tmp_path / "nope.jpg")) is None


def test_file_sha256_falsy_path_returns_none():
    assert file_sha256(None) is None
    assert file_sha256("") is None
