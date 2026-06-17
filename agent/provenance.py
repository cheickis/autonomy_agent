# agent/provenance.py

from __future__ import annotations

import hashlib
from typing import Any

_CHUNK = 65536


def frame_sha256(frame: Any) -> str | None:
    """SHA-256 of the exact pixels a decision was made on.

    Logged into each decision row so the tamper-evident hash chain commits to
    the frame as well: you cannot swap the image behind a logged decision after
    the run without breaking the chain. The digest is over the raw frame buffer
    in C order (numpy ndarray.tobytes() default), so it is deterministic
    regardless of the array's internal contiguity and independent of how, or
    whether, the frame is also saved to disk.

    Note: because this hashes the RAW pixels, it cannot be recomputed from a
    lossy saved file (e.g. JPG). Use file_sha256 for verifying the saved file.

    Returns None if the frame has no byte buffer (e.g. None or a non-array); the
    caller still logs the row, just without a digest for that tick.
    """
    if frame is None:
        return None
    try:
        raw = frame.tobytes()
    except Exception:
        return None
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Any) -> str | None:
    """SHA-256 of the bytes on disk at `path`, read in chunks.

    Used for the saved frame file. Unlike frame_sha256, this hashes exactly what
    was written (the JPG bytes), so the verifier can recompute it from the saved
    file and prove the image behind a decision was not altered or substituted.

    Returns None if path is falsy or the file cannot be read; the caller still
    logs the row, just without a saved-file digest for that tick.
    """
    if not path:
        return None
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(_CHUNK), b""):
                h.update(chunk)
        return h.hexdigest()
    except (FileNotFoundError, OSError):
        return None
