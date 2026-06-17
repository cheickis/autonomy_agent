# tests/test_verify_log_chain.py
#
# Tests for the frame-check phase added to tools/verify_log_chain.py. They build
# a real hash-chained log (using the verifier's own canonicalization, so writer
# and checker can never drift) plus real saved-frame files, then confirm:
#   - a clean chain with matching frames passes,
#   - editing or substituting a saved frame is caught by frame_file_sha256,
#   - a missing saved frame is reported,
#   - relocating the frames dir still verifies by basename,
#   - rows with no frame digest are skipped, not failed.
# No live agent, no SITL, no real JPG encoder needed.

from __future__ import annotations

import hashlib
import importlib.util
import json
import os

_HERE = os.path.dirname(__file__)
_TOOL = os.path.join(_HERE, "..", "tools", "verify_log_chain.py")
_spec = importlib.util.spec_from_file_location("verify_log_chain", _TOOL)
vlc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vlc)


def _write_chain(path, events):
    """Write events as a valid hash-chained jsonl, mirroring the logger:
    each row gets seq + prev_hash, then hash over the row without the hash."""
    prev = vlc.GENESIS_HASH
    with open(path, "w", encoding="utf-8") as f:
        for i, ev in enumerate(events):
            row = dict(ev)
            row["seq"] = i
            row["prev_hash"] = prev
            digest = hashlib.sha256(
                vlc.canonical_payload(row).encode("utf-8")
            ).hexdigest()
            row["hash"] = digest
            f.write(json.dumps(row) + "\n")
            prev = digest
    return path


def _make_frame(dir_path, name, content):
    p = dir_path / name
    p.write_bytes(content)
    return str(p), hashlib.sha256(content).hexdigest()


def _events_with_frames(frames_dir):
    p0, d0 = _make_frame(frames_dir, "frame_000000.jpg", b"jpegbytes-0")
    p1, d1 = _make_frame(frames_dir, "frame_000001.jpg", b"jpegbytes-1")
    return [
        {"event_type": "agent_step", "frame_path": p0, "frame_file_sha256": d0},
        {"event_type": "agent_step", "frame_path": p1, "frame_file_sha256": d1},
    ]


def test_clean_chain_passes(tmp_path):
    log = _write_chain(tmp_path / "run.jsonl", _events_with_frames(tmp_path))
    ok, msg, n = vlc.verify(log)
    assert ok is True
    assert n == 2


def test_altered_row_is_detected(tmp_path):
    log = _write_chain(tmp_path / "run.jsonl", _events_with_frames(tmp_path))
    lines = log.read_text().splitlines()
    row = json.loads(lines[0])
    row["event_type"] = "tampered"  # change content, keep the old hash
    lines[0] = json.dumps(row)
    log.write_text("\n".join(lines) + "\n")
    ok, msg, _ = vlc.verify(log)
    assert ok is False
    assert "altered" in msg


def test_clean_frames_pass(tmp_path):
    log = _write_chain(tmp_path / "run.jsonl", _events_with_frames(tmp_path))
    ok, issues, checked, with_digest = vlc.verify_frames(log)
    assert ok is True
    assert checked == 2
    assert with_digest == 2
    assert issues == []


def test_tampered_frame_file_is_detected(tmp_path):
    events = _events_with_frames(tmp_path)
    log = _write_chain(tmp_path / "run.jsonl", events)
    # Swap the bytes of the first saved frame AFTER its digest was logged.
    (tmp_path / "frame_000000.jpg").write_bytes(b"different-image")
    ok, issues, checked, with_digest = vlc.verify_frames(log)
    assert ok is False
    assert checked == 1            # the untouched frame still matches
    assert any("CONTENT changed" in i for i in issues)


def test_missing_frame_file_is_reported(tmp_path):
    events = _events_with_frames(tmp_path)
    log = _write_chain(tmp_path / "run.jsonl", events)
    (tmp_path / "frame_000001.jpg").unlink()
    ok, issues, checked, _ = vlc.verify_frames(log)
    assert ok is False
    assert any("missing" in i for i in issues)


def test_frames_dir_relocation(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    events = _events_with_frames(frames)
    log = _write_chain(tmp_path / "run.jsonl", events)
    moved = tmp_path / "moved"
    moved.mkdir()
    for name in ("frame_000000.jpg", "frame_000001.jpg"):
        (moved / name).write_bytes((frames / name).read_bytes())
        (frames / name).unlink()
    ok, issues, checked, _ = vlc.verify_frames(log, frames_dir=moved)
    assert ok is True
    assert checked == 2


def test_rows_without_digest_are_skipped(tmp_path):
    events = [
        {"event_type": "agent_step", "frame_path": None},
        {"event_type": "mission_stopped"},
    ]
    log = _write_chain(tmp_path / "run.jsonl", events)
    ok, issues, checked, with_digest = vlc.verify_frames(log)
    assert ok is True
    assert with_digest == 0
    assert checked == 0
