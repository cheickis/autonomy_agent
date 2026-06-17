# tools/verify_log_chain.py
#
# Verify the tamper-evident hash chain written by agent/logger.py. Reads a run
# log and confirms that every row's hash is correct, every prev_hash links to
# the row before it, and seq is contiguous from 0. Any alteration, insertion,
# deletion, or reordering of rows is detected and localized.
#
# It can ALSO verify saved frames: each row carries frame_file_sha256, the
# digest of the JPG bytes written to disk. Re-hashing the saved file and
# comparing proves the image behind a decision was not swapped or edited after
# the run. (frame_sha256 hashes the raw decision pixels, which a lossy JPG
# cannot reproduce, so the file check uses frame_file_sha256, not frame_sha256.)
#
#   uv run python tools/verify_log_chain.py                       # latest log
#   uv run python tools/verify_log_chain.py --log logs/run_X.jsonl
#   uv run python tools/verify_log_chain.py --check-frames off    # chain only
#   uv run python tools/verify_log_chain.py --frames-dir logs/frames
#
# Exit code 0 = intact (chain, and frames if checked), 1 = broken.

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

# Reuse the exact canonicalization the writer used; importing it guarantees the
# verifier and the logger can never drift apart.
try:
    from agent.logger import GENESIS_HASH, canonical_payload
except Exception:  # pragma: no cover - allows standalone copy if needed
    GENESIS_HASH = "0" * 64

    def canonical_payload(event: dict[str, Any]) -> str:
        return json.dumps(event, sort_keys=True, separators=(",", ":"))


DEFAULT_LOG_DIR = Path("logs")
_CHUNK = 65536


def find_latest_log(log_dir: Path) -> Path:
    files = sorted(
        log_dir.glob("run_*.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not files:
        raise FileNotFoundError(f"No run_*.jsonl files found in {log_dir}")
    return files[0]


def verify(log_path: Path) -> tuple[bool, str, int]:
    """Return (ok, message, rows_checked)."""
    prev_hash = GENESIS_HASH
    expected_seq = 0
    checked = 0

    with log_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                return False, f"line {line_number}: not valid JSON", checked

            if "hash" not in row or "prev_hash" not in row or "seq" not in row:
                return (
                    False,
                    f"line {line_number}: row is not chained "
                    "(missing hash/prev_hash/seq). Was it written by the "
                    "hash-chained AgentLogger?",
                    checked,
                )

            claimed_hash = row.pop("hash")
            recomputed = hashlib.sha256(
                canonical_payload(row).encode("utf-8")
            ).hexdigest()

            if recomputed != claimed_hash:
                return (
                    False,
                    f"line {line_number} (seq {row.get('seq')}): row CONTENT "
                    "was altered after logging; recomputed hash does not match.",
                    checked,
                )

            if row.get("seq") != expected_seq:
                return (
                    False,
                    f"line {line_number}: seq {row.get('seq')} but expected "
                    f"{expected_seq}; a row was dropped, inserted, or reordered.",
                    checked,
                )

            if row.get("prev_hash") != prev_hash:
                return (
                    False,
                    f"line {line_number} (seq {row.get('seq')}): prev_hash does "
                    "not link to the previous row; the chain is broken here.",
                    checked,
                )

            prev_hash = claimed_hash
            expected_seq += 1
            checked += 1

    if checked == 0:
        return False, "log contained no rows", 0

    return True, "chain intact", checked


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frames(
    log_path: Path, frames_dir: Path | None = None
) -> tuple[bool, list[str], int, int]:
    """Re-hash each saved frame and compare to its logged frame_file_sha256.

    Returns (ok, issues, frames_checked, rows_with_digest). Rows without a saved
    frame or without a digest are skipped (not an error: frames may be disabled,
    or the row is a non-step event). If frames_dir is given, files are looked up
    there by basename, so a moved logs/frames still verifies.
    """
    issues: list[str] = []
    checked = 0
    with_digest = 0

    with log_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # the chain pass already reports malformed JSON

            digest = row.get("frame_file_sha256")
            frame_path = row.get("frame_path")
            if not digest or not frame_path:
                continue
            with_digest += 1

            p = Path(frame_path)
            if frames_dir is not None:
                p = frames_dir / p.name

            if not p.exists():
                issues.append(
                    f"seq {row.get('seq')}: frame file missing: {p}"
                )
                continue

            actual = _file_sha256(p)
            if actual != digest:
                issues.append(
                    f"seq {row.get('seq')}: frame file CONTENT changed "
                    f"(or substituted): {p}"
                )
            else:
                checked += 1

    return (len(issues) == 0, issues, checked, with_digest)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify the tamper-evident hash chain of an agent run log.",
    )
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument(
        "--check-frames",
        choices=["auto", "on", "off"],
        default="auto",
        help="auto: check saved frames if the log carries frame digests; "
        "on: require frame digests and check; off: chain only.",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=None,
        help="look up saved frames here by basename (if logs/frames moved).",
    )
    args = parser.parse_args()

    log_path = args.log if args.log is not None else find_latest_log(args.log_dir)
    if not log_path.exists():
        raise FileNotFoundError(f"Log file not found: {log_path}")

    ok, message, checked = verify(log_path)

    print(f"log:     {log_path}")
    print(f"rows:    {checked}")
    if not ok:
        print(f"result:  FAIL ({message})")
        raise SystemExit(1)
    print(f"chain:   PASS ({message})")

    if args.check_frames == "off":
        raise SystemExit(0)

    frames_ok, issues, frames_checked, with_digest = verify_frames(
        log_path, frames_dir=args.frames_dir
    )

    if with_digest == 0:
        if args.check_frames == "on":
            print(
                "frames:  FAIL (no frame_file_sha256 in this log; it predates "
                "frame digests or frames were disabled)"
            )
            raise SystemExit(1)
        print("frames:  SKIPPED (this log carries no frame digests)")
        raise SystemExit(0)

    if frames_ok:
        print(f"frames:  PASS ({frames_checked} saved frames match their digest)")
        raise SystemExit(0)

    print(f"frames:  FAIL ({len(issues)} issue(s)):")
    for issue in issues:
        print(f"         - {issue}")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
