import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


# First row's prev_hash. A fixed sentinel so the chain has a known root.
GENESIS_HASH = "0" * 64


def _json_default(value: Any) -> Any:
    """
    Fallback encoder for types json.dumps cannot serialize on its own.

    Real perception (OpenCV) and real telemetry (CARLA / sim) introduce numpy
    scalars and arrays into the event dict. Without this, json.dumps raises a
    TypeError and the whole control loop dies the first time a numpy value
    reaches the logger.
    """
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def canonical_payload(event: dict[str, Any]) -> str:
    """
    Deterministic serialization used ONLY for hashing (not for the file line).

    The trick that makes the chain verifiable from the file alone: round-trip
    the event through the SAME encoder the file uses, then re-dump with sorted
    keys and no whitespace. This guarantees the writer hashes exactly the
    values a reader will see after json.loads (numpy already coerced, float
    precision already fixed, key order irrelevant), so verify_log_chain.py
    reproduces the identical hash with nothing but the written file.
    """
    written_values = json.loads(json.dumps(event, default=_json_default))
    return json.dumps(written_values, sort_keys=True, separators=(",", ":"))


class AgentLogger:
    """
    Append-only JSONL event log, hash-chained for tamper evidence.

    Each row carries:
        seq        monotonic 0-based chain index
        prev_hash  the hash of the previous row (GENESIS_HASH for the first)
        hash       sha256 over the canonical form of the row (all fields above
                   plus the decision payload), computed BEFORE the hash field
                   itself is added

    Altering any field of any row, inserting a row, dropping a row, or
    reordering rows breaks the chain, which tools/verify_log_chain.py detects
    and localizes. This makes the "timestamped action logs" deliverable
    independently verifiable, the same tamper-evidence the organizers build
    into their own scorers. Extra fields are additive: every existing reader
    (dashboard, summarize_run, export_run_csv, replay_run) ignores them.
    """

    def __init__(self, log_dir: str = "logs"):
        Path(log_dir).mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = Path(log_dir) / f"run_{timestamp}.jsonl"

        self._prev_hash = GENESIS_HASH
        self._seq = 0

    def log(self, event: dict[str, Any]) -> None:
        event = dict(event)
        event["timestamp"] = datetime.now().isoformat()
        event["seq"] = self._seq
        event["prev_hash"] = self._prev_hash

        # Hash the row WITHOUT its own hash field, then stamp the hash in.
        row_hash = hashlib.sha256(
            canonical_payload(event).encode("utf-8")
        ).hexdigest()
        event["hash"] = row_hash

        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, default=_json_default) + "\n")

        self._prev_hash = row_hash
        self._seq += 1
