# tests/test_logger_chain.py
#
# Tests for the tamper-evident hash chain in agent/logger.py and the verifier
# in tools/verify_log_chain.py. They write a real log to a temp dir (no agent,
# no sim) and prove: a clean chain verifies; altering a field is caught;
# dropping, inserting, and reordering rows are caught; and the decision-payload
# fields that the dashboard depends on (source, cue_context, latency) survive
# logging unchanged.

from __future__ import annotations

import json

import numpy as np

from agent.logger import AgentLogger
from tools.verify_log_chain import verify


def _sample_event(step: int) -> dict:
    # Shaped like a real agent_step row, including numpy values (which the loop
    # really does emit) and the provenance fields the dashboard reads.
    return {
        "event_type": "agent_step",
        "telemetry": {"step": step, "speed": np.float32(0.45), "scenario": "x"},
        "perception": {"cue": "unknown", "confidence": np.float64(0.30)},
        "reasoning_used": True,
        "arbitration_reason": "reasoning_override",
        "reasoning_source": "vllm_vlm",
        "reasoning_cue_context": "unknown",
        "reasoning_latency_seconds": 1.3,
        "command": {"throttle": 0.45, "steering": 0.0, "brake": 0.0},
    }


def _write_run(log_dir, n: int):
    logger = AgentLogger(log_dir=str(log_dir))
    for i in range(n):
        logger.log(_sample_event(i))
    return logger.log_path


def test_clean_chain_verifies(tmp_path):
    log_path = _write_run(tmp_path, 8)
    ok, message, checked = verify(log_path)
    assert ok, message
    assert checked == 8


def test_provenance_fields_survive_logging(tmp_path):
    log_path = _write_run(tmp_path, 1)
    row = json.loads(log_path.read_text().splitlines()[0])
    # The fields the dashboard's provenance/cue_context/latency display rely on
    # must be present and unchanged in the written row.
    assert row["reasoning_source"] == "vllm_vlm"
    assert row["reasoning_cue_context"] == "unknown"
    assert row["reasoning_latency_seconds"] == 1.3
    # And the chain fields were added.
    assert row["seq"] == 0
    assert row["prev_hash"] == "0" * 64
    assert len(row["hash"]) == 64


def test_altered_field_is_detected(tmp_path):
    log_path = _write_run(tmp_path, 5)
    lines = log_path.read_text().splitlines()
    row = json.loads(lines[2])
    row["command"]["throttle"] = 1.0  # tamper: rewrite a command after the fact
    lines[2] = json.dumps(row)
    log_path.write_text("\n".join(lines) + "\n")

    ok, message, _ = verify(log_path)
    assert not ok
    assert "altered" in message


def test_dropped_row_is_detected(tmp_path):
    log_path = _write_run(tmp_path, 6)
    lines = log_path.read_text().splitlines()
    del lines[3]  # drop a row
    log_path.write_text("\n".join(lines) + "\n")

    ok, message, _ = verify(log_path)
    assert not ok
    # Either the seq gap or the prev_hash break trips first; both are valid.
    assert "dropped" in message or "chain is broken" in message


def test_reordered_rows_are_detected(tmp_path):
    log_path = _write_run(tmp_path, 6)
    lines = log_path.read_text().splitlines()
    lines[2], lines[3] = lines[3], lines[2]  # swap two rows
    log_path.write_text("\n".join(lines) + "\n")

    ok, message, _ = verify(log_path)
    assert not ok


def test_inserted_row_is_detected(tmp_path):
    log_path = _write_run(tmp_path, 4)
    lines = log_path.read_text().splitlines()
    forged = json.loads(lines[1])  # copy a valid-looking row back in
    lines.insert(2, json.dumps(forged))
    log_path.write_text("\n".join(lines) + "\n")

    ok, message, _ = verify(log_path)
    assert not ok
