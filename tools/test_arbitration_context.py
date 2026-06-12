# tools/test_arbitration_context.py
# Tests for the cue_context match rule and the cue_context/latency metadata
# in agent/arbitration.py. Run with: uv run python tools/test_arbitration_context.py

from agent.arbitration import arbitrate_state


CONFIG = {
    "arbitration": {
        "min_reasoning_confidence": 0.65,
        "max_reasoning_age_steps": 18,
        "reasoning_pending_state": "safe_slow",
    }
}


def make_reasoning(**overrides):
    base = {
        "available": True,
        "action": "turn_left",
        "confidence": 0.9,
        "frame_id": 100,
        "source": "vllm_vlm",
        "reason": "left arrow visible",
        "cue_context": "unknown",
        "latency_seconds": 1.3,
        "observations": [],
        "puzzle_type": "direction_sign",
        "risk": "low",
    }
    base.update(overrides)
    return base


def state(cue="unknown", name="safe_slow"):
    return {"state": name, "cue": cue, "confidence": 0.3, "speed": 0.5}


def run():
    failures = []

    def check(label, condition, detail=""):
        if condition:
            print(f"  PASS {label}")
        else:
            failures.append(label)
            print(f"  FAIL {label} {detail}")

    print("matching context -> override accepted")
    r = arbitrate_state(
        state(cue="unknown"), make_reasoning(cue_context="unknown"),
        {"step": 105}, CONFIG, reasoning_pending=True,
    )
    check("override used", r["state"] == "turn_left", r["arbitration"]["reason"])
    check("reason is reasoning_override",
          r["arbitration"]["reason"] == "reasoning_override")
    check("metadata carries cue_context",
          r["arbitration"]["reasoning_cue_context"] == "unknown")
    check("metadata carries latency",
          r["arbitration"]["reasoning_latency_seconds"] == 1.3)

    print("context mismatch -> rejected, holds while pending")
    r = arbitrate_state(
        state(cue="go"), make_reasoning(cue_context="unknown"),
        {"step": 105}, CONFIG, reasoning_pending=True,
    )
    check("did not use stale override", r["state"] == "safe_slow", r["state"])
    check("named mismatch reason",
          r["arbitration"]["reason"] == "holding_for_reasoning:reasoning_context_mismatch",
          r["arbitration"]["reason"])

    print("context mismatch, not pending -> fast state kept, reason surfaced")
    r = arbitrate_state(
        state(cue="go", name="drive_forward"), make_reasoning(cue_context="unknown"),
        {"step": 105}, CONFIG, reasoning_pending=False,
    )
    check("fast state kept", r["state"] == "drive_forward", r["state"])
    check("mismatch reason surfaced",
          r["arbitration"]["reason"] == "reasoning_context_mismatch",
          r["arbitration"]["reason"])

    print("missing cue_context (old result shape) -> rule skipped, no crash")
    r = arbitrate_state(
        state(cue="go"), make_reasoning(cue_context=None, action="drive_forward"),
        {"step": 105}, CONFIG, reasoning_pending=True,
    )
    check("override accepted without context", r["state"] == "drive_forward",
          r["arbitration"]["reason"])

    print("safety still beats matching fresh reasoning")
    r = arbitrate_state(
        {"state": "avoid_obstacle", "cue": "obstacle", "confidence": 0.95, "speed": 0.5},
        make_reasoning(cue_context="obstacle"),
        {"step": 105}, CONFIG, reasoning_pending=True,
    )
    check("safety state kept", r["state"] == "avoid_obstacle")
    check("safety reason", r["arbitration"]["reason"] == "safety_state_has_priority")

    print("age check still applies after context match")
    r = arbitrate_state(
        state(cue="unknown"), make_reasoning(cue_context="unknown", frame_id=80),
        {"step": 105}, CONFIG, reasoning_pending=True,
    )
    check("stale rejected",
          r["arbitration"]["reason"] == "holding_for_reasoning:reasoning_result_too_old",
          r["arbitration"]["reason"])

    print()
    if failures:
        raise SystemExit(f"{len(failures)} test(s) failed: {failures}")
    print("all arbitration context tests passed")


if __name__ == "__main__":
    run()
