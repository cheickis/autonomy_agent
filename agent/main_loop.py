# agent/main_loop.py

from __future__ import annotations

import time
from typing import Any

from agent.arbitration import arbitrate_state
from agent.controller import compute_command
from agent.frame_logger import FrameLogger
from agent.logger import AgentLogger
from agent.mission_memory import MissionMemory
from agent.mission_planner import build_mission_context, explain_decision
from agent.perception import Perception
from agent.provenance import file_sha256, frame_sha256 as compute_frame_sha256
from agent.reasoner import VLMReasoner
from agent.reasoning_gate import should_call_reasoner
from agent.reasoning_state import ReasoningState
from agent.reasoning_worker import ReasoningWorker
from agent.state_machine import update_state


def _state_name(state: Any) -> str:
    if isinstance(state, dict):
        return str(state.get("state", "unknown"))
    if isinstance(state, str):
        return state
    return "unknown"


def _arbitration_info(state: dict[str, Any]) -> dict[str, Any]:
    arbitration = state.get("arbitration", {})
    if isinstance(arbitration, dict):
        return arbitration
    return {}


def run_agent(
    adapter: Any,
    steps: int = 150,
    config: dict[str, Any] | None = None,
) -> None:
    config = config or {}

    # Honor the logging config block. These keys existed in every YAML but
    # were silently ignored (loggers were constructed with defaults that
    # happened to match). Now: log_dir/frame_dir are respected, save_frames
    # can disable frame writing, and enabled can disable the JSONL log.
    logging_config = config.get("logging", {}) or {}
    logging_enabled = bool(logging_config.get("enabled", True))
    save_frames = bool(logging_config.get("save_frames", True))

    logger = (
        AgentLogger(log_dir=str(logging_config.get("log_dir", "logs")))
        if logging_enabled
        else None
    )
    frame_logger = (
        FrameLogger(frame_dir=str(logging_config.get("frame_dir", "logs/frames")))
        if save_frames
        else None
    )
    mission_memory = MissionMemory()

    # RATE CONTROL: honor agent.loop_hz so a "step" corresponds to real time.
    # Without this, in-process adapters (mock, training_sim) let the loop spin
    # at hundreds of Hz, which breaks every step-based assumption downstream:
    # max_reasoning_age_steps rejects every real VLM result as stale (the
    # result lands 100+ steps after its frame), and scene durations mean
    # nothing. loop_hz <= 0 disables throttling (useful for pure-mock tests).
    agent_config = config.get("agent", {}) or {}
    try:
        loop_hz = float(agent_config.get("loop_hz", 10))
    except (TypeError, ValueError):
        loop_hz = 10.0
    target_dt = (1.0 / loop_hz) if loop_hz > 0 else 0.0

    # One perception instance for the whole run so the CV backend can keep its
    # frame-differencing state across steps.
    perceptor = Perception(config)

    reasoning_config = config.get("reasoning", {}) or {}
    reasoning_enabled = bool(reasoning_config.get("enabled", False))

    reasoner = VLMReasoner(
        enabled=reasoning_enabled,
        config=config,
    )

    reasoning_state = ReasoningState()

    reasoning_worker = ReasoningWorker(
        reasoner=reasoner,
        reasoning_state=reasoning_state,
    )

    reasoning_worker.start()

    try:
        for _ in range(steps):
            iter_started = time.monotonic()

            mission_status = adapter.get_mission_status()

            if not mission_status.get("active", True):
                print(f"Mission stopped: {mission_status}")
                if logger is not None:
                    logger.log(
                        {
                            "event_type": "mission_stopped",
                            "mission_status": mission_status,
                            "mission_context": mission_memory.snapshot(),
                        }
                    )
                break

            frame = adapter.get_frame()
            telemetry = adapter.get_telemetry()

            # Bind this decision to the exact pixels behind it. The digest is
            # logged in the row, so the hash chain commits to the frame too: the
            # image that drove a decision cannot be swapped after the run
            # without breaking the chain.
            frame_sha256 = compute_frame_sha256(frame)

            # Depth is optional: only adapters that have a depth camera expose it.
            # It is fed to perception for the fast-loop obstacle/proximity check,
            # never logged raw (it is a large array) and never sent to the VLM.
            depth = adapter.get_depth() if hasattr(adapter, "get_depth") else None

            step = int(telemetry.get("step", 0))
            scenario = telemetry.get("scenario", "unknown")

            perception = perceptor.analyze(
                frame=frame,
                telemetry=telemetry,
                depth=depth,
            )

            cue = perception.get("cue", "unknown")

            raw_state_dict = update_state(
                perception=perception,
                telemetry=telemetry,
                config=config,
            )

            raw_state_name = _state_name(raw_state_dict)

            reasoning_requested = should_call_reasoner(
                perception=perception,
                telemetry=telemetry,
                config=config,
            )

            reasoning_submitted = False
            if reasoning_requested:
                reasoning_submitted = reasoning_worker.submit(
                    frame=frame,
                    telemetry=telemetry,
                    perception=perception,
                    frame_id=step,
                )

            latest_reasoning = reasoning_state.get_latest()

            final_state_dict = arbitrate_state(
                raw_state_dict,
                latest_reasoning,
                telemetry,
                config,
                reasoning_pending=reasoning_requested,
            )

            if not isinstance(final_state_dict, dict):
                final_state_dict = {
                    "state": raw_state_name,
                    "arbitration": {
                        "used_reasoning": False,
                        "reason": "invalid_arbitration_result",
                    },
                }

            final_state_name = _state_name(final_state_dict)
            arbitration = _arbitration_info(final_state_dict)

            mission_memory.update(
                step=step,
                raw_state=raw_state_name,
                final_state=final_state_name,
                telemetry=telemetry,
                perception=perception,
                reasoning=latest_reasoning,
                arbitration=arbitration,
            )

            mission_context = build_mission_context(
                mission_memory,
                telemetry=telemetry,
                perception=perception,
            )

            decision_explanation = explain_decision(
                raw_state=raw_state_name,
                final_state=final_state_name,
                arbitration=arbitration,
                mission_context=mission_context,
            )

            command = compute_command(
                state=final_state_dict,
                config=config,
            )

            adapter.send_command(
                throttle=command["throttle"],
                steering=command["steering"],
                brake=command["brake"],
            )

            frame_path = (
                frame_logger.save_frame(frame=frame, step=step)
                if frame_logger is not None
                else None
            )
            # Digest of the bytes actually written to disk. Unlike frame_sha256
            # (the raw decision pixels, which a lossy JPG cannot reproduce), this
            # one IS recomputable from the saved file, so the verifier can prove
            # the image on disk behind a decision was never swapped.
            frame_file_sha256 = file_sha256(frame_path) if frame_path else None

            reasoning_used = bool(arbitration.get("used_reasoning", False))
            arbitration_reason = arbitration.get("reason", "unknown")
            mission_phase = mission_context.get("mission_phase", "unknown")

            # Compact, JSON-safe depth summary for the dashboard (never the array).
            depth_min = None
            if depth is not None:
                try:
                    valid = depth[depth > 0.1]
                    depth_min = float(valid.min()) if valid.size else None
                except Exception:
                    depth_min = None

            print(
                f"step={step:03d} "
                f"scenario={scenario:<10} "
                f"cue={cue:<8} "
                f"phase={mission_phase:<28} "
                f"raw_state={raw_state_name:<16} "
                f"final_state={final_state_name:<16} "
                f"reasoning_used={reasoning_used} "
                f"reason={arbitration_reason} "
                f"cmd={command}"
            )

            if logger is not None:
                logger.log(
                {
                    "event_type": "agent_step",
                    "mission_status": mission_status,
                    "frame_info": {
                        "path": str(frame_path) if frame_path else None,
                    },
                    "frame_path": str(frame_path) if frame_path else None,
                    "frame_sha256": frame_sha256,
                    "frame_file_sha256": frame_file_sha256,
                    "telemetry": telemetry,
                    "perception": perception,
                    "depth_min_m": depth_min,
                    "reasoning": {
                        "submitted": reasoning_submitted,
                        "requested": reasoning_requested,
                    },
                    "latest_reasoning": latest_reasoning,
                    "raw_state": raw_state_name,
                    "state": final_state_name,
                    "final_state": final_state_name,
                    "state_details": final_state_dict,
                    "reasoning_used": reasoning_used,
                    "arbitration_reason": arbitration_reason,
                    "arbitration": arbitration,
                    "reasoning_action": arbitration.get("reasoning_action"),
                    "reasoning_confidence": arbitration.get("reasoning_confidence"),
                    "reasoning_frame_id": arbitration.get("reasoning_frame_id"),
                    "reasoning_age_steps": arbitration.get("reasoning_age_steps"),
                    "reasoning_source": arbitration.get("reasoning_source"),
                    "reasoning_reason": arbitration.get("reasoning_reason"),
                    "reasoning_cue_context": arbitration.get("reasoning_cue_context"),
                    "reasoning_latency_seconds": arbitration.get(
                        "reasoning_latency_seconds"
                    ),
                    "reasoning_puzzle_type": arbitration.get("reasoning_puzzle_type"),
                    "reasoning_risk": arbitration.get("reasoning_risk"),
                    "reasoning_observations": arbitration.get(
                        "reasoning_observations",
                        [],
                    ),
                    "mission_context": mission_context,
                    "mission_memory": mission_memory.snapshot(),
                    "mission_phase": mission_phase,
                    "decision_explanation": decision_explanation,
                    "command": command,
                    "loop_dt_seconds": round(time.monotonic() - iter_started, 4),
                }
            )

            # Hold the loop to loop_hz. If the iteration overran the budget
            # (slow adapter, disk, etc.) we skip the sleep rather than fall
            # further behind.
            if target_dt > 0:
                elapsed = time.monotonic() - iter_started
                remaining = target_dt - elapsed
                if remaining > 0:
                    time.sleep(remaining)

    finally:
        reasoning_worker.stop()

        # Adapters that hold real resources (CARLA actors, sync-mode settings)
        # expose close(); call it so we don't leave actors in the sim.
        if hasattr(adapter, "close"):
            try:
                adapter.close()
            except Exception as exc:
                print(f"[main_loop] adapter close failed: {exc!r}")
