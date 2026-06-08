# agent/main_loop.py

from __future__ import annotations

from typing import Any

from agent.arbitration import arbitrate_state
from agent.controller import compute_command
from agent.frame_logger import FrameLogger
from agent.logger import AgentLogger
from agent.mission_memory import MissionMemory
from agent.mission_planner import build_mission_context, explain_decision
from agent.perception import Perception
from agent.reasoner import VLMReasoner
from agent.reasoning_gate import should_call_reasoner
from agent.reasoning_state import ReasoningState
from agent.reasoning_worker import ReasoningWorker
from agent.state_machine import update_state


def _state_name(state: Any) -> str:
    """
    Normalize state objects into a simple state name for printing/logging.
    """
    if isinstance(state, dict):
        return str(state.get("state", "unknown"))

    if isinstance(state, str):
        return state

    return "unknown"


def _arbitration_info(state: dict[str, Any]) -> dict[str, Any]:
    """
    Extract arbitration metadata from the state dictionary.
    """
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

    logger = AgentLogger()
    frame_logger = FrameLogger()
    mission_memory = MissionMemory()

    # One perception instance for the whole run, so the CV backend can keep its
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
            mission_status = adapter.get_mission_status()

            if not mission_status.get("active", True):
                print(f"Mission stopped: {mission_status}")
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

            step = int(telemetry.get("step", 0))
            scenario = telemetry.get("scenario", "unknown")

            perception = perceptor.analyze(
                frame=frame,
                telemetry=telemetry,
            )

            cue = perception.get("cue", "unknown")

            raw_state_dict = update_state(
                perception=perception,
                telemetry=telemetry,
                config=config,
            )

            raw_state_name = _state_name(raw_state_dict)

            # Did perception ask for reasoning this step? Used both to submit the
            # frame and to tell arbitration to hold while we wait for a result.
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

            frame_path = frame_logger.save_frame(
                frame=frame,
                step=step,
            )

            reasoning_used = bool(arbitration.get("used_reasoning", False))
            arbitration_reason = arbitration.get("reason", "unknown")
            mission_phase = mission_context.get("mission_phase", "unknown")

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

            logger.log(
                {
                    "event_type": "agent_step",
                    "mission_status": mission_status,
                    "frame_info": {
                        "path": str(frame_path) if frame_path else None,
                    },
                    "frame_path": str(frame_path) if frame_path else None,
                    "telemetry": telemetry,
                    "perception": perception,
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
                }
            )

    finally:
        reasoning_worker.stop()
