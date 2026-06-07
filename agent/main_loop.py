from agent.arbitration import arbitrate_state
from agent.controller import compute_command
from agent.frame_logger import FrameLogger
from agent.logger import AgentLogger
from agent.perception import analyze_frame
from agent.reasoner import VLMReasoner
from agent.reasoning_gate import should_call_reasoner
from agent.reasoning_state import ReasoningState
from agent.reasoning_worker import ReasoningWorker
from agent.state_machine import update_state


def run_agent(adapter, steps: int = 150, config: dict | None = None) -> None:
    logger = AgentLogger()
    frame_logger = FrameLogger()

    reasoning_enabled = (
        config.get("reasoning", {}).get("enabled", False)
        if config
        else False
    )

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
                    }
                )
                break

            frame = adapter.get_frame()
            telemetry = adapter.get_telemetry()

            frame_path = frame_logger.save_frame(
                frame,
                step=telemetry.get("step"),
            )

            frame_info = {
                "frame_id": telemetry.get("step"),
                "frame_source": "mock",
                "frame_path": frame_path,
            }

            perception = analyze_frame(frame)

            reasoning = {
                "called": False,
                "submitted": False,
                "result": None,
            }

            if should_call_reasoner(
                perception,
                telemetry,
                config=config,
            ):
                submitted = reasoning_worker.submit(
                    frame=frame,
                    telemetry=telemetry,
                    frame_id=telemetry.get("step"),
                )

                reasoning["called"] = submitted
                reasoning["submitted"] = submitted

            latest_reasoning = reasoning_state.get_latest()

            raw_state_info = update_state(
                perception,
                telemetry,
                config=config,
            )

            state_info = arbitrate_state(
                state_info=raw_state_info,
                latest_reasoning=latest_reasoning,
                telemetry=telemetry,
                config=config,
            )

            command = compute_command(
                state_info,
                config=config,
            )

            adapter.send_command(
                throttle=command["throttle"],
                steering=command["steering"],
                brake=command["brake"],
            )

            event = {
                "event_type": "agent_step",
                "mission_status": mission_status,
                "frame_info": frame_info,
                "telemetry": telemetry,
                "perception": perception,
                "reasoning": reasoning,
                "latest_reasoning": latest_reasoning,
                "raw_state": raw_state_info,
                "state": state_info,
                "command": command,
            }

            logger.log(event)

            arbitration = state_info.get("arbitration", {})

            print(
                f"step={telemetry.get('step', -1):03d} "
                f"scenario={telemetry.get('scenario', 'unknown'):<8} "
                f"cue={perception.get('cue', 'unknown'):<8} "
                f"raw_state={raw_state_info.get('state', 'unknown'):<15} "
                f"final_state={state_info.get('state', 'unknown'):<15} "
                f"reasoning_used={str(arbitration.get('used_reasoning', False)):<5} "
                f"reason={arbitration.get('reason', 'unknown'):<24} "
                f"cmd={command}"
            )

    finally:
        reasoning_worker.stop()