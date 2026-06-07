from agent.controller import compute_command
from agent.frame_logger import FrameLogger
from agent.logger import AgentLogger
from agent.perception import analyze_frame
from agent.reasoner import VLMReasoner
from agent.reasoning_gate import should_call_reasoner
from agent.reasoning_state import ReasoningState
from agent.state_machine import update_state


def run_agent(adapter, steps: int = 150, config: dict | None = None) -> None:
    logger = AgentLogger()
    frame_logger = FrameLogger()

    reasoning_enabled = (
        config.get("reasoning", {}).get("enabled", False)
        if config
        else False
    )

    reasoner = VLMReasoner(enabled=reasoning_enabled)
    reasoning_state = ReasoningState()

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
            "result": None,
        }

        if should_call_reasoner(perception, telemetry, config=config):
            reasoning["called"] = True
            reasoning["result"] = reasoner.analyze(frame, telemetry)

            reasoning_state.update(
                reasoning["result"],
                frame_id=telemetry.get("step"),
            )

        latest_reasoning = reasoning_state.get_latest()

        state_info = update_state(perception, telemetry, config=config)
        command = compute_command(state_info, config=config)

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
            "state": state_info,
            "command": command,
        }

        logger.log(event)

        print(
            f"step={telemetry.get('step', -1):03d} "
            f"scenario={telemetry.get('scenario', 'unknown'):<8} "
            f"cue={perception.get('cue', 'unknown'):<8} "
            f"state={state_info.get('state', 'unknown'):<15} "
            f"cmd={command}"
        )