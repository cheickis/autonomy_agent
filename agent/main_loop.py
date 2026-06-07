from agent.controller import compute_command
from agent.logger import EventLogger
from agent.perception import analyze_frame
from agent.state_machine import update_state


def run_agent(adapter, steps: int = 150, config: dict | None = None) -> None:
    logger = EventLogger()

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

        perception = analyze_frame(frame)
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
            "telemetry": telemetry,
            "perception": perception,
            "state": state_info,
            "command": command,
        }

        logger.log(event)

        print(
            f"step={telemetry['step']:03d} "
            f"scenario={telemetry['scenario']:<8} "
            f"cue={perception['cue']:<8} "
            f"state={state_info['state']:<15} "
            f"cmd={command}"
        )