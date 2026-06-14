# main.py

from __future__ import annotations

import argparse
from typing import Any

from agent.config import load_config
from agent.main_loop import run_agent


def build_adapter(adapter_name: str, config: dict[str, Any]):
    """
    Create the selected simulator adapter.

    Lazy imports are used so missing/incomplete optional adapters do not break
    the mock workflow.
    """
    adapter_name = adapter_name.lower()

    if adapter_name == "mock":
        from adapters.mock_adapter import MockAdapter

        return MockAdapter(config=config)

    if adapter_name == "carla":
        from adapters.carla_adapter import CarlaAdapter

        return CarlaAdapter(config=config)

    if adapter_name == "hackathon":
        from adapters.hackathon_adapter import HackathonAdapter

        return HackathonAdapter(config=config)

    if adapter_name == "training_sim":
        from adapters.training_sim_adapter import TrainingSimAdapter

        return TrainingSimAdapter(config=config)

    if adapter_name == "http":
        from adapters.http_sim_adapter import HttpSimAdapter

        return HttpSimAdapter(config=config)

    if adapter_name == "mavlink":
        from adapters.mavlink_rover_adapter import MavlinkRoverAdapter

        return MavlinkRoverAdapter(config=config)

    if adapter_name == "mavlink_copter":
        from adapters.mavlink_copter_adapter import MavlinkCopterAdapter

        return MavlinkCopterAdapter(config=config)

    if adapter_name == "ros_rover":
        from adapters.ros_rover_adapter import RosRoverAdapter

        return RosRoverAdapter(config=config)

    raise ValueError(f"Unknown adapter: {adapter_name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomy Agent Hackathon Runner"
    )

    parser.add_argument(
        "--adapter",
        type=str,
        default="mock",
        choices=[
            "mock",
            "carla",
            "hackathon",
            "training_sim",
            "http",
            "mavlink",
            "mavlink_copter",
            "ros_rover",
        ],
        help="Adapter backend to use.",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=150,
        help="Maximum number of control-loop steps to run.",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/settings.yaml",
        help="Path to YAML config file.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = load_config(args.config)
    adapter = build_adapter(args.adapter, config)

    print("Starting autonomy agent")
    print(f"Adapter: {args.adapter}")
    print(f"Steps: {args.steps}")
    print(f"Config: {args.config}")
    print(f"Reasoning enabled: {config.get('reasoning', {}).get('enabled', False)}")

    run_agent(
        adapter=adapter,
        steps=args.steps,
        config=config,
    )


if __name__ == "__main__":
    main()