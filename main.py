import argparse

from adapters.mock_adapter import MockAdapter
from agent.config import load_config
from agent.main_loop import run_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomy agent runner")
    parser.add_argument(
        "--adapter",
        default="mock",
        choices=["mock"],
        help="Simulator adapter to use",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=150,
        help="Number of simulation steps to run",
    )
    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Path to config YAML file",
    )

    args = parser.parse_args()
    config = load_config(args.config)

    if args.adapter == "mock":
        adapter = MockAdapter(config=config)
    else:
        raise ValueError(f"Unsupported adapter: {args.adapter}")

    run_agent(adapter=adapter, steps=args.steps, config=config)


if __name__ == "__main__":
    main()