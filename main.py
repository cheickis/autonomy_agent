import argparse

from adapters.mock_adapter import MockAdapter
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

    args = parser.parse_args()

    if args.adapter == "mock":
        adapter = MockAdapter()
    else:
        raise ValueError(f"Unsupported adapter: {args.adapter}")

    run_agent(adapter=adapter, steps=args.steps)


if __name__ == "__main__":
    main()