# tools/run_demo.py

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_CONFIG = Path("config/demo_reasoning.yaml")
DEFAULT_STEPS = 120
DEFAULT_ADAPTER = "mock"


def run_command(command: list[str]) -> int:
    print("\nRunning:")
    print(" ".join(command))
    print()

    completed = subprocess.run(command, check=False)
    return completed.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the autonomy agent demo and summarize the latest log.",
    )

    parser.add_argument(
        "--adapter",
        default=DEFAULT_ADAPTER,
        help="Adapter to use. Default: mock",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help=f"Number of agent steps. Default: {DEFAULT_STEPS}",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Config file. Default: {DEFAULT_CONFIG}",
    )

    parser.add_argument(
        "--skip-summary",
        action="store_true",
        help="Run the demo without printing the summary.",
    )

    parser.add_argument(
        "--export-csv",
        action="store_true",
        help="Export the latest run log to CSV after the demo.",
    )

    parser.add_argument(
        "--replay",
        action="store_true",
        help="Replay the latest run after the summary.",
    )

    parser.add_argument(
        "--replay-delay",
        type=float,
        default=0.0,
        help="Delay in seconds between replayed steps. Default: 0.0",
    )

    parser.add_argument(
        "--replay-compact",
        action="store_true",
        help="Use compact one-line replay output.",
    )

    args = parser.parse_args()

    if not args.config.exists():
        print(f"Config file not found: {args.config}", file=sys.stderr)
        sys.exit(1)

    demo_command = [
        sys.executable,
        "main.py",
        "--adapter",
        args.adapter,
        "--steps",
        str(args.steps),
        "--config",
        str(args.config),
    ]

    demo_return_code = run_command(demo_command)

    if demo_return_code != 0:
        print(
            f"Demo failed with exit code {demo_return_code}",
            file=sys.stderr,
        )
        sys.exit(demo_return_code)

    if not args.skip_summary:
        summary_command = [
            sys.executable,
            "tools/summarize_run.py",
        ]

        summary_return_code = run_command(summary_command)

        if summary_return_code != 0:
            print(
                f"Summary failed with exit code {summary_return_code}",
                file=sys.stderr,
            )
            sys.exit(summary_return_code)

    if args.export_csv:
        csv_command = [
            sys.executable,
            "tools/export_run_csv.py",
        ]

        csv_return_code = run_command(csv_command)

        if csv_return_code != 0:
            print(
                f"CSV export failed with exit code {csv_return_code}",
                file=sys.stderr,
            )
            sys.exit(csv_return_code)

    # NOTE: this block was previously indented INSIDE "if args.export_csv:",
    # so --replay silently did nothing unless --export-csv was also passed.
    # Replay is independent of CSV export. Flags settled as --delay/--compact
    # to match the real tools/replay_run.py.
    if args.replay:
        replay_command = [
            sys.executable,
            "tools/replay_run.py",
            "--delay",
            str(args.replay_delay),
        ]

        if args.replay_compact:
            replay_command.append("--compact")

        replay_return_code = run_command(replay_command)

        if replay_return_code != 0:
            print(
                f"Replay failed with exit code {replay_return_code}",
                file=sys.stderr,
            )
            sys.exit(replay_return_code)


if __name__ == "__main__":
    main()