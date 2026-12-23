"""Command-line interface for Trim CPU and Mooring GPU docking."""

import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="docking",
        description="Predict small-molecule binding poses in a known protein pocket.",
        epilog="Run docking cpu --help or docking gpu --help for engine options.",
    )
    parser.add_argument("engine", choices=("cpu", "gpu"), help="cpu: Trim; gpu: Mooring (CUDA)")
    parser.add_argument("options", nargs=argparse.REMAINDER, metavar="...")
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        parser.print_help()
        return 0
    command = parser.parse_args(args)
    try:
        if command.engine == "cpu":
            from fixed_dock.refine.__main__ import main as run
        else:
            from fixed_dock.gpu.mooring_cli import main as run
    except ModuleNotFoundError as error:
        parser.error(f"Missing dependency: {error.name}. See docs/installation.md for installation instructions.")
    return run(command.options, prog=f"docking {command.engine}")


if __name__ == "__main__":
    raise SystemExit(main())
