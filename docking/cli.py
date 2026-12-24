"""Command-line interface for Trim CPU and Mooring GPU docking."""

import argparse
import sys

from docking import __version__


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="docking",
        description="Predict small-molecule binding poses in a known protein pocket.",
        epilog="Run docking cpu --help or docking gpu --help for engine options. Use docking profiles for CPU benchmarks.",
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    parser.add_argument("engine", choices=("cpu", "gpu", "profiles"),
                        help="Run Trim on a CPU, run Mooring on CUDA or compare CPU profiles")
    parser.add_argument("options", nargs=argparse.REMAINDER, metavar="...")
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        parser.print_help()
        return 0
    command = parser.parse_args(args)
    try:
        if command.engine == "profiles":
            from benchmarks.pareto.presets import main as show
            return show(command.options)
        if command.engine == "cpu":
            from docking.refine.__main__ import main as run
        else:
            from docking.gpu.mooring_cli import main as run
    except ModuleNotFoundError as error:
        parser.error(f"Missing dependency: {error.name}. See docs/installation.md for installation instructions.")
    return run(command.options, prog=f"docking {command.engine}")


if __name__ == "__main__":
    raise SystemExit(main())
