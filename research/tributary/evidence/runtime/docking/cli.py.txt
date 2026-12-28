"""Command-line interface for the CPU and GPU docking engines."""

import argparse
import sys

from docking import __version__


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="docking",
        description="Predict small-molecule binding poses in a known protein pocket.",
        epilog="Use rill, flint or canopy for the Headwaters CPU study. Run docking cpu --help for Trim, docking gpu --help for Mooring or "
               "docking plumbline --help for box-only CPU docking. Use docking profiles for Trim measurements.",
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    parser.add_argument("engine", choices=("rill", "flint", "canopy", "plumbline", "cpu", "gpu", "profiles"),
                        help="Choose a docking engine or compare Trim profiles")
    parser.add_argument("options", nargs=argparse.REMAINDER, metavar="...")
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        parser.print_help()
        return 0
    command = parser.parse_args(args)
    try:
        if command.engine in ("rill", "flint", "canopy"):
            from docking.tributary.cli import main as study
            return study(command.options, engine=command.engine)
        if command.engine == "profiles":
            from benchmarks.trim.profiles import main as show
            return show(command.options)
        if command.engine == "plumbline":
            from benchmarks.plumbline.__main__ import main as run
        elif command.engine == "cpu":
            from docking.refine.__main__ import main as run
        else:
            from docking.gpu.mooring_cli import main as run
    except ModuleNotFoundError as error:
        parser.error(f"Missing dependency: {error.name}. See docs/installation.md for installation instructions.")
    return run(command.options, prog=f"docking {command.engine}")


if __name__ == "__main__":
    raise SystemExit(main())
