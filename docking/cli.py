"""Command-line interface for the CPU and GPU docking engines."""

import argparse
import sys

from docking import __version__


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="docking",
        description="Predict small-molecule binding poses in a known protein pocket.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "  docking saros --help       Compare alternative ligand conformers in a box\n"
            "  docking truss --help       One pose from six CPU searches in a box\n"
            "  docking jade --help        Faster single-pose CPU docking in a box\n"
            "  docking cpu --help         Trim for libraries or reference-guided docking\n"
            "  docking plumbline --help   Up to nine ranked poses on CPU\n"
            "  docking gpu --help         Mooring on NVIDIA GPUs\n"
            "  docking profiles           Compare Trim profiles\n\n"
            "Headwaters controls include rill, flint and canopy."
        ),
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    parser.add_argument("engine", choices=("saros", "truss", "jade", "cpu", "plumbline", "gpu", "profiles", "rill", "flint", "canopy"),
                        help="Choose a docking engine or compare Trim profiles")
    parser.add_argument("options", nargs=argparse.REMAINDER, metavar="...")
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        parser.print_help()
        return 0
    command = parser.parse_args(args)
    try:
        if command.engine in ("saros", "truss"):
            # Run the exact evaluated entry point. Its thread limits must apply
            # before loading NumPy and RDKit, even in an embedding process.
            from pathlib import Path
            import subprocess
            entry = Path(__file__).resolve().parents[1] / "bin" / command.engine
            return subprocess.call([sys.executable, "-B", str(entry), *command.options])
        if command.engine == "jade":
            from docking.rapids.__main__ import main as jade
            return jade(command.options)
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
