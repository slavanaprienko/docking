"""Run a measured Plumbline configuration on a new query.

The named settings are ordinary docking arguments. This entry point reads
the specified input molecules and frozen coefficients only. Its tests match
each configuration to the corresponding record in the timing study.
"""

from argparse import ArgumentParser
from pathlib import Path
import sys

from docking.plumbline.__main__ import add_inputs, add_settings, run

WEIGHTS = Path(__file__).resolve().parent / "weights"
FLEX = ("--basin", "mode", "--flexible")
DRIFT = (*FLEX, "--drift")
MIXED = ("--sampling", "mixed")
HALF = (*MIXED, "--budget", "half")
GRIDS = (*HALF, "--spacing", "0.60", *DRIFT)
REACH = (*MIXED, "--basin", "medoid", "--flexible", "--drift")
THREE = (*GRIDS, "--current", "unbiased")
PROTECT = ("--cofactors", "--strain-guard")
MECHANICS = ("--fraction", "0")

# Name, contact equation and remaining settings. The common force field, when
# present, is used for two steps. No per-target choices enter this list.
PROFILES = {
    "core": ("core",),
    "full": ("full",),
    "skiff": ("skiff", "--basin", "equal"),
    "rigid": ("wake", "--basin", "mode"),
    "flexible": ("wake", *FLEX),
    "rings": ("wake", "--sampling", "rings", *FLEX),
    "mixed": ("wake", *MIXED, *FLEX),
    "caravel": ("caravel", *MIXED, *FLEX),
    "hybrid": ("caravel", *GRIDS),
    "twin": ("caravel", *HALF, "--shortlist", "128", *DRIFT),
    "shoal": ("caravel", "--spacing", "0.60", "--shortlist", "384", *DRIFT),
    "reach": ("caravel", *REACH),
    "shroud": ("caravel", *MIXED, *FLEX, "--strain-guard"),
    "tack": ("tack", *GRIDS),
    "safeguard": ("tack", *GRIDS, "--strain-guard"),
    "steered": ("tack", *GRIDS, "--current", "shifted"),
    "dory": ("dory",),
    "sail": ("dory", "--sampling", "rings", *DRIFT, *PROTECT),
    "launch": ("skiff", "--sampling", "rings", "--basin", "equal"),
    "schooner": ("wake", "--sampling", "rings", *DRIFT, *PROTECT),
    "harbor": ("caravel", *REACH, *PROTECT),
    "mantle": ("nacre", *GRIDS),
    "nacre": ("nacre", *THREE),
    "reef": ("nacre", *THREE, "--cofactors"),
    "lagoon": ("nacre", *THREE, *PROTECT),
    "jetty": ("jetty", *THREE),
    "pennant": ("pennant", *GRIDS, *MECHANICS),
    "jib": ("jib", *GRIDS, *MECHANICS),
    "triple": ("tack", *THREE),
    "cove": ("cove", *THREE),
    "sound": ("cove", *THREE, *PROTECT),
    "jibwind": ("jib", *THREE, *MECHANICS),
    "jibwall": ("jib", *THREE, *MECHANICS, *PROTECT),
    "lugsail": ("lugsail", *THREE),
    "lugwall": ("lugsail", *THREE, *PROTECT),
    "sprit": ("sprit", "--sampling", "rings", "--basin", "mode"),
    "davit": ("davit", "--sampling", "rings", "--basin", "mode", *PROTECT),
    "barque": ("meniscus", *GRIDS, *PROTECT),
    "meniscus": ("meniscus", *THREE, *PROTECT),
    "lanyard": ("lanyard", *THREE, *PROTECT),
    "sandbar": ("sandbar", *THREE, *PROTECT),
}
# Leyden also needs a receptor field cache and a separate nomination equation.
MEASURED = (*PROFILES, "leyden")


def settings(name, namespace=None):
    model, *args = PROFILES[name]
    flags = ["--weights", str(WEIGHTS / (model + ".json")), *args]
    if "--flexible" in args or name == "rigid":
        force = "voyage-force.json" if name == "sandbar" else "force.json"
        flags.extend(("--force", str(WEIGHTS / force), "--steps", "2"))
    p = ArgumentParser(allow_abbrev=False)
    add_settings(p)
    return p.parse_args(flags, namespace=namespace)


def main(argv=None, *, prog=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("leyden", "prepare"):
        from docking.plumbline.leyden import main as leyden

        return leyden(argv, prog=prog)
    p = ArgumentParser(
        prog=prog,
        description="Dock one query in a numerical search box on one CPU thread. "
        "Supply a receptor, a ligand and the center and dimensions in ångströms.",
        epilog="Run 'plumbline prepare --help' to reuse a receptor with Leyden. "
        "Other profiles include " + ", ".join(sorted(PROFILES)) + ".",
        allow_abbrev=False,
    )
    p.add_argument(
        "profile",
        metavar="PROFILE",
        choices=sorted(PROFILES),
        help="Start with leyden for accuracy, lugwall for speed or sprit for a small score",
    )
    p.add_argument(
        "--modes",
        type=int,
        choices=range(1, 10),
        default=9,
        help="Maximum poses to write in rank order (default 9)",
    )
    add_inputs(p)
    args = p.parse_args(argv)
    try:
        run(settings(args.profile, args))
    except (OSError, RuntimeError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
