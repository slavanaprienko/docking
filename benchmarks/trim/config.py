"""Shared names for measured settings. No chemistry or ML imports here."""

from pathlib import Path

from benchmarks.pareto.run import PATHS, recipe
from benchmarks.pareto.stage import PANELS
from benchmarks.pareto.study import FAMILIES

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
CONTROLS = ("GNINA default", "GNINA fast", "AutoDock Vina", "QuickVina 2", "smina")
DEFAULTS = ("s32", "q8", "n4", "w1")
SUFFIX = "-box"
BOX = "Box only"
REFERENCE = "Reference when available"
PANELS_BY_NAME = {
    "main": "All cases",
    "occupied": "Cross-docks with a reference ligand",
    "cross": "All cross-docks",
    "original": "Original cases",
    "added": "Added cases",
    "apo": "Astex apo",
    "flexible": "Reference available, at least four rotatable bonds",
    "less-flexible": "Reference available, zero to three rotatable bonds",
    "unique": "One case per distinct input",
    "posex-added-human": "PoseX-CD additions, human",
    "posex-added-nonhuman": "PoseX-CD additions, nonhuman",
    **{f + "-combined": FAMILIES[f] for f in ("posex", "wierbowski", "tide")},
    **{
        p: FAMILIES[p.removesuffix("-added")]
        + (" additions" if p.endswith("-added") else " original" if p + "-added" in PANELS else "")
        for p in PANELS
    },
}
BY_FAMILY = tuple(f + "-combined" if f + "-added" in PANELS else f for f in FAMILIES)
PRESETS = tuple(code + mode for mode in ("", SUFFIX) for code in DEFAULTS)


def is_trim(key):
    return key not in CONTROLS


def name(key):
    if not is_trim(key):
        return key
    profile, _, _ = recipe(key)
    if profile not in PATHS.values():
        raise ValueError("Expected a current Trim profile")
    return "Trim " + profile.title()


def mode(key):
    return BOX if not is_trim(key) or key.endswith(SUFFIX) else REFERENCE


def fraction(key):
    divisor = int(key.removesuffix(SUFFIX)[1:])
    return "full" if divisor == 1 else f"1/{divisor}"


def flags(key):
    profile, budget, box = recipe(key)
    return (
        f"--profile {profile} --search-budget {budget}"
        + (" --box-only" if box else "")
        + " --threads 1 --modes 9"
    )


def title(key):
    if not is_trim(key):
        return key
    return f"{name(key)} {fraction(key)} · " + ("box" if key.endswith(SUFFIX) else "reference")
