"""Shunt. Isolate the inputs to the two already fitted 521-parameter equations.

No fitting or score-based policy choice happens here. The three knockout
conditions diagnose reliance on each set of terms, without replacing missing
terms via a refit. All strategies retain the original fallback criterion.
"""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks.pareto.stage import sha

from .fields import CHARGE, HYDROGEN, names
from .sample import PARTS


FULL = "recalibrated_combined"
SIMPLE = "recalibrated_network"
CONTROLS = ("meridian", "recalibrated", SIMPLE, FULL)
SWAPS = {
    "fixed": ("amber", "flipped"),
    "no_flips": ("titrate", "oriented"),
    "initial_h": ("titrate", "built"),
    "initial_both": ("amber", "built"),
}
DISABLE = {
    "without_charges": (True, False),
    "without_hydrogen": (False, True),
    "without_both": (True, True),
}
METHODS = (*CONTROLS, *SWAPS, "simple_initial", *DISABLE)
COMPARISONS = (
    ("meridian", FULL),
    ("recalibrated", FULL),
    (SIMPLE, FULL),
    *((k, FULL) for k in (*SWAPS, *DISABLE)),
    ("simple_initial", SIMPLE),
    ("initial_both", "fixed"),
    ("initial_both", "initial_h"),
    ("initial_h", "no_flips"),
)


def route(equation, groups):
    """Replace only the inputs. Each column retains its original meaning."""
    columns = names(PARTS)
    take = names(groups)
    old = [columns[i] for i in equation.columns]
    if (
        equation.contact is None
        or [k.split(".", 1)[1] for k in old] != [k.split(".", 1)[1] for k in take]
        or len(take) != len(CHARGE) + len(HYDROGEN)
    ):
        raise ValueError("Changed the meaning of a term")
    required = {PARTS.index(k) for k in groups}.union(equation.needs)
    return replace(
        equation,
        columns=tuple(columns.index(k) for k in take),
        needs=tuple(sorted(required)),
    )


def equations(original):
    out = {k: original[k] for k in CONTROLS if k != "meridian"}
    base = original[FULL]
    for k, groups in SWAPS.items():
        out[k] = route(base, groups)
    out["simple_initial"] = route(original[SIMPLE], ("amber", "built"))
    for k, (charge, hydrogen) in DISABLE.items():
        weights = base.residual.copy()
        if charge:
            weights[: len(CHARGE)] = 0
        if hydrogen:
            weights[len(CHARGE) :] = 0
        out[k] = replace(base, residual=weights)
    if tuple(out) != METHODS[1:] or np.any(out["without_both"].residual):
        raise ValueError("Incomplete attribution")
    return out


def predictions(folder, name):
    path = folder / "first.sha"
    if (folder / "seal.sha").read_text().split() != [sha(path), path.name]:
        raise ValueError("Invalid first-pose manifest")
    keep = {}
    for line in path.read_text().splitlines():
        digest, filename = line.split("  ", 1)
        p = Path(filename)
        if p.suffix != ".sdf" or p.parent.name not in CONTROLS:
            continue
        key = p.relative_to(name)
        if key in keep or len(key.parts) != 3 or len(bytes.fromhex(digest)) != 32:
            raise ValueError("Invalid or repeated prediction")
        keep[key] = digest
    return keep


def check(original, repeated):
    baseline = predictions(original, "fields")
    if baseline != predictions(repeated, "shunt"):
        raise ValueError("Different control SDFs")
    cases = {(p.parts[0], p.stem) for p in baseline}
    if len(cases) != 2772 or len(baseline) != len(cases) * len(CONTROLS):
        raise ValueError("Missing replicated controls")
    print(len(baseline), "matching SDFs in the four repeated controls")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("fields", type=Path)
    parser.add_argument("shunt", type=Path)
    args = parser.parse_args()
    check(args.fields, args.shunt)
