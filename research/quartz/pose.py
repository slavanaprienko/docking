"""Time a complete box-only prediction using one frozen training-fold fit."""

import argparse
from functools import lru_cache
from pathlib import Path
import json
import numpy as np

from docking.rapids import cairn
from docking.tributary import chemistry, observables, output
from . import budgets, chorus

MULTI = ("support", "parts", "movement", "after", "jasper", "shrink")
PAIRED = ("tack", "duel", "second")
SELECTORS = MULTI + PAIRED
PROFILES = tuple(dict.fromkeys((*budgets.PROFILES, *chorus.METHODS, *SELECTORS)))


def predict(profile, paths, model):
    coefficients = json.loads(model.read_bytes())
    fitted = coefficients.pop("selector", None)
    if (profile in SELECTORS) != (fitted is not None):
        raise ValueError("Missing or unexpected orientation selector")
    rank, force = (np.asarray(coefficients[k], dtype=float) for k in ("score", "force"))
    if (
        set(coefficients) != {"score", "force"}
        or rank.shape != (373,)
        or force.shape != (306,)
        or not (np.isfinite(rank).all() and np.isfinite(force).all())
    ):
        raise ValueError("Expected a 679-coefficient training fold fit")
    system = chemistry.prepare(*(path.read_bytes() for path in paths))
    pocket = system.native()

    specs = {**budgets.SEARCH, **chorus.SEARCH}

    @lru_cache(maxsize=len(specs))
    def search(name):
        pool = pocket.search(**specs[name])
        measurements, _ = observables.measure(pocket, pool)
        return pool["xyz"], cairn.reduce_pairs(measurements)

    if profile in budgets.PROFILES:
        pose = budgets.Run(system, search, rank, force).predict(profile)
    elif profile in chorus.METHODS:
        names = list(chorus.SEARCH)
        if profile == "trio":
            names = names[:3]
        parts = chorus.partition([search(n) for n in names], rank)
        pose = chorus.Panel(system, parts, force).predict(profile)
    elif profile in SELECTORS:
        from . import jasper, selector

        a, x = search("first")
        b, y = search("reach")
        points, features, names = jasper.evaluate(
            system,
            pocket,
            np.concatenate((a, b)),
            np.concatenate((x, y)),
            rank,
            force,
            len(a),
        )
        if profile in PAIRED:
            from . import duel

            index = duel.decision(features, names, fitted, profile)
        else:
            index = selector.choice(features, names, {"coefficients": fitted})
        pose = points[index]
    else:
        raise ValueError("Unknown profile")
    return output.as_sdf(system.mol, pose, engine="jade")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=PROFILES)
    p.add_argument("model", type=Path)
    p.add_argument("inputs", type=Path, nargs=3, metavar="INPUT")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    sdf = predict(a.profile, a.inputs, a.model)
    with a.out.open("x") as f:
        f.write(sdf)
