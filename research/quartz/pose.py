"""Time a complete box-only prediction using one frozen training-fold fit."""

import argparse
from functools import lru_cache
from pathlib import Path
import json
import numpy as np

from docking.rapids import cairn
from docking.tributary import chemistry, observables, output
from . import budgets


def predict(profile, paths, model):
    coefficients = json.loads(model.read_bytes())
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

    @lru_cache(maxsize=len(budgets.SEARCH))
    def search(name):
        pool = pocket.search(**budgets.SEARCH[name])
        measurements, _ = observables.measure(pocket, pool)
        return pool["xyz"], cairn.reduce_pairs(measurements)

    pose = budgets.Run(system, search, rank, force).predict(profile)
    return output.as_sdf(system.mol, pose, engine="jade")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=budgets.PROFILES)
    p.add_argument("model", type=Path)
    p.add_argument("inputs", type=Path, nargs=3, metavar="INPUT")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    sdf = predict(a.profile, a.inputs, a.model)
    with a.out.open("x") as f:
        f.write(sdf)
