"""Refit the surface score inside ten purged intersections for a second-stage fit.

Do not train a selector for outer fold A on ordinary predictions from fold B.
Those first-stage coefficients might have used the check set of A. The A,B
model excludes both check sets and all cases purged by either split.
"""

import argparse
from pathlib import Path
import numpy as np

from research.quartz import nested
from research.tributary import flint
from research.tributary.kit import Training, digest, sha, load, write
from . import shoal, vault

ENERGY = "shell-tight"


def fit(kit, root, out):
    with Training(kit) as t:
        prior = load(root / "shoal-fit.json")
        if prior["source"] != sha(shoal.__file__) or prior["data"] != t.provenance():
            raise ValueError("Wrong energy fit")
        controls, _, _ = vault.roster(t, root)
        records = {}
        for n in (0, 5):
            batch = nested.Block(t, nested.PAIRS[n : n + 5])
            eq, names, specs, trace = shoal.equations(batch, root, False)
            if (
                names != prior["names"]
                or specs != prior["specs"]
                or trace != prior["inputs"]
            ):
                raise ValueError("Wrong fitting inputs")
            s = specs[ENERGY]
            for k, (a, b) in enumerate(batch.pairs, 1):
                g, h = eq[k]
                score = flint.solve_score(
                    (g, h[:, s["loss"]]), s["penalty"], s["columns"]
                )
                train, predict = batch.folds[k - 1]
                records[f"{a}+{b}"] = dict(
                    fit=digest(train),
                    check=digest(predict),
                    n=len(train),
                    score=score.tolist(),
                )
                print(a, b, len(train), len(predict), flush=True)
        write(
            out,
            dict(
                data=t.provenance(),
                energy=digest(prior),
                which=ENERGY,
                source=sha(__file__),
                forces=controls["nested"],
                records=records,
                sha256=digest(records),
            ),
        )


def verified(t, root):
    controls, _, members = vault.roster(t, root)
    records = load(root / "lattice.json")
    correction, proof = nested.verified(t, controls, root / "intersections.json")
    table = records["records"]
    if (
        records["source"] != sha(__file__)
        or records["data"] != t.provenance()
        or records["which"] != ENERGY
        or records["energy"] != digest(load(root / "shoal-fit.json"))
        or proof != records["forces"]
        or digest(table) != records["sha256"]
        or set(table) != {f"{a}+{b}" for a, b in nested.PAIRS}
    ):
        raise ValueError("Invalid nested model lineage")
    models = {}
    for a, b in nested.PAIRS:
        fit_ids, check = nested.split(t, (a, b))
        r = table[f"{a}+{b}"]
        score = np.asarray(r["score"])
        if (
            r["fit"] != digest(fit_ids)
            or r["check"] != digest(check)
            or r["n"] != len(fit_ids)
            or score.shape != (609,)
            or not np.isfinite(score).all()
        ):
            raise ValueError("Wrong nested surface score")
        models[(a, b)] = (score, correction[(a, b)][1])
    return models, members, digest(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    fit(**vars(p.parse_args()))
