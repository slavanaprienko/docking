"""Fit Jade exactly on intersections of purged folds, for a second-stage selector.

An outer fit must never use the usual out-of-fold predictions as training
features. Their models may have seen the outer check cases. To represent a
training example from fold b inside outer fold a, use only the intersection
of fit(a) and fit(b). The ten unordered pairs suffice for all five rounds.
"""

from dataclasses import dataclass
from itertools import combinations
import argparse
from pathlib import Path

import numpy as np

from research.tributary.kit import Training, digest, load, sha, write

PAIRS = tuple(combinations(range(1, 6), 2))


def split(t, pair):
    a, b = pair
    if pair not in PAIRS:
        raise ValueError("Expected two distinct, ordered folds")
    x, y = t.folds[a - 1], t.folds[b - 1]
    allowed = set(x[0]) & set(y[0])
    check = (set(y[1]) & set(x[0])) | (set(x[1]) & set(y[0]))
    if allowed & check or not allowed or not check:
        raise ValueError("Invalid intersection")
    return ([i for i in t.ids if i in allowed], [i for i in t.ids if i in check])


@dataclass
class Block:
    """Reuse the five-way sufficient-statistics routines with five intersections."""

    train: Training
    pairs: tuple

    def __post_init__(self):
        if len(self.pairs) != 5:
            raise ValueError("Expected five simultaneous fitting sets")
        self.folds = [split(self.train, p) for p in self.pairs]
        self.ids = self.train.ids
        self.data = self.train.data

    def provenance(self):
        # Unfitted search and per-pose label tables belong to the original kit.
        return self.train.provenance()


def fit(kit, root, out, workers):
    from research.rapids import loom
    from research.tributary import eddy
    from research.tributary.sample import validate_store
    from . import pools

    with Training(kit) as t:
        s, rows = validate_store(root / "first", t)
        if s["fitted"]:
            raise ValueError("Unfitted first search required")
        examples, source = loom.join(t, [root / "reach"], False)
        coordinates = [digest([r["sha256"] for r in rows]), source[0]["coordinates"]]
        expected = load(Path(__file__).parents[1] / "rapids/evidence/selection.json")
        if coordinates != expected["coordinates"]:
            raise ValueError("Training coordinates changed")
        records = {}
        for start in (0, 5):
            block = Block(t, PAIRS[start : start + 5])
            rank = loom.fit_one(block, examples, loom.check_modes([pools.JADE])[0])
            force = eddy.normal_equations(kit, block, root / "first", workers)
            for k, (a, b) in enumerate(block.pairs, 1):
                allowed, check = block.folds[k - 1]
                records[f"{a}+{b}"] = dict(
                    fit=digest(allowed),
                    check=digest(check),
                    n=len(allowed),
                    rank=rank[k].tolist(),
                    force=eddy.fit(force[k], 0.02).tolist(),
                )
                print(a, b, len(allowed), len(check), flush=True)
        write(
            out,
            dict(
                data=t.provenance(),
                source=sha(__file__),
                coordinates=coordinates,
                method=pools.JADE,
                inputs=[digest(s), source[0]],
                fields=records,
                sha256=digest(records),
            ),
        )


def verified(t, meta, path):
    from . import pools

    doc = load(path)
    rows = doc["fields"]
    if (
        doc["data"] != t.provenance()
        or doc["source"] != sha(__file__)
        or doc["method"] != pools.JADE
        or doc["sha256"] != digest(rows)
        or doc["coordinates"] != [meta["pools"][p]["coordinates"] for p in pools.POOLS]
        or doc["inputs"][0] != meta["pools"]["first"]["search"]
        or doc["inputs"][1]["features"] != meta["pools"]["reach"]["features"]
        or set(rows) != {f"{a}+{b}" for a, b in PAIRS}
    ):
        raise ValueError("Different nested fits")
    models = {}
    for a, b in PAIRS:
        r = rows[f"{a}+{b}"]
        fit, check = split(t, (a, b))
        if (
            r["fit"] != digest(fit)
            or r["check"] != digest(check)
            or r["n"] != len(fit)
            or len(r["rank"]) != 373
            or len(r["force"]) != 306
            or not np.isfinite(r["rank"] + r["force"]).all()
        ):
            raise ValueError("Invalid nested parameters")
        models[(a, b)] = (np.asarray(r["rank"]), np.asarray(r["force"]))
    return models, digest(doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=8)
    fit(**vars(p.parse_args()))
