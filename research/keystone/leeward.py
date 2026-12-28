"""Leeward. Does the explicit box-center preference explain missed poses?

Change only its coefficient at ranking time. Observe the same candidate
coordinates on the two sides of each pair, keeping search and correction fixed.
"""

import argparse
from pathlib import Path
import numpy as np
from docking.tributary import chemistry, eddy
from docking.rapids import sluice
from research.rapids import course
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import packet, read_case, read_jobs, run_jobs
from . import anchor, motif, rhythm, views

OFFSET = (3, 4, 5, 8, 9, 10)
NAMES = ("box_offset", "offset_sq", "offset_max", "center_atom_mean", "outer", "inner")
WEIGHTS = {"strong": 1.0, "weak": 0.5, "without": 0.0, "extra": 1.5}


def models(rank, coef):
    if len(rank) != 609 or not np.isfinite(rank).all() or not np.isfinite(coef):
        raise ValueError("Bad energy")
    v = rank.copy()
    v[list(OFFSET)] *= coef
    return v


def predict(job):
    kit, root, row, past, index, weights, out = job
    i = row["id"]
    s = chemistry.prepare(*packet(kit).inputs(i))
    f, g = eddy.Field(s), sluice.Clearance(s)
    a = read_case(root / "rhythm", row)
    x = np.ascontiguousarray(a["x"][:, :609])
    xyz = a["xyz"]
    rank, force = weights
    chosen = [
        views.focus(s, xyz, x @ models(rank["shell-tight"], c), f, g, force, "density")
        for c in WEIGHTS.values()
    ]
    anchor.verify(chosen[0], read_case(root / "dovetail", past)["xyz"][index])
    return course.save(g, out, i, row["fold"], np.stack(chosen))


def run(kit, root, out, workers):
    with Training(kit) as t:
        rows, meta, _ = rhythm.verified(t, root)
        if [meta["names"][i] for i in OFFSET] != ["pose." + n for n in NAMES]:
            raise ValueError("Unknown positional terms")
        prior = load(root / "dovetail/manifest.json")
        base = read_jobs(root / "dovetail")
        params, proof = motif.folds(t, root / "anchor", surface=root / "shoal-fit.json")
        if (
            prior["data"] != t.provenance()
            or prior["jobs_sha256"] != digest(base)
            or [(r["id"], r["fold"]) for r in rows]
            != [(r["id"], r["fold"]) for r in base]
        ):
            raise ValueError("Changed control")
        out.mkdir(exist_ok=False)
        jobs = [
            (kit, root, r, p, prior["names"].index("strong"), params[r["fold"]], out)
            for r, p in zip(rows, base, strict=True)
        ]
        saved = run_jobs(jobs, predict, out, workers)
        if [r["id"] for r in saved] != t.ids:
            raise ValueError("Missing decisions")
        write(
            out / "manifest.json",
            dict(
                source=sha(__file__),
                data=t.provenance(),
                pool=digest(meta),
                control=digest(prior),
                energy=proof,
                settings=WEIGHTS,
                names=list(WEIGHTS),
                parameters={k: 915 for k in WEIGHTS},
                jobs_sha256=digest(saved),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=12)
    run(**vars(p.parse_args()))
