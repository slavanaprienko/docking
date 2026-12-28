"""Compare three orderings on the same 48 poses before and after the same motion.

No experimental pose is read here. The shortlist evaluator looks for a valid
hit only after this program has fixed all positions and their order.
"""

import argparse
from pathlib import Path
import numpy as np

from docking.rapids import ford, sluice, wick
from docking.tributary import eddy
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import run_jobs, numeric_save, read_case, read_jobs
from . import pools, funnel


def select(modes):
    u = modes.expected(1.05, 2.5)
    return dict(
        score=np.arange(min(9, len(u))),
        support=np.argsort(-u, kind="stable")[:9],
        distinct=funnel.distinct(u, modes.d2),
    )


def prepare(job):
    req, out, previous = job
    system, xyz, x = pools.inputs(req)
    modes = ford.Modes.select(system, xyz, x @ req.rank)
    indices = select(modes)
    union = np.unique(np.concatenate(list(indices.values())))
    field = eddy.Field(system)
    guard = sluice.Clearance(system)

    def refine(j):
        avg = modes.mean(system, j, 1.25, 2.0)
        trial = field.step(avg, req.force, 1.0)
        return wick.ease(system, guard.retract(trial, 0.80), guard)

    refined = np.stack([refine(i) for i in union])
    table = {key: np.searchsorted(union, ids).tolist() for key, ids in indices.items()}
    old = read_case(req.root / "jasper", previous)
    known = old["xyz"][old["outer"] == req.fold]
    if previous["id"] != req.key or not np.array_equal(
        known, refined[table["distinct"]]
    ):
        raise ValueError("Inconsistent Jasper coordinates")
    positions = np.concatenate([modes.points[union], refined])
    fp = numeric_save(out / (req.key + ".npz"), xyz=positions)
    return dict(id=req.key, fold=req.fold, poses=len(positions), table=table, sha256=fp)


def run(kit, root, out, workers):
    with Training(kit) as t:
        jobs, meta = pools.roster(t, root)
        previous = read_jobs(root / "jasper")
        out.mkdir(exist_ok=False)
        rows = run_jobs(
            [(r, out, p) for r, p in zip(jobs, previous, strict=True)],
            prepare,
            out,
            workers,
        )
        if [r["id"] for r in rows] != t.ids:
            raise ValueError("Incomplete comparison")
        write(
            out / "manifest.json",
            dict(
                **meta,
                source=sha(__file__),
                selectors=sha(funnel.__file__),
                jobs_sha256=digest(rows),
                matches=digest(previous),
                role="training_shortlists",
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=12)
    run(**vars(p.parse_args()))
