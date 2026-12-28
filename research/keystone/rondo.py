"""Separate evidence from each starting geometry without new fitted parameters."""

import argparse
from pathlib import Path
import numpy as np
from docking.keystone import rondo
from docking.tributary import eddy, chemistry
from docking.rapids import sluice
from research.rapids import course
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import packet, read_jobs, read_case, run_jobs
from . import anchor, canopy, crown, motif, rhythm, views

GROUPS = ("original", "long", "six")


def predict(job):
    kit, root, a, b, rec, pos, model, out = job
    s = chemistry.prepare(*packet(kit).inputs(a["id"]))
    xyz, design, origin = crown.read(root, a, b)
    ref = read_case(root / "crown", rec)["xyz"]
    rank, force = model
    f, g = eddy.Field(s), sluice.Clearance(s)
    picked = []
    for group, idx in zip(GROUPS, pos, strict=True):
        use = np.isin(origin, [crown.SEARCHES.index(n) for n in crown.GROUPS[group]])
        z = np.ascontiguousarray(design[use]) @ rank["shell-tight"]
        base, _ = motif.choose(s, f, g, force, xyz[use], z)
        anchor.verify(base, ref[idx])
        picked.append(base)
        modes, regions = rondo.regions(s, xyz[use], z, origin[use])
        cache = {}
        for i in regions.values():
            if i not in cache:
                x = modes.mean(s, i, 1.25, 2.0)
                cache[i] = views.finish(s, f, g, force, x)
            picked.append(cache[i])
    return course.save(g, out, a["id"], a["fold"], np.stack(picked))


def run(kit, root, out, workers):
    with Training(kit) as t:
        rows, old, _ = rhythm.verified(t, root)
        extra, new = canopy.verified(t, root)
        fold, trace = motif.folds(t, root / "anchor", surface=root / "shoal-fit.json")
        ref = load(root / "crown/manifest.json")
        prior = read_jobs(root / "crown")
        if (
            ref["source"] != sha(crown.__file__)
            or ref["data"] != t.provenance()
            or ref["terms"] != trace
            or ref["pools"] != [digest(old), digest(new)]
            or ref["jobs_sha256"] != digest(prior)
            or [(r["id"], r["fold"]) for r in rows]
            != [(r["id"], r["fold"]) for r in prior]
        ):
            raise ValueError("Inconsistent search lineage")
        pos = [ref["names"].index("surface-" + n) for n in GROUPS]
        tasks = [
            (kit, root, a, b, c, pos, fold[a["fold"]], out)
            for a, b, c in zip(rows, extra, prior, strict=True)
        ]
        out.mkdir(exist_ok=False)
        jobs = run_jobs(tasks, predict, out, workers)
        names = [
            f"{group}-{mode}" for group in GROUPS for mode in ("control", *rondo.STYLES)
        ]
        if [r["id"] for r in jobs] != t.ids or any(
            r["poses"] != len(names) for r in jobs
        ):
            raise ValueError("Incomplete predictions")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                method=sha(rondo.__file__),
                control=digest(ref),
                names=names,
                parameters={k: 915 for k in names},
                jobs_sha256=digest(jobs),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("kit", "root", "out"):
        p.add_argument(a, type=Path)
    p.add_argument("--workers", type=int, default=10)
    run(**vars(p.parse_args()))
