"""Build nested and outer lists of binding modes before measuring their labels."""

import argparse
from pathlib import Path
import numpy as np
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import run_jobs, numeric_save, read_jobs
from . import nested, pools, jasper


def generate(job):
    case, weights, out, control = job
    system, coords, x = pools.inputs(case)
    pocket = system.native()
    xyz, features, domains = [], [], []
    stamps = set()
    for f, (rank, force) in weights.items():
        points, matrix, names = jasper.evaluate(
            system, pocket, coords, x, rank, force, case.heads[0][1]["poses"]
        )
        if f == case.fold:
            from research.tributary.sample import read_case

            match = read_case(case.root / "paired-ring", control)["xyz"][0]
            if not np.array_equal(points[0], match):
                raise ValueError("First orientation does not match Jade")
        stamps.add(digest(names))
        xyz.append(points)
        features.append(matrix)
        domains.extend([f] * len(matrix))
    if len(stamps) != 1:
        raise ValueError("Feature order changed")
    if case.key == control.get("example"):
        write(out / "names.json", names)
    fp = numeric_save(
        out / (case.key + ".npz"),
        xyz=np.concatenate(xyz),
        x=np.concatenate(features),
        outer=np.asarray(domains, dtype=np.int8),
    )
    return dict(
        id=case.key, fold=case.fold, poses=len(domains), columns=stamps.pop(), sha256=fp
    )


def blocks(t):
    allowed = [set(fit) for fit, _ in t.folds]
    return {i: tuple(f for f, ids in enumerate(allowed, 1) if i in ids) for i in t.ids}


def run(kit, root, out, workers):
    from research.tributary.kit import load

    with Training(kit) as t:
        requests, meta = pools.roster(t, root)
        inner, stamp = nested.verified(t, meta, root / "intersections.json")
        control = read_jobs(root / "paired-ring")
        baseline = load(root / "paired-ring/manifest.json")
        if (
            baseline["data"] != t.provenance()
            or digest(control) != baseline["jobs_sha256"]
            or [v["id"] for v in control] != t.ids
        ):
            raise ValueError("Incorrect Jade check poses")
        membership = blocks(t)
        jobs = []
        for r, c in zip(requests, control, strict=True):
            if r.fold in membership[r.key] or c["fold"] != r.fold:
                raise ValueError("Invalid fold")
            candidates = {r.fold: (r.rank, r.force)}
            for outer in membership[r.key]:
                key = tuple(sorted((outer, r.fold)))
                candidates[outer] = inner[key]
            jobs.append((r, candidates, out, dict(**c, example=t.ids[0])))
        out.mkdir(exist_ok=False)
        rows = run_jobs(jobs, generate, out, workers)
        names = load(out / "names.json")
        if [item["id"] for item in rows] != t.ids or any(
            r["columns"] != digest(names) for r in rows
        ):
            raise ValueError("Different columns")
        write(
            out / "manifest.json",
            dict(
                **meta,
                names=names,
                source=sha(__file__),
                method=sha(jasper.__file__),
                nested=stamp,
                membership=digest(membership),
                jobs_sha256=digest(rows),
            ),
        )
        print(len(names), "selector coefficients,", len(names) + 679, "total")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=12)
    run(**vars(p.parse_args()))
