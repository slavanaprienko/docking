"""Build fresh lists with a nested surface score, then check the control winner."""

import argparse
from pathlib import Path

import numpy as np
from docking.keystone import tandem
from research.tributary.kit import Training, sha, digest, load, write
from research.tributary.sample import read_case, read_jobs, numeric_save, run_jobs
from . import lattice, dovetail, anchor


def generate(job):
    desc, models, original, chosen, example, out = job
    req = desc[0]
    system, xyz, x, origin, field, guard = dovetail.inputs(desc)
    pocket = system.native()
    columns = None
    positions = []
    matrix = []
    domains = []
    first = read_case(req.root / "dovetail", original)["xyz"][chosen]
    for k, (energy, force) in models.items():
        fixed, features, terms = tandem.table(
            system, pocket, field, guard, xyz, x, origin, energy, force
        )
        if k == req.fold:
            anchor.verify(fixed[0], first)
        if columns is not None and columns != terms:
            raise ValueError("Inconsistent columns")
        columns = terms
        positions.append(fixed)
        matrix.append(features)
        domains.extend([k] * len(fixed))
    if req.key == example:
        write(out / "names.json", columns)
    stamp = numeric_save(
        out / (req.key + ".npz"),
        xyz=np.concatenate(positions),
        x=np.concatenate(matrix),
        outer=np.asarray(domains, dtype=np.int8),
    )
    return dict(
        id=req.key,
        fold=req.fold,
        poses=len(domains),
        columns=digest(columns),
        sha256=stamp,
    )


def run(kit, root, out, workers):
    with Training(kit) as t:
        data, meta, _ = dovetail.sources(t, root)
        inner, members, stamp = lattice.verified(t, root)
        control = load(root / "dovetail/manifest.json")
        rows = read_jobs(root / "dovetail")
        if (
            control["data"] != t.provenance()
            or digest(rows) != control["jobs_sha256"]
            or control["source"] != sha(dovetail.__file__)
            or control["raw"] != meta["raw"]
            or [r["id"] for r in rows] != t.ids
        ):
            raise ValueError("Unverified Dovetail choices")
        at = control["names"].index("strong")
        tasks = []
        for args, c in zip(data, rows, strict=True):
            r = args[0]
            if r.fold != c["fold"] or c["id"] != r.key or r.fold in members[r.key]:
                raise ValueError("Incorrect row")
            fits = {r.fold: (args[4][lattice.ENERGY], r.force)}
            for outer in members[r.key]:
                fits[outer] = inner[tuple(sorted((r.fold, outer)))]
            tasks.append((args, fits, c, at, t.ids[0], out))
        out.mkdir(exist_ok=False)
        jobs = run_jobs(tasks, generate, out, workers)
        names = load(out / "names.json")
        if [r["id"] for r in jobs] != t.ids or any(
            r["columns"] != digest(names) for r in jobs
        ):
            raise ValueError("Incomplete or inconsistent records")
        write(
            out / "manifest.json",
            dict(
                **meta,
                control=digest(control),
                nested=stamp,
                membership=digest(members),
                source=sha(__file__),
                method=sha(tandem.__file__),
                orientation=sha(tandem.dovetail.__file__),
                names=names,
                jobs_sha256=digest(jobs),
            ),
        )
        print(
            len(names),
            "terms",
            sum(r["poses"] for r in jobs),
            "refined alternatives",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=8)
    run(**vars(p.parse_args()))
