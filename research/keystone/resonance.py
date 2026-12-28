"""Measure local stability on the ten inner and five outer fitted pose lists."""

import argparse
from pathlib import Path
import numpy as np
from docking.tributary import chemistry
from docking.keystone import resonance
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import packet, read_case, numeric_save, run_jobs
from . import lattice, motif, braid


def calculate(job):
    kit, folder, row, fields, out = job
    i = row["id"]
    system = chemistry.prepare(*packet(kit).inputs(i))
    pocket = system.native()
    buf = read_case(folder, row)
    xyz, fold = buf["xyz"], buf["outer"]
    table = np.zeros((len(xyz), len(resonance.NAMES)), dtype="f")
    if set(np.unique(fold)) != set(fields) or len(fold) != row["poses"]:
        raise ValueError("Pose list has different training exclusions")
    for k, energy in fields.items():
        keep = fold == k
        table[keep] = resonance.measure(system, pocket, xyz[keep], energy)
    fp = numeric_save(out / (i + ".npz"), x=table)
    return dict(id=i, poses=len(xyz), sha256=fp, pool_sha256=row["sha256"])


def run(kit, root, out, workers):
    with Training(kit) as t:
        folder, meta, rows, members, _, _ = braid.read(t, root)
        inner, _, stamp = lattice.verified(t, root)
        models, proof = motif.folds(t, root / "anchor", surface=root / "shoal-fit.json")
        jobs = []
        for r in rows:
            held = r["fold"]
            fields = {held: models[held][0]["shell-tight"]}
            for k in members[r["id"]]:
                if k == held:
                    raise ValueError("Overlap with a check case")
                fields[k] = inner[tuple(sorted((held, k)))][0]
            jobs.append((kit, folder, r, fields, out))
        out.mkdir(exist_ok=False)
        logs = run_jobs(jobs, calculate, out, workers)
        if [r["id"] for r in logs] != t.ids:
            raise ValueError("Missing landscape")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                pool=digest(meta),
                source=sha(__file__),
                method=sha(resonance.__file__),
                models=proof,
                nested=stamp,
                names=resonance.NAMES,
                jobs_sha256=digest(logs),
            ),
        )
        print("Checked", sum(r["poses"] for r in logs), "landscapes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("kit", "root", "out"):
        p.add_argument(a, type=Path)
    p.add_argument("--workers", type=int, default=10)
    run(**vars(p.parse_args()))
