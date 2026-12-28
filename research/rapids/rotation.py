"""Rotate and translate the post-search frame in every training case."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from docking.rapids import wick
from docking.tributary import chemistry, eddy
from research.tributary.audit import require, roster
from research.tributary.kit import Training, load, digest, sha, write
from research.tributary.sample import packet, read_case, run_jobs


def trial(job):
    kit, src, after, raw, row, j, spin, offset = job
    i = row["id"]
    xyz = read_case(src, raw)["xyz"][j]
    expected = read_case(after, row)["xyz"][0]
    system = chemistry.prepare(*packet(kit).inputs(i))
    r = eddy.rotation(spin)

    def move(v):
        return v @ r + offset

    p = system.protein.copy()
    p[:, :3] = move(p[:, :3])
    ligand = system.ligand.copy()
    ligand[:, :3] = move(ligand[:, :3])
    box = system.box.copy()
    box[0] = move(box[0])
    changed = replace(system, protein=p, box=box, ligand=ligand)
    result = wick.ease(changed, move(xyz))
    gap = np.linalg.norm(result - move(expected), axis=1)
    return dict(
        id=i,
        changed=row["changed"],
        maximum=float(gap.max()),
        rms=float(np.sqrt(np.mean(gap**2))),
    )


def run(kit, src, after, out, workers):
    with Training(kit) as t:
        raw = load(src / "manifest.json")
        rec = load(after / "manifest.json")
        require(
            rec["data"] == raw["data"] == t.provenance()
            and rec["parent"] == digest(raw)
            and rec["inference"] == sha(wick.__file__),
            "other generator",
        )
        j = raw["names"].index(rec["method"])
        pairs = zip(roster(t, src, raw), roster(t, after, rec), strict=True)
        rng = np.random.default_rng(17)
        jobs = [
            (kit, src, after, s, b, j, rng.normal(size=3), rng.uniform(-50, 50, size=3))
            for s, b in pairs
        ]
        out.mkdir(exist_ok=False)
        rows = run_jobs(jobs, trial, out, workers)
        errors = np.asarray([r["maximum"] for r in rows])
        stats = dict(
            cases=len(rows),
            changed=sum(r["changed"] for r in rows),
            maximum=float(errors.max()),
            over_1e_minus_6_angstrom=int(np.count_nonzero(errors > 1.0e-6)),
            over_milliangstrom=int(np.count_nonzero(errors > 0.001)),
        )
        print(stats)
        write(
            out / "manifest.json",
            dict(
                input=digest(rec),
                data=t.provenance(),
                source=sha(__file__),
                jobs_sha256=digest(rows),
                seed=17,
                stats=stats,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "src", "after", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
