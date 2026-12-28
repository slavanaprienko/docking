"""Apply the intraligand projection to saved, cross-fitted first poses."""

from pathlib import Path
import argparse

import numpy as np

from docking.tributary import chemistry
from docking.rapids import wick, sluice
from research.tributary.kit import Training, sha, digest, load, write
from research.tributary.sample import read_case, run_jobs, packet
from research.tributary.audit import roster, require
from . import course


def process(job):
    kit, src, out, row, n = job
    xyz = read_case(src, row)["xyz"][n]
    system = chemistry.prepare(*packet(kit).inputs(row["id"]))
    guard = sluice.Clearance(system)
    adjusted = wick.ease(system, xyz, guard)
    return course.save(
        guard,
        out,
        row["id"],
        row["fold"],
        np.stack([adjusted]),
        changed=not np.array_equal(adjusted, xyz),
        movement=float(np.max(np.linalg.norm(adjusted - xyz, axis=1))),
    )


def run(kit, src, method, out, workers):
    with Training(kit) as t:
        meta = load(src / "manifest.json")
        require(meta["data"] == t.provenance(), "training inputs")
        idx = meta["names"].index(method)
        rows = roster(t, src, meta)
        folds = {i: k for k, (_, check) in enumerate(t.folds, 1) for i in check}
        require(all(r["fold"] == folds[r["id"]] for r in rows), "incorrect OOF source")
        out.mkdir(exist_ok=False)
        jobs = [(kit, src, out, row, idx) for row in rows]
        results = run_jobs(jobs, process, out, workers)
        require(t.ids == [r["id"] for r in results], "incomplete outcomes")
        count = sum(r["changed"] for r in results)
        print(f"Changed {count} of {len(results)} predictions")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                names=["wick"],
                parent=digest(meta),
                method=method,
                source=sha(__file__),
                inference=sha(wick.__file__),
                guard=sha(sluice.__file__),
                jobs_sha256=digest(results),
                changed=count,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("src", type=Path)
    p.add_argument("method")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
