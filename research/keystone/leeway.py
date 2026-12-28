"""Compare whole-ligand and per-atom agreement at fixed scoring and search."""

import argparse
from pathlib import Path
import numpy as np
from docking.keystone import leeway
from docking.tributary import chemistry
from research.rapids import course
from research.tributary.kit import Training, digest, load, write, sha
from research.tributary.sample import read_case, packet, read_jobs, run_jobs
from . import anchor, rhythm


def predict(task):
    kit, root, row, rank, force, ref, idx, out = task
    s = chemistry.prepare(*packet(kit).inputs(row["id"]))
    data = read_case(root / "rhythm", row)
    z = np.ascontiguousarray(data["x"][:, :609]) @ rank
    poses, picks, guard = leeway.predictions(s, data["xyz"], z, force)
    anchor.verify(poses["strong"], read_case(root / "dovetail", ref)["xyz"][idx])
    return course.save(
        guard,
        out,
        row["id"],
        row["fold"],
        np.stack(list(poses.values())),
        picks=list(picks.values()),
        names=list(poses),
    )


def run(kit, root, out, workers):
    with Training(kit) as t:
        rows, meta, jobs = rhythm.verified(t, root)
        prior = load(root / "dovetail/manifest.json")
        control = read_jobs(root / "dovetail")
        if (
            prior["jobs_sha256"] != digest(control)
            or [r["id"] for r in control] != t.ids
        ):
            raise ValueError("Changed initial control")
        idx = prior["names"].index("strong")
        tasks = [
            (kit, root, r, d[4]["shell-tight"], d[0].force, c, idx, out)
            for r, d, c in zip(rows, jobs, control, strict=True)
        ]
        out.mkdir(exist_ok=False)
        log = run_jobs(tasks, predict, out, workers)
        names = log[0]["names"]
        if [r["id"] for r in log] != t.ids or any(r["names"] != names for r in log):
            raise ValueError("Incomplete evaluation")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                implementation=sha(leeway.__file__),
                inputs=digest(meta),
                control=digest(prior),
                names=names,
                parameters={k: 915 for k in names},
                jobs_sha256=digest(log),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=5)
    run(**vars(p.parse_args()))
