"""Measure solvent screening and local compliance on nested orientation lists."""

from pathlib import Path
import argparse
import numpy as np
from docking.keystone import bellows, tidepool
from docking.tributary import chemistry
from docking.rapids import sluice
from research.tributary.kit import Training, write, sha, digest
from research.tributary.sample import read_case, packet, numeric_save, run_jobs
from research.rapids import delta
from . import mantle


def code():
    return dict(
        source=sha(__file__),
        motion=sha(bellows.__file__),
        field=sha(tidepool.__file__),
        names=bellows.NAMES + tidepool.NAMES,
    )


def measure(task):
    kit, folder, r, out = task
    i = r["id"]
    s = chemistry.prepare(*packet(kit).inputs(i))
    a = read_case(folder, r)
    xyz = a["xyz"]
    # Equivalent geometries within the same ligand may occur in several
    # exclusion sets. Reuse only exact Cartesian matches, ignoring all scores.
    point, index = np.unique(xyz, axis=0, return_inverse=True)
    mech = bellows.measure(s, sluice.Clearance(s), point)
    water = tidepool.measure(s, point)
    x = np.column_stack((mech, water))[index.reshape(-1)]
    if not np.isfinite(x).all() or x.shape != (r["poses"], 80):
        raise ValueError("Invalid additional features")
    fp = numeric_save(out / (i + ".npz"), x=x)
    return dict(
        id=i, pool_sha256=r["sha256"], sha256=fp, poses=len(x), measured=len(point)
    )


def run(kit, root, out, workers):
    with Training(kit) as t:
        m, rows = delta.records(t, root / "mantle")
        if m["code"] != mantle.code():
            raise ValueError("Unknown poses")
        out.mkdir(exist_ok=False)
        jobs = run_jobs(
            [(kit, root / "mantle", r, out) for r in rows], measure, out, workers
        )
        if [r["id"] for r in jobs] != t.ids:
            raise ValueError("Incomplete exclusions")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                pool=digest(m),
                code=code(),
                jobs_sha256=digest(jobs),
            ),
        )
        print(
            "Computed",
            sum(j["measured"] for j in jobs),
            "unique placements",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=15)
    run(**vars(p.parse_args()))
