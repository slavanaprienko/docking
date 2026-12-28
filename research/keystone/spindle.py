"""Collect query-only heavy-atom strain features for five unfitted searches."""

from pathlib import Path
import argparse

from docking.keystone import fret
from docking.tributary import chemistry
from research.tributary.kit import Training, sha, digest, write
from research.tributary.sample import read_case, numeric_save, packet, run_jobs
from . import atlas


def one(job):
    kit, root, r, out = job
    s = chemistry.prepare(*packet(kit).inputs(r["id"]))
    xyz = read_case(root / "atlas", r)["xyz"]
    x, ok = fret.measure(s, xyz)
    key = numeric_save(out / (r["id"] + ".npz"), x=x)
    return dict(
        id=r["id"], poses=len(x), pool_sha256=r["sha256"], available=ok, sha256=key
    )


def run(kit, root, out, workers):
    with Training(kit) as t:
        rows, meta = atlas.verified(t, root, root / "atlas")
        out.mkdir(exist_ok=False)
        log = run_jobs([(kit, root, r, out) for r in rows], one, out, workers)
        if [r["id"] for r in log] != t.ids:
            raise ValueError("Incomplete ensemble")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                strain=sha(fret.__file__),
                names=fret.NAMES,
                pool=digest(meta),
                jobs_sha256=digest(log),
            ),
        )
        print(
            "Heavy-atom parameters available in",
            sum(r["available"] for r in log),
            "of",
            len(log),
            "cases",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
