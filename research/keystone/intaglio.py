"""Collect the reverse, receptor-to-ligand surface integral for each search."""

import argparse
from pathlib import Path
from docking.tributary import chemistry
from docking.keystone import intaglio
from research.tributary.kit import Training, sha, digest, write
from research.tributary.sample import read_case, packet, numeric_save, run_jobs
from research.tributary.training import checked_table
from . import rhythm


def identity():
    return dict(
        source=sha(__file__),
        method=sha(intaglio.__file__),
        kernel=sha(Path(intaglio.__file__).with_suffix(".cpp")),
        names=intaglio._intaglio.names(),
    )


def calculate(job):
    kit, root, record, out = job
    i = record["id"]
    s = chemistry.prepare(*packet(kit).inputs(i))
    poses = read_case(root / "rhythm", record)["xyz"]
    terms, x = intaglio.measure(s, poses)
    fp = numeric_save(out / (i + ".npz"), x=x)
    return dict(
        id=i,
        poses=len(x),
        sha256=fp,
        pool_sha256=record["sha256"],
        columns=digest(terms),
    )


def build(kit, root, out, workers):
    with Training(kit) as t:
        rows, meta, _ = rhythm.verified(t, root)
        out.mkdir(exist_ok=False)
        jobs = run_jobs([(kit, root, r, out) for r in rows], calculate, out, workers)
        code = identity()
        names = digest(code["names"])
        if [j["id"] for j in jobs] != t.ids or any(r["columns"] != names for r in jobs):
            raise ValueError("Inconsistent receptor geometry")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                pool=digest(meta),
                code=code,
                jobs_sha256=digest(jobs),
            ),
        )
        print("Measured", sum(r["poses"] for r in jobs), "surfaces", flush=True)


def verified(t, root):
    rows, meta, _ = rhythm.verified(t, root)
    m, extra = checked_table(root / "intaglio", t, meta, rows)
    if m["code"] != identity() or any(
        r["poses"] != z["poses"] for r, z in zip(rows, extra, strict=True)
    ):
        raise ValueError("Receptor feature mismatch")
    return list(zip(rows, extra, strict=True)), m


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=9)
    build(**vars(p.parse_args()))
