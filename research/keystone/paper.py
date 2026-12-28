"""Compute input-only conformers, keyed by the exact bytes of the query.

Time final invocations separately without this cache. Equality is bytewise,
independent of target name, receptor and benchmark memberships.
"""

from pathlib import Path
from time import monotonic
import argparse
import hashlib
from docking.keystone import origami, folio
from docking.tributary import chemistry
from research.tributary.kit import Training, digest, write, load, sha
from research.tributary.sample import (
    packet,
    numeric_save,
    run_jobs,
    read_jobs,
    read_case,
)


def generate(job):
    kit, out, key, query = job
    pdb, sdf, box = packet(kit).inputs(key)
    if hashlib.sha256(sdf).hexdigest() != query:
        raise ValueError("Different query")
    sys = chemistry.prepare(pdb, sdf, box)
    start = monotonic()
    xyz, stats = origami.choose(sys)
    elapsed = monotonic() - start
    fp = numeric_save(out / (query + ".npz"), **xyz)
    return dict(id=query, sha256=fp, seconds=elapsed, info=stats)


def unique(t):
    values = {}
    for key in t.ids:
        v = t.data.rows[key]["files"]["query.sdf"]
        values.setdefault(v, key)
    return values


def run(kit, root, workers):
    with Training(kit) as t:
        t.data.verify()
        index = unique(t)
        root.mkdir(exist_ok=False)
        rows = run_jobs(
            [(kit, root, k, q) for q, k in index.items()], generate, root, workers
        )
        if [r["id"] for r in rows] != list(index):
            raise ValueError("Partial shape cache")
        write(
            root / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                origami=sha(origami.__file__),
                folio=sha(folio.__file__),
                jobs_sha256=digest(rows),
            ),
        )
        print(
            len(index),
            "unique queries",
            sum(r["info"]["polished"] for r in rows),
            "polished",
            sum(r["info"]["count"] > 0 for r in rows),
            "additional conformers",
        )


def verified(t, folder):
    meta = load(folder / "manifest.json")
    rows = read_jobs(folder)
    if (
        meta["data"] != t.provenance()
        or meta["jobs_sha256"] != digest(rows)
        or meta["source"] != sha(__file__)
        or meta["origami"] != sha(origami.__file__)
        or meta["folio"] != sha(folio.__file__)
        or [r["id"] for r in rows] != list(unique(t))
    ):
        raise ValueError("Different conformer cache")
    return {r["id"]: r for r in rows}, digest(meta)


def read(folder, row, sdf):
    if hashlib.sha256(sdf).hexdigest() != row["id"]:
        raise ValueError("Different query bytes")
    return read_case(folder, row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=12)
    run(**vars(p.parse_args()))
