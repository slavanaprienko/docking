"""Compare higher-effort searches without changing the starting shape generator."""

import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from docking.keystone import canopy
from docking.tributary import chemistry
from research.tributary.kit import Training, sha, load, digest, write
from research.tributary.sample import packet, read_jobs, numeric_save, run_jobs, machine
from . import paper, atlas


def generate(task):
    kit, root, key, row, out = task
    data = packet(kit).inputs(key)
    system = chemistry.prepare(*data)
    shapes = paper.read(root / "paper", row, data[1])
    if not np.array_equal(shapes["input"], system.ligand[:, :3]):
        raise ValueError("Different query")
    start = monotonic()
    xyz, x, names, physical = canopy.candidates(system, shapes)
    dt = monotonic() - start
    fingerprint = numeric_save(out / (key + ".npz"), xyz=xyz, x=x)
    return dict(
        id=key,
        query=row["sha256"],
        poses=len(xyz),
        sha256=fingerprint,
        names=digest(names),
        counts=[len(v["xyz"]) for v in physical.values()],
        fingerprints={k: atlas.hash_search(v) for k, v in physical.items()},
        seconds=dt,
    )


def run(kit, root, out, workers):
    with Training(kit) as t:
        inputs, stamp = paper.verified(t, root / "paper")
        out.mkdir(exist_ok=False)
        jobs = [
            (kit, root, i, inputs[t.data.rows[i]["files"]["query.sdf"]], out)
            for i in t.ids
        ]
        rows = run_jobs(jobs, generate, out, workers)
        vocab = digest(load(root / "shoal-fit.json")["names"])
        if [r["id"] for r in rows] != t.ids or any(r["names"] != vocab for r in rows):
            raise ValueError("Different search roles")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                pose=sha(canopy.__file__),
                geometric=atlas.code(),
                machine=machine(),
                branches=list(canopy.CONFIG),
                settings=canopy.CONFIG,
                conformers=stamp,
                fitted=False,
                jobs_sha256=digest(rows),
            ),
        )
        print(sum(r["poses"] for r in rows), "additional candidates", flush=True)


def verified(t, root):
    m = load(root / "canopy/manifest.json")
    rows = read_jobs(root / "canopy")
    shapes, proof = paper.verified(t, root / "paper")
    vocab = digest(load(root / "shoal-fit.json")["names"])
    if (
        m["data"] != t.provenance()
        or m["source"] != sha(__file__)
        or m["pose"] != sha(canopy.__file__)
        or m["geometric"] != atlas.code()
        or m["fitted"]
        or digest(m["settings"]) != digest(canopy.CONFIG)
        or m["conformers"] != proof
        or m["jobs_sha256"] != digest(rows)
        or m["branches"] != list(canopy.CONFIG)
        or [r["id"] for r in rows] != t.ids
    ):
        raise ValueError("Mismatched long search")
    for r in rows:
        desc = shapes[t.data.rows[r["id"]]["files"]["query.sdf"]]
        if (
            r["query"] != desc["sha256"]
            or r["names"] != vocab
            or sum(r["counts"]) != r["poses"]
            or not all(
                0 < n <= params["limit"]
                for n, (_, params) in zip(
                    r["counts"], canopy.CONFIG.values(), strict=True
                )
            )
        ):
            raise ValueError("Missing poses")
    return rows, m


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=12)
    run(**vars(p.parse_args()))
