"""Cache Grotto measurements without the training labels."""

import argparse
from pathlib import Path

import numpy as np
from docking.rapids import _grotto
from docking.tributary import chemistry
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import (
    packet,
    read_case,
    run_jobs,
    numeric_save,
    validate_store,
)


def features(system, xyz):
    vals = _grotto.atom_channels(
        system.box, system.protein, system.ligand, system.edges, xyz
    )
    if not np.isfinite(vals).all() or vals.shape != (
        *xyz.shape[:2],
        len(_grotto.names()),
    ):
        raise ValueError("Invalid contact measurements")
    return vals.astype(np.float32)


def extract(job):
    kit, root, folder, row = job
    t = packet(kit)
    case = row["id"]
    system = chemistry.prepare(*t.inputs(case))
    xyz = read_case(root, row)["xyz"]
    x = features(system, xyz)
    fp = numeric_save(
        folder / (case + ".npz"), x=x, types=system.ligand[:, 3].astype(int)
    )
    return dict(
        id=case,
        sha256=fp,
        pool_sha256=row["sha256"],
        atoms=len(system.ligand),
        poses=len(x),
    )


def native():
    return sha(Path(_grotto.__file__).with_name("grotto.cpp"))


def main(kit, root, out, workers):
    with Training(kit) as t:
        pool, rows = validate_store(root, t)
        out.mkdir(exist_ok=False)
        jobs = [(kit, root, out, row) for row in rows]
        saved = run_jobs(jobs, extract, out, workers)
        if [r["id"] for r in saved] != t.ids:
            raise ValueError("Incomplete feature roster")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                pool=digest(pool),
                source=sha(__file__),
                native=native(),
                binary=sha(_grotto.__file__),
                jobs_sha256=digest(saved),
                names=_grotto.names(),
                count=sum(r["atoms"] * r["poses"] for r in saved),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=5)
    main(**vars(p.parse_args()))
