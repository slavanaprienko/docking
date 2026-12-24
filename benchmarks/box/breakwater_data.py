"""Receptor-side supervision on the external corpus only.

The list of residues and every scoring variable are fixed before computing
the true contacts. Absolute coordinates never enter the learned model.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial.distance import cdist

from docking.refine.breakwater import VERSION, contacts
from docking.refine.choice._environment import AtomEnvironment
from docking.refine.choice._site_geometry import max_at, ramp
from docking.refine.sounder import schema
from .learn import roster


def footprint(rec, lig, residues, reference):
    keep = np.flatnonzero(np.isin(rec.residue_index, residues))
    index = np.full(rec.residue_index.max() + 1, -1, dtype=int)
    index[residues] = np.arange(len(residues))
    d = cdist(reference, rec.xyz[keep])
    a, k = np.where(d <= 5.5)
    j = keep[k]
    r = d[a, k]
    touch = ramp(r, 5.1, 3.7)
    polar = (lig.donor[a] & rec.acceptor[j]) | (lig.acceptor[a] & rec.donor[j])
    terms = [
        touch,
        ramp(r, 4.0, 3.3),
        ramp(r, 4.1, 3.15) * polar,
        touch * rec.backbone[j],
        touch * lig.hydrophobic[a] * rec.hydrophobic[j],
        touch * (~rec.backbone[j]),
    ]
    return np.stack([max_at(v, index[rec.residue_index[j]], len(residues)) for v in terms], -1)


def build(row, *, root, folder):
    key = row["pair"]
    path = folder / (key + ".npz")
    if path.exists():
        return 0
    q, d = key.split("__")
    env = AtomEnvironment.from_files(root / "corpus" / d / "receptor.cif", root / "ligands" / (q + ".cif"))
    with np.load(root / "decoys" / row["split"] / (key + ".npz")) as data:
        if (
            str(data["pair"]) != key
            or str(data["schema"]) != schema()
            or str(data["family"]) != row["family"]
            or not np.array_equal(data["elements"], env.ligand.description[:, 0])
        ):
            raise ValueError(f"Mismatched training archive for {key}")
        points = data["xyz"][:24].astype(float)
        center = data["box"][0]
        item = contacts(env, points, center)
        target = footprint(env.receptor, env.ligand, item.residue, data["reference"])
        label = data["label"][:24]
        if len(points) != 24 or target.shape != (len(item.residue), 6):
            raise ValueError("Expected 24 poses with all targets")
    tmp = path.with_suffix(".pending.npz")
    np.savez_compressed(
        tmp,
        version=VERSION,
        key=key,
        family=row["family"],
        static=item.static,
        values=item.values,
        target=target.astype(np.float16),
        label=label,
    )
    tmp.replace(path)
    return 1


def run(root, output, count, workers):
    groups, skipped = roster(root, count)
    rows = groups["train"] + groups["valid"]
    print("Cases", len(rows), "missing", len(skipped), flush=True)
    output.mkdir(exist_ok=True, parents=True)
    job = partial(build, root=root, folder=output)
    start = monotonic()
    built = 0
    with ProcessPoolExecutor(workers) as pool:
        for i, new in enumerate(pool.map(job, rows, chunksize=3), 1):
            built += new
            if i < 5 or i % 500 == 0 or i == len(rows):
                print("Interfaces", i, "new", built, "seconds", round(monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--upto", type=int, required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    run(args.root, args.output, args.upto, args.workers)
