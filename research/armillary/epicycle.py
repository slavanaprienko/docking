"""Recover receptor-frame correspondence for motion supervision in training.

Run only the extraction in the evaluation interpreter. Multiplicity in the
measured graph is preserved. There is no alignment to the proposed ligand.
"""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from research.tributary.kit import Training, write, load, digest, sha
from . import ambit, capsule


def init(kit):
    global _t
    _t = Training(kit)


def map_case(job):
    i, out = job
    k = _t.ids[i]
    q, _ = _t.targets.molecule(_t.inputs(k)[1])
    truth = Chem.MolFromMolBlock(
        _t.data.read(k, "truth.sdf").decode(), sanitize=False, removeHs=False
    )
    for tag, a, b in ambit.candidates(truth, q):
        maps = ambit.assignments(a, b)
        if maps is not None:
            target = a.GetConformer().GetPositions()
            if (
                len(maps) >= 1000000
                or maps.shape[1] != len(target)
                or not np.isfinite(target).all()
            ):
                raise ValueError("Incomplete correspondence")
            result = capsule.put(out, i, positions=target, order=maps.astype(np.int32))
            return dict(**result, method=tag, maps=len(maps))
    raise ValueError(f"Missing training map {i}")


def stamp(t):
    return dict(
        data=t.provenance(),
        code=sha(__file__),
        graph=sha(ambit.__file__),
        scorer=sha(ambit.channel.__file__),
        rdkit="2024.09.1",
    )


def run(kit, out, workers):
    from docking_benchmarks.poses import make_evaluator

    make_evaluator()
    with Training(kit) as t:
        source = stamp(t)
        n = len(t.ids)
    if rdBase.rdkitVersion != source["rdkit"]:
        raise ValueError("Use the training score environment")
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(kit,)) as pool:
        rows = list(pool.map(map_case, [(i, out) for i in range(n)], chunksize=32))
    write(out / "manifest.json", dict(source=source, rows=rows, sealed=digest(rows)))
    print(len(rows), Counter(r["method"] for r in rows), max(r["maps"] for r in rows))


def read(t, base):
    book = load(base / "epicycle/manifest.json")
    rows = book["rows"]
    if (
        book["source"] != stamp(t)
        or digest(rows) != book["sealed"]
        or [r["index"] for r in rows] != list(range(len(t.ids)))
    ):
        raise ValueError("Unverified graph correspondence")
    return rows, digest(book)


def closest(x, positions, order, expected):
    if x.shape != positions.shape or order.shape[1] != len(x):
        raise ValueError("Different number of heavy atoms")
    points = np.round(x.astype(np.float64), 4)
    best = None
    low = np.inf
    for j in range(0, len(order), 1024):
        reference = positions[order[j : j + 1024]]
        d2 = np.sum((reference - points) ** 2, axis=(1, 2)) / len(x)
        i = d2.argmin()
        if d2[i] < low:
            best = reference[i].copy()
            low = d2[i]
    if best is None or not abs(np.sqrt(low) - expected) < 1.0e-6:
        raise ValueError("Reference mapping does not reproduce the fitting distance")
    return best


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
