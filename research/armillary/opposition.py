"""Fixed-frame distances for the Janus training contrasts.

Only the scoring interpreter runs this step. A separate fit verifies every
training capsule and the origin of the recorded distance table again.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
from rdkit import Chem, rdBase

from research.tributary.kit import Training, load, sha, digest, write
from research.rapids import channel
from . import quadrant, capsule


def init(kit):
    global _t
    _t = Training(kit)


def distances(kit, folder, record):
    i = record["index"]
    key = kit.ids[i]
    query, _ = kit.targets.molecule(kit.inputs(key)[1])
    truth = Chem.MolFromMolBlock(
        kit.data.read(key, "truth.sdf").decode(), sanitize=False, removeHs=False
    )
    positions = capsule.get(folder, record)["xyz"]
    d = quadrant.measured(truth, query, positions)
    # Check both the augmented and unfitted proposal blocks against direct
    # graph matching. A disagreement requires the full matching procedure.
    ids = np.unique(
        [0, 1, len(positions) // 2, len(positions) - 12, len(positions) - 1]
    )
    exact = channel.measured(truth, query, positions[ids])
    fallback = d is None or not np.array_equal(d[ids], exact)
    if fallback:
        d = np.asarray(channel.measured(truth, query, positions))
    if len(d) != len(positions) or not np.isfinite(d).all() or np.min(d) < 0:
        raise ValueError("Incomplete fixed-frame distances")
    return i, d, fallback


def one(job):
    return distances(_t, *job)


def source(book):
    return dict(
        archive=digest(book),
        protocol=sha(channel.__file__),
        code=sha(__file__),
        accelerated=sha(quadrant.__file__),
        rdkit="2024.09.1",
    )


def run(kit, folder, out, workers):
    start = monotonic()
    from docking_benchmarks.poses import make_evaluator

    make_evaluator()
    book = load(folder / "manifest.json")
    records = book["records"]
    with Training(kit) as t:
        if (
            book["source"]["data"] != t.provenance()
            or book["source"]["code"] != sha(Path(__file__).with_name("janus.py"))
            or rdBase.rdkitVersion != "2024.09.1"
            or book["pilot"]
            or book["sealed"] != digest(records)
            or [r["index"] for r in records] != list(range(len(t.ids)))
        ):
            raise ValueError("Need all orientations from the training partition")
    out.mkdir(exist_ok=False)
    dist = []
    count = 0
    with ProcessPoolExecutor(workers, initializer=init, initargs=(kit,)) as pool:
        for i, d, slow in pool.map(one, [(folder, r) for r in records], chunksize=8):
            if i != len(dist):
                raise ValueError("Unordered result")
            dist.append(d)
            count += int(slow)
            if (i + 1) % 500 == 0 or i + 1 == len(records):
                print(i + 1, count, round(monotonic() - start, 1), flush=True)
    path = out / "distance.npy"
    np.save(path, np.stack(dist), allow_pickle=False)
    write(
        out / "manifest.json",
        dict(
            source=source(book),
            file=sha(path),
            full_match=count,
            seconds=monotonic() - start,
            workers=workers,
        ),
    )


def read(base, n, m):
    folder = base / "opposition"
    stamp = load(folder / "manifest.json")
    file = folder / "distance.npy"
    book = load(base / "janus/manifest.json")
    if stamp["source"] != source(book) or stamp["file"] != sha(file):
        raise ValueError("Unconfirmed orientation labels")
    d = np.load(file, allow_pickle=False)
    if d.shape != (n, m) or d.min() < 0 or not np.isfinite(d).all():
        raise ValueError("Corrupt distance matrix")
    return d, digest(stamp)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
