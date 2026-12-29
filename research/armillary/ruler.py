"""Score all frozen first poses geometrically with the official distance code."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

from rdkit import Chem, rdBase
import numpy as np

from research.rapids import channel
from research.tributary.kit import Training, write, sha
from . import capsule, daybreak


def init(kit):
    global _t
    _t = Training(kit)


def one(job):
    folder, record = job
    k = _t.ids[record["index"]]
    q, _ = _t.targets.molecule(_t.inputs(k)[1])
    truth = Chem.MolFromMolBlock(
        _t.data.read(k, "truth.sdf").decode(), sanitize=False, removeHs=False
    )
    x = capsule.get(folder, record)["xyz"]
    return channel.measured(truth, q, x)


def run(kit, base, folder, out, workers):
    from docking_benchmarks.poses import make_evaluator

    start = monotonic()
    make_evaluator()
    if rdBase.rdkitVersion != "2024.09.1":
        raise ValueError("Use the pinned scoring stack")
    with Training(kit) as t:
        book, stamp = daybreak.check(t, base, folder)
    rows = book["rows"]
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(kit,)) as pool:
        d = np.asarray(list(pool.map(one, [(folder, r) for r in rows], chunksize=6)))
    if (
        d.shape != (len(rows), len(book["names"]))
        or d.min() < 0
        or not np.isfinite(d).all()
    ):
        raise ValueError("Missing training distances")
    path = out / "distance.npy"
    np.save(path, d, allow_pickle=False)
    write(
        out / "manifest.json",
        dict(
            source=stamp,
            code=sha(__file__),
            values=sha(path),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )
    print(d.shape, round(monotonic() - start, 1))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "folder", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
