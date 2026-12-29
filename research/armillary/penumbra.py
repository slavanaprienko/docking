"""Precompute the exposed protein surface once per case and integrate every pose."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from research.tributary.kit import Training, digest, load, write, sha
from research.tributary.sample import packet
from docking.tributary import chemistry
from docking.keystone import sites
from . import _penumbra, firmament, capsule
from .samples import require

WIDTH = 420
SHAPE = np.r_[0, 5 * 14, 6 * 14, 7 * 14, 140:145, 149]
DRY = np.r_[0:70, 126:140, 145:149, 150:152, 154:160, 161]
SOLVENT = np.r_[70:112, 140:145, 149, 152:154, 160:164]
TYPED = np.r_[164:420]


def columns():
    return dict(
        geometry=SHAPE,
        dry=DRY,
        cover=np.union1d(DRY, SOLVENT),
        polarity=np.arange(164),
        typed=TYPED,
        complete=np.arange(WIDTH),
    )


def measure(sys, xyz):
    out = _penumbra.measure(sys.protein, sys.box, sites.types(sys), sys.edges, xyz)
    require(
        out.shape == (len(xyz), WIDTH) and np.isfinite(out).all(),
        "Bad reciprocal contact",
    )
    return out


def init(kit):
    global _t
    _t = packet(kit)


def task(i):
    folder, rows, offset, table = _ctx
    start = monotonic()
    sys = chemistry.prepare(*_t.inputs(_t.ids[i]))
    raw = capsule.get(folder, rows[i])
    span = slice(offset[i], offset[i + 1])
    table[span] = measure(sys, raw["xyz"])
    return len(raw["xyz"]), monotonic() - start


def evidence(t, base):
    rows, offset, source = firmament.inputs(t, base)
    stamp = dict(
        inputs=digest(source),
        code=sha(__file__),
        engine=sha(Path(__file__).with_suffix(".cpp")),
        charges=sha(sites.__file__),
        length=source["length"],
    )
    return rows, offset, stamp


def run(kit, base, out, workers):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        rows, offset, stamp = evidence(t, base)
    out.mkdir(exist_ok=False)
    path = out / "patches.npy"
    table = np.lib.format.open_memmap(
        path, mode="w+", dtype="f", shape=(stamp["length"], WIDTH)
    )
    _ctx = (base / "orrery", rows, offset, table)
    work = 0.0
    n = 0
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for j, (m, cost) in enumerate(pool.map(task, range(len(rows)), chunksize=4), 1):
            n += m
            work += cost
            if j == 1 or j % 250 == 0 or j == len(rows):
                print(j, n, round(monotonic() - start, 2), round(work, 1), flush=True)
    table.flush()
    require(n == stamp["length"] and np.isfinite(table).all(), "Incomplete patches")
    write(
        out / "manifest.json",
        dict(
            source=stamp,
            placement=sha(path),
            workers=workers,
            seconds=monotonic() - start,
            summed=work,
        ),
    )


def read(t, base):
    root = base / "penumbra"
    meta = load(root / "manifest.json")
    _, offset, source = evidence(t, base)
    p = root / "patches.npy"
    require(
        meta["source"] == source and sha(p) == meta["placement"],
        "Different patch features",
    )
    table = np.load(p, allow_pickle=False, mmap_mode="r")
    require(
        table.shape == (offset[-1], WIDTH) and table.dtype == np.float32, "Changed rows"
    )
    return table, digest(meta)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for f in ("kit", "base", "out"):
        p.add_argument(f, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
