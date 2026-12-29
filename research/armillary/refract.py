"""Recalculate physical observations after the post-selection step."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from docking.keystone import truss
from docking.rapids import sluice
from docking.tributary import chemistry
from research.tributary.kit import Training, sha, digest, load, write
from research.tributary.sample import packet
from . import (
    azimuth,
    bezel,
    capsule,
    equinox,
    gnomon,
    libration,
    measure,
    sundog,
    zenith,
)
from .samples import require

WIDTH = 83 + 184 + gnomon.WIDTH


def source(t, base):
    s, rows, weights, pairs, stamp = zenith.read(t, base)
    ctrl, _, _, registry, key = equinox.verified(t, base, base / "equinox.json")
    rank = {pair: truss.expand(registry[pair][0]["reach"]) for pair in equinox.KEYS}
    cols = np.array(bezel.fields(ctrl)["original"])
    ring = sundog.columns()["rings"]
    require(
        len(cols) == 83
        and len(ring) == 184
        and 8 in cols
        and 10 in cols
        and set(cols[cols >= 13] - 13) <= set(azimuth.KEEP),
        "Wrong placement terms",
    )
    info = dict(
        source=stamp,
        control=key,
        code=sha(__file__),
        columns=cols.tolist(),
        rings=ring.tolist(),
        motion=sha(gnomon.__file__),
        observations=measure.source(),
    )
    return s, rows, weights, pairs, rank, cols, ring, info


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    base, table, s, rows, weights, pairs, rank, cols, ring = _study
    arr = capsule.get(base / "zenith", rows[i])
    ids = arr["ids"]
    points = arr["xyz"]
    active = np.flatnonzero(s.case == i)
    index = np.repeat(active, (s.grid[active, :9] >= 0).sum(1))
    expected = s.grid[active, :9].ravel()
    require(
        np.array_equal(ids, expected[expected >= 0])
        and np.array_equal(~s.held[index], arr["fit"]),
        "Different locations",
    )
    sys = chemistry.prepare(*_t.inputs(_t.ids[i]))
    empirical = measure.empirical(sys, sys.native(), points)
    planes, _ = sundog.measure(sys, points)
    e = libration.Potential(sys)
    guard = sluice.Clearance(sys)
    atom = gnomon.masks(sys)
    initial = s.x[np.ix_(ids, cols)].copy()
    slots = cols >= 13
    initial[:, slots] = empirical[:, cols[slots] - 13]
    after = []
    for n, (j, u, x) in enumerate(zip(index, ids, points, strict=True)):
        p = pairs[j]
        ob = gnomon.measure(e, x, weights[p], guard, atom)
        delta = empirical[n, azimuth.KEEP] - s.x[u, 13 + np.asarray(azimuth.KEEP)]
        initial[n, cols == 8] += delta @ rank[p][azimuth.KEEP]
        initial[n, cols == 10] = guard.gap(x)
        after.append(ob)
    table[ids] = np.column_stack((initial, planes[:, ring], after))
    return len(ids)


def run(kit, base, out, workers):
    global _study
    start = monotonic()
    with Training(kit) as t:
        s, rows, weights, pairs, rank, cols, ring, info = source(t, base)
    out.mkdir(exist_ok=False)
    path = out / "after.npy"
    table = np.lib.format.open_memmap(path, "w+", dtype="f", shape=(len(s.y), WIDTH))
    table.fill(0)
    _study = base, table, s, rows, weights, pairs, rank, cols, ring
    n = 0
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, m in enumerate(pool.map(one, range(len(rows)), chunksize=4), 1):
            n += m
            if i % 250 == 0 or i in (1, len(rows)):
                print(i, n, round(monotonic() - start, 1), flush=True)
    table.flush()
    require(
        n == (s.grid[:, :9] >= 0).sum() and np.isfinite(table).all(),
        "Invalid observations",
    )
    write(
        out / "manifest.json",
        dict(
            source=info,
            n=n,
            workers=workers,
            seconds=monotonic() - start,
            sha256=sha(path),
        ),
    )


def read(t, base):
    s, _, _, _, _, cols, ring, info = source(t, base)
    meta = load(base / "refract/manifest.json")
    path = base / "refract/after.npy"
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    require(
        meta["source"] == info
        and sha(path) == meta["sha256"]
        and values.shape == (len(s.y), WIDTH)
        and np.isfinite(values).all()
        and meta["n"] == (s.grid[:, :9] >= 0).sum(),
        "Unverified contact quantities",
    )
    return s, values, cols, ring, digest(meta)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
