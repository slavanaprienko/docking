"""Register 48 nearby placements as voters for the refined orientations.

The input lists do not include evaluation distances. An orientation can
ask for support either at its unadjusted center or after final correction.
All K fold, molecule and spatial matches are verified on construction.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from docking.keystone import truss
from docking.tributary import chemistry
from docking.rapids import ford
from research.tributary.kit import Training, digest, sha, write, load
from research.tributary.sample import packet
from . import azimuth, capsule, equinox, gnomon, libration, zenith
from .samples import require


VOTERS = 48
CENTERS = 9
BANDS = azimuth.COMPONENTS
POTENTIAL = (
    "common",
    "hbond",
    "polar",
    "hydrophobic",
    "other",
    "metal",
    "chemical",
    "inner",
    "middle",
    "outer",
    "orientation",
)
COLUMNS = [
    "relative",
    "neighborhood",
    "stream",
    "support",
    *(f"original.{a}.{b}" for a, b in zip(BANDS, BANDS[1:])),
    *POTENTIAL,
]
WIDTH = len(COLUMNS)


def breakdown(values, beta):
    require(
        values.shape[1] == libration.WIDTH and beta.shape == (libration.WIDTH,),
        "Wrong potential",
    )
    w = (values * beta).reshape(len(values), -1, 12)
    total = w.sum(1)
    return np.column_stack(
        (
            w[:, :6].sum(2),
            w[:, 6:].sum((1, 2)),
            total[:, :3].sum(1),
            total[:, 3:6].sum(1),
            total[:, 6:8].sum(1),
            total[:, 8:].sum(1),
        )
    )


def support(d2, streams):
    """Separate repetition within one search from support by another start."""
    require(
        d2.shape == (len(streams), len(streams))
        and np.isfinite(d2).all()
        and np.all((streams >= 0) & (streams < 6)),
        "Wrong spatial votes",
    )
    proximity = np.exp(-0.5 * d2 / 1.05**2)
    same = streams[:, None] == streams[None, :]
    near = np.log(proximity.sum(1))
    internal = np.log((proximity * same).sum(1))
    independent = sum(
        proximity[:, streams == i].max(axis=1, initial=0.0) for i in range(6)
    )
    return np.column_stack((near, internal, independent))


def observe(modes, design, rank, streams, contact, beta):
    raw = design[modes.indices]
    cols = np.column_stack([raw[:, a:b] @ rank[a:b] for a, b in zip(BANDS, BANDS[1:])])
    vote = support(modes.d2, streams[modes.indices])
    vector = np.column_stack((modes.preference, vote, cols, breakdown(contact, beta)))
    require(
        vector.shape == (VOTERS, WIDTH)
        and np.isfinite(vector).all()
        and np.allclose(cols.sum(1), raw @ rank, rtol=1e-7, atol=1e-8),
        "Inconsistent contribution scores",
    )
    return vector


def source(t, base):
    s, adj, weights, pairs, proof = zenith.read(t, base)
    _, rows, _, registry, stamp = equinox.verified(t, base, base / "equinox.json")
    rank = {p: truss.expand(registry[p][0]["reach"]) for p in equinox.KEYS}
    return (
        s,
        rows,
        adj,
        weights,
        pairs,
        rank,
        dict(
            choices=proof,
            control=stamp,
            code=sha(__file__),
            modes=sha(ford.__file__),
            context=sha(gnomon.__file__),
            fields=COLUMNS,
            n=VOTERS,
        ),
    )


def init(kit):
    global _t
    _t = packet(kit)


def task(i):
    base, s, rows, adj, weights, pairs, rank, terms, dist, anchors = _job
    raw = capsule.get(base / "orrery", rows[i])
    fixed = capsule.get(base / "zenith", adj[i])
    sys = chemistry.prepare(*_t.inputs(_t.ids[i]))
    require(np.array_equal(sys.symmetry, raw["symmetry"]), "Changed atom maps")
    ids = np.flatnonzero(s.case == i)
    design = raw["x"].T.copy()
    streams = np.repeat(np.arange(6), raw["counts"])
    cache = []
    for j in ids:
        p = pairs[j]
        scores = design @ rank[p]
        modes, take, indices = azimuth.pick(sys, raw["xyz"], scores, CENTERS)
        grid = s.grid[j, :CENTERS]
        active = grid[grid >= 0]
        require(
            len(modes.indices) == VOTERS
            and np.array_equal(s.raw[active], indices)
            and np.allclose(
                azimuth.diagnostics(modes, take, design, indices, scores),
                s.x[active, :8],
                rtol=1e-6,
                atol=1e-6,
            ),
            "Changed mode selection",
        )
        cache.append((j, p, modes, take, active))
    unique = np.unique(np.concatenate([v[2].indices for v in cache]))
    energy = libration.Potential(sys)
    contacts = energy.batch(raw["xyz"][unique], False)[0]
    a = 0
    for j, p, modes, take, active in cache:
        count = len(active)
        require(
            np.array_equal(fixed["ids"][a : a + count], active),
            "Unmatched post-correction geometry",
        )
        features = observe(
            modes,
            design,
            rank[p],
            streams,
            contacts[np.searchsorted(unique, modes.indices)],
            weights[p],
        )
        terms[j] = features
        dist[j, 0, :count] = modes.d2[take]
        anchors[j, :count] = take
        for h, x in enumerate(fixed["xyz"][a : a + count]):
            _, d = ford.closest(x, modes.points, sys.symmetry)
            dist[j, 1, h] = d
        a += count
    require(a == len(fixed["xyz"]), "Missing primary modes")
    return len(ids), len(unique), a


def shapes(n):
    return dict(
        voters=((n, VOTERS, WIDTH), "f"),
        d2=((n, 2, CENTERS, VOTERS), "f"),
        index=((n, CENTERS), "i2"),
    )


def run(kit, base, out, workers):
    global _job
    start = monotonic()
    with Training(kit) as t:
        s, rows, adj, weights, pairs, rank, info = source(t, base)
    out.mkdir(exist_ok=False)
    arrays = []
    for k, (shape, kind) in shapes(len(s.case)).items():
        a = np.lib.format.open_memmap(out / (k + ".npy"), "w+", dtype=kind, shape=shape)
        a.fill(-1 if k == "index" else 0)
        arrays.append(a)
    _job = base, s, rows, adj, weights, pairs, rank, *arrays
    count = np.zeros(3, int)
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, result in enumerate(pool.map(task, range(len(rows)), chunksize=3), 1):
            count += result
            if i % 250 == 0 or i in (1, len(rows)):
                print(i, *count, round(monotonic() - start, 2), flush=True)
    require(
        count[0] == len(s.case) and count[2] == (s.grid[:, :9] >= 0).sum(),
        "Incomplete design",
    )
    keys = {}
    for k, a in zip(shapes(len(s.case)), arrays, strict=True):
        a.flush()
        require(np.isfinite(a).all(), "Nonfinite voters")
        keys[k] = sha(out / (k + ".npy"))
    write(
        out / "manifest.json",
        dict(
            source=info,
            arrays=keys,
            counts=count.tolist(),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


def read(t, base):
    s, _, _, _, _, _, info = source(t, base)
    path = base / "constellation"
    meta = load(path / "manifest.json")
    require(info == meta["source"], "Unverified voter list")
    table = {}
    for k, (shape, kind) in shapes(len(s.case)).items():
        f = path / (k + ".npy")
        a = np.load(f, mmap_mode="r", allow_pickle=False)
        require(
            a.shape == shape
            and a.dtype == np.dtype(kind)
            and np.isfinite(a).all()
            and meta["arrays"][k] == sha(f),
            "Changed features",
        )
        table[k] = a
    ix = table["index"]
    require(
        np.array_equal(ix >= 0, s.grid[:, :9] >= 0)
        and np.all(ix < VOTERS)
        and table["d2"].min() >= 0,
        "Unmatched centers",
    )
    return s, table, digest(meta)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
