"""Sufficient statistics for a displacement suggested by neighboring modes.

The fitting tables have no row for the held block of their outer fold. Every
record stores two-fold excluded controls. This code never reads a measured
position to decide which modes to generate, rank or deploy.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from docking.rapids import ford, sluice
from docking.tributary import chemistry, eddy
from research.tributary.kit import Training, digest, sha, write, load
from research.tributary.sample import packet
from . import capsule, dial, epicycle, equinox, roseglass, zenith
from .samples import require

LIMIT = 9
CUTOFF = 3.5


def geometry(j, start, target, positions, permutations):
    """Return G and c such that square error is d**2 - 2 c.w + w.G.w."""
    mapped, d2 = ford.closest(start, positions, permutations)
    b = (mapped - start).reshape(len(mapped), -1) @ j
    h = sluice.metric(j)
    delta = np.linalg.solve(h, b.T)
    directions = j @ delta
    gram = (directions.T @ directions) / len(start)
    linear = (target - start).ravel() @ directions / len(start)
    norm = np.square(target - start).sum() / len(start)
    return gram, linear, norm, d2


def log_kernel(d2, index, kind):
    require(
        kind in ("near", "shell")
        and d2.ndim == 2
        and d2.shape[0] == len(index)
        and np.min(index) >= 0
        and np.max(index) < d2.shape[1]
        and np.isfinite(d2).all()
        and np.min(d2) >= 0
        and np.max(d2[np.arange(len(d2)), index]) < 1e-8,
        "Wrong initial orientations",
    )
    if kind == "near":
        return -0.5 * d2 / 1.6**2
    scale = -0.5 * ((np.sqrt(d2) - 2.0) / 0.6) ** 2
    scale[np.arange(len(scale)), index] = 0.0
    return scale


def source(t, base):
    s, rows, _, pairs, key = zenith.read(t, base)
    s, evidence = dial.labels(base, s)
    maps, stamp = epicycle.read(t, base)
    permit = {p: set(equinox.split(t, p)[0]) for p in equinox.KEYS}
    require(pairs == roseglass.allocation(s), "Wrong exclusions")
    for j, p in enumerate(pairs):
        require(
            (
                int(s.fold[j]) in p
                and len(p) == 2 - int(s.held[j])
                and t.ids[s.case[j]] not in permit[p]
            ),
            "Leaked control",
        )
    proof = dict(
        code=sha(__file__),
        data=digest(s.header),
        pairs=digest(pairs),
        original=key,
        geometry=stamp,
        training=evidence,
    )
    return s, rows, maps, proof


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    base, s, rows, maps, by_case = _cache
    r = capsule.get(base / "zenith", rows[i])
    ref = capsule.get(base / "epicycle", maps[i])
    system = chemistry.prepare(*_t.inputs(_t.ids[i]))
    obs = []
    for j in by_case[i]:
        require(not s.held[j], "Outer check sent to fitting")
        modes = s.grid[j, :LIMIT]
        ids = modes[modes >= 0]
        n = len(ids)
        ix = np.searchsorted(r["ids"], ids)
        require(
            np.array_equal(r["ids"][ix], ids)
            and r["fit"][ix].all()
            and np.array_equal(modes[:n], ids)
            and np.isfinite(s.d[ids]).all(),
            "Unmatched fitting poses",
        )
        if n < 2:
            continue
        xyz = r["xyz"][ix]
        for a in np.flatnonzero(s.d[ids] <= CUTOFF):
            start = xyz[a]
            goal = epicycle.closest(start, ref["positions"], ref["order"], s.d[ids[a]])
            jac = eddy.jacobian(start, system.hinges)
            obs.append((j, a, *geometry(jac, start, goal, xyz, system.symmetry)))
    return obs


def allowed(s):
    grid = s.grid[:, :LIMIT]
    legal = grid >= 0
    return np.nonzero(
        ~s.held[:, None]
        & (legal.sum(1) >= 2)[:, None]
        & legal
        & (s.d[np.maximum(grid, 0)] <= CUTOFF)
    )


def validate(s, arrays):
    row, slot = allowed(s)
    m = len(row)
    require(
        m > 0
        and np.array_equal(row, arrays["row"])
        and np.array_equal(slot, arrays["slot"])
        and all(np.isfinite(v).all() for v in arrays.values())
        and arrays["gram"].shape == (m, LIMIT, LIMIT)
        and arrays["linear"].shape == arrays["d2"].shape == (m, LIMIT)
        and arrays["norm"].shape == (m,)
        and np.max(np.abs(np.sqrt(arrays["norm"]) - s.d[s.grid[row, slot]])) < 0.0001
        and np.max(np.abs(arrays["linear"][np.arange(m), slot])) < 1e-6
        and not s.held[row].any(),
        "Leaked or incomplete movement targets",
    )


def run(kit, base, out, workers):
    global _cache
    start = monotonic()
    with Training(kit) as t:
        s, rows, maps, proof = source(t, base)
    by_case = [[] for _ in rows]
    for j in np.flatnonzero(~s.held):
        by_case[s.case[j]].append(j)
    _cache = base, s, rows, maps, by_case
    out.mkdir(exist_ok=False)
    n = len(allowed(s)[0])
    data = dict(
        row=np.empty(n, int),
        slot=np.empty(n, int),
        gram=np.zeros((n, LIMIT, LIMIT)),
        linear=np.zeros((n, LIMIT)),
        norm=np.empty(n),
        d2=np.zeros((n, LIMIT)),
    )
    pos = 0
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, res in enumerate(pool.map(one, range(len(rows)), chunksize=3), 1):
            for j, a, g, b, v, d in res:
                m = len(b)
                data["row"][pos] = j
                data["slot"][pos] = a
                data["gram"][pos, :m, :m] = g
                data["linear"][pos, :m] = b
                data["norm"][pos] = v
                data["d2"][pos, :m] = d
                pos += 1
            if i % 500 == 0 or i in (1, len(rows)):
                print(i, pos, n, round(monotonic() - start, 2), flush=True)
    require(pos == n, "Wrong number of displacement examples")
    validate(s, data)
    path = out / "examples.npz"
    np.savez_compressed(path, **data)
    write(
        out / "manifest.json",
        dict(source=proof, examples=pos, sha256=sha(path), seconds=monotonic() - start),
    )


def read(t, base, folder):
    s, _, _, proof = source(t, base)
    manifest = load(folder / "manifest.json")
    file = folder / "examples.npz"
    require(
        manifest["source"] == proof and manifest["sha256"] == sha(file),
        "Unverified movements",
    )
    with np.load(file, allow_pickle=False) as a:
        stats = dict(a)
    validate(s, stats)
    return s, stats, digest(manifest)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
