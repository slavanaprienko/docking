"""Janus. Construct a private training table with physically rotated controls.

This module can open measured positions. It never supplies input structures,
coordinates or measured features to the inference workers. The three blocks
for native, rigid rotation and shape-matched rotation share perturbations.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import linear_sum_assignment

from docking.tributary import chemistry
from docking.rapids import sluice
from research.tributary.kit import Training, digest, sha, load, write
from research.tributary.sample import packet
from . import capsule, orrery, measure, sundog, azimuth
from .samples import require

N = 9
DRAWS = 3
RAW = 12
EXAMPLES = DRAWS * (1 + 2 * N) + RAW
CORE = len(azimuth.KEEP)
TOTAL = CORE + sundog.WIDTH


def reverse(a, b):
    """One optimal proper rotation after assigning untyped positions to points."""
    cost = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
    source, target = linear_sum_assignment(cost)
    left, _, right = np.linalg.svd(a[source].T @ b[target])
    if np.linalg.det(left @ right) < 0:
        left[:, 2] *= -1.0
    return a @ (left @ right), target, float(cost[source, target].mean())


def orientations(x):
    require(
        x.ndim == 2 and x.shape[1] == 3 and len(x) >= 3 and np.isfinite(x).all(),
        "Invalid shape",
    )
    center = x.mean(0)
    cloud = x - center
    axes = np.linalg.eigh(cloud.T @ cloud)[1].T
    directions = [
        *axes,
        *(
            (axes[j] + sign * axes[k]) / np.sqrt(2.0)
            for j in range(3)
            for k in range(j)
            for sign in (-1.0, 1.0)
        ),
    ]
    plain = []
    matched = []
    rms = []
    for axis in directions:
        spin = 2.0 * np.outer(axis, axis) - np.eye(3)
        cur = cloud @ spin
        plain.append(cur)
        prev = None
        for step in range(12):
            rotated, p, now = reverse(cur, cloud)
            if step == 0:
                first = now
            cur = rotated
            if prev is not None and np.array_equal(p, prev):
                break
            prev = p
        _, _, last = reverse(cur, cloud)
        require(last <= first + 1.0e-7, "Increased shape mismatch")
        matched.append(cur)
        rms.append([np.sqrt(first), np.sqrt(last)])
    return np.stack([cloud, *plain, *matched]) + center, np.asarray(rms)


def poses(target, raw, counts, guard, seed):
    shapes, match = orientations(target)
    # Every orientation gets the same perturbations. The seed is fixed before
    # fitting and is never an input to the score.
    delta = np.random.default_rng(seed).normal(size=3)
    delta *= 0.56 / np.linalg.norm(delta)
    shifted = shapes[:, None] + np.stack((np.zeros(3), delta, -delta))[None, :, None, :]
    require(
        len(counts) == 6 and min(counts) >= 2 and sum(counts) == len(raw),
        "Short raw list",
    )
    take = (np.r_[0, np.cumsum(counts)[:-1]][:, None] + np.array([0, 1])).ravel()
    pool = np.concatenate((shifted.reshape(-1, len(target), 3), raw[take]))
    adjusted = np.stack([guard.retract(p, 0.8) for p in pool])
    require(
        adjusted.shape == (EXAMPLES, len(target), 3) and np.isfinite(adjusted).all(),
        "Incomplete training set",
    )
    return adjusted, match


def init(kit):
    global _t
    _t = packet(kit)


def build(i):
    base, rows, dest = _job
    key = _t.ids[i]
    inputs = _t.inputs(key)
    system = chemistry.prepare(*inputs)
    query = inputs[1]
    indices, coords = _t.targets.map_coordinates(query, _t.data.read(key, "truth.sdf"))
    require(
        _t.targets.molecule(query)[1] == indices and len(system.ligand) == len(coords),
        "Invalid query-to-reference mapping",
    )
    raw = capsule.get(base / "orrery", rows[i])
    xyz, quality = poses(
        np.array(coords), raw["xyz"], raw["counts"], sluice.Clearance(system), 7190 + i
    )
    x = measure.empirical(system, system.native(), xyz)
    side, _ = sundog.measure(system, xyz)
    design = np.column_stack([x[:, azimuth.KEEP], side])
    require(
        design.shape == (EXAMPLES, TOTAL)
        and design.dtype == np.float32
        and np.isfinite(design).all(),
        "Missing observations",
    )
    data = capsule.put(dest, i, xyz=xyz, x=design, match=quality)
    return dict(**data, raw=rows[i]["sha256"])


def source(t, base):
    ctrl = load(base / "ephemeris/control.json")
    rows, proof = orrery.checked(t, base / "orrery", ctrl)
    key = dict(
        data=t.provenance(),
        raw=proof,
        code=sha(__file__),
        terms=measure.source(),
        keep=azimuth.KEEP,
        guard=sha(sluice.__file__),
        plane=sha(sundog.__file__),
        plane_kernel=sha(Path(sundog.__file__).with_suffix(".cpp")),
    )
    return rows, key


def evidence(t, base):
    rows, key = source(t, base)
    book = load(base / "janus/manifest.json")
    r = book["records"]
    require(
        book["source"] == key
        and book["sealed"] == digest(r)
        and not book["pilot"]
        and [v["index"] for v in r] == list(range(len(rows)))
        and [v["raw"] for v in r] == [v["sha256"] for v in rows],
        "Incomplete training contrasts",
    )
    return r, digest(book)


def run(kit, base, out, workers, limit):
    global _job
    start = monotonic()
    with Training(kit) as t:
        rows, proof = source(t, base)
    n = limit if limit else len(rows)
    require(0 < n <= len(rows), "Incorrect pilot")
    out.mkdir(exist_ok=False)
    _job = base, rows, out
    results = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, item in enumerate(pool.map(build, range(n), chunksize=2), 1):
            results.append(item)
            if i == 1 or i % 200 == 0 or i == n:
                print(i, EXAMPLES * i, round(monotonic() - start, 1), flush=True)
    write(
        out / "manifest.json",
        dict(
            source=proof,
            records=results,
            sealed=digest(results),
            workers=workers,
            seconds=monotonic() - start,
            pilot=bool(limit),
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    run(**vars(p.parse_args()))
