"""Apply independent local corrections to frozen Truss training predictions.

The only input pose here is the actual Truss first pose. No reference
positions, goodness labels or auxiliary distances are available to correct().
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from docking.rapids import sluice, wick
from docking.tributary import chemistry, eddy
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import packet
from . import azimuth, capsule, ephemeris, libration, pendulum
from .samples import require


def budgets(sizes):
    result = dict(truss=999, eddy=999)
    for name, size in sizes.items():
        for step in (1, 3):
            result[f"{name}.{step}"] = 999 + size
    require(max(result.values()) <= 4096, "Too many coefficients")
    return result


def correct(system, x, force, models):
    potential = libration.Potential(system)
    guard = sluice.Clearance(system)
    step = eddy.Field(system).step(x, force, 1.0)
    y = wick.ease(system, guard.retract(step, 0.80), guard)
    result = dict(truss=x, eddy=y)
    for name, beta in models.items():
        for k, z in enumerate(potential.adjust(x, beta, guard), 1):
            if k in (1, 3):
                result[f"{name}.{k}"] = z
    return result


def truss_pose(base, row):
    values = capsule.get(base / "azimuth", row)
    sel = np.flatnonzero((values["origin"] == 0) & (values["fold"] == row["held"]))
    k = row["choice"]
    require(0 <= k < min(5, len(sel)), "Invalid Truss choice")
    return values["xyz"][sel[k]]


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, rows, ctrl, models, names = _task
    row = rows[i]
    k = row["held"]
    system = chemistry.prepare(*_t.inputs(_t.ids[i]))
    x = truss_pose(base, row)
    require(
        ephemeris.fingerprint(system.mol, x) == ctrl["expected"][i],
        "Different starting pose",
    )
    force = np.asarray(ctrl["parameters"][str(k)]["force"])
    poses = correct(system, x, force, models[k,])
    require(
        set(poses) == set(names) and np.array_equal(poses["truss"], x),
        "Missing correction",
    )
    xyz = np.stack([poses[m] for m in names])
    require(np.isfinite(xyz).all(), "Bad coordinates")
    rec = capsule.put(out, i, xyz=xyz)
    return dict(**rec, fold=k, positions=len(names), seconds=monotonic() - start)


def run(kit, base, weights, out, workers):
    global _task
    start = monotonic()
    with Training(kit) as t:
        ctrl, _, rows, _, stamp = azimuth.verified(
            t, base, base / "equinox.json", base / "azimuth"
        )
        ephemeris.verify(t, ctrl)
        models, sizes, proof = pendulum.read(t, base, weights)
    counts = budgets(sizes)
    names = list(counts)
    out.mkdir(exist_ok=False)
    _task = base, out, rows, ctrl, models, names
    records = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, r in enumerate(pool.map(one, range(len(rows)), chunksize=4), 1):
            records.append(r)
            if i == 1 or i % 250 == 0 or i == len(rows):
                print(
                    i,
                    round(sum(r["seconds"] for r in records), 2),
                    round(monotonic() - start, 2),
                    flush=True,
                )
    write(
        out / "manifest.json",
        dict(
            source=sha(__file__),
            inputs=stamp,
            potential=proof,
            training=ctrl["data"],
            control=digest(ctrl),
            models=counts,
            names=names,
            baseline="truss",
            rows=records,
            frozen=digest(records),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "weights", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
