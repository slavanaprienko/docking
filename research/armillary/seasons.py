"""Seasons. Reproduce the ring control and vary only its final displacement."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import solve_triangular

from docking.rapids import sluice, wick
from docking.tributary import chemistry, eddy
from research.tributary.kit import Training, digest, sha, write, load
from research.tributary.sample import packet
from . import capsule, daybreak, ephemeris, escapement, libration, perihelion
from .samples import require

ACTIONS = ("whole", "rigid", "half", "twice")


def adjust(system, moved, guard):
    return wick.ease(system, guard.retract(moved, 0.80), guard)


def proposals(system, x, models):
    energy = libration.Potential(system)
    guard = sluice.Clearance(system)
    j, ch, a = libration.tangent(x, system.hinges)
    jac = energy.batch(x[None], True)[1][0]
    for name, beta in models.items():
        v = jac @ beta
        step = solve_triangular(ch.T, a @ v, lower=False)
        rigid = step.copy()
        rigid[6:] = 0.0

        def apply(u):
            limited = sluice.cap(j, u, radius=0.65, turn=0.32)
            return adjust(system, eddy.move(x, system.hinges, limited), guard)

        whole = apply(step)
        half = apply(step * 0.5)
        twice = adjust(system, energy.step(half, beta, 0.5), guard)
        yield name, (whole, apply(rigid), half, twice)


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, ctrl, original, rows, slots, models, names = _context
    r = rows[i]
    k = r["held"]
    record = capsule.get(base / "azimuth", r)
    sel = np.flatnonzero((record["origin"] == 0) & (record["fold"] == k))
    system = chemistry.prepare(*_t.inputs(_t.ids[i]))
    x = record["xyz"][sel[slots[i, 1]]]
    ref = capsule.get(base / "escapement", original["rows"][i])["xyz"]
    require(
        k == ctrl["member"][i]
        and r["choice"] == slots[i, 0]
        and ephemeris.fingerprint(system.mol, ref[0]) == ctrl["expected"][i]
        and np.array_equal(ref[0], record["xyz"][sel[slots[i, 0]]]),
        "Wrong first pose",
    )
    table = dict(truss=ref[0], rings5=x)
    for key, arr in proposals(system, x, models[k]):
        for action, y in zip(ACTIONS, arr, strict=True):
            table[key + "." + action] = y
    require(
        list(table) == names
        and np.array_equal(
            ref[original["names"].index("rings5.both.oriented")], table["base.whole"]
        ),
        "Movement control changed",
    )
    xyz = np.stack(list(table.values()))
    require(np.isfinite(xyz).all(), "Incomplete displacement")
    rec = capsule.put(out, i, xyz=xyz)
    return dict(**rec, fold=k, positions=len(xyz), seconds=monotonic() - start)


def run(kit, base, out, workers):
    global _context
    start = monotonic()
    with Training(kit) as t:
        ctrl = load(base / "ephemeris/control.json")
        ephemeris.verify(t, ctrl)
        original, stamp = daybreak.check(t, base, base / "escapement")
        slots, rows, ref = escapement.replay(t, base, ctrl)
        models, proof = perihelion.read(t, base)
        require(
            ref == original["selection"] and slots.shape == (len(t.ids), 3),
            "Wrong selector",
        )
    budgets = dict(truss=999, rings5=1267)
    for key in models[1]:
        for action in ACTIONS:
            budgets[key + "." + action] = 1267 + libration.WIDTH
    _context = base, out, ctrl, original, rows, slots, models, list(budgets)
    records = []
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, r in enumerate(pool.map(one, range(len(rows)), chunksize=3), 1):
            records.append(r)
            if i % 250 == 0 or i in (1, len(rows)):
                print(i, round(monotonic() - start, 1), flush=True)
    write(
        out / "manifest.json",
        dict(
            training=ctrl["data"],
            control=digest(ctrl),
            source=sha(__file__),
            parameters=proof,
            previous=stamp,
            baseline="truss",
            names=list(budgets),
            models=budgets,
            rows=records,
            frozen=digest(records),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
