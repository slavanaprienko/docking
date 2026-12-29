"""Adjust a trial pose toward the highest expected coverage of nearby modes."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic
import numpy as np

from docking.rapids import ford, sluice
from docking.tributary import chemistry, eddy
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import packet
from . import aphelion, capsule, daybreak, ephemeris, seasons
from .samples import require


def coverage(d2, p, fine):
    """Objective and its negative derivative with respect to squared distance."""
    require(
        d2.shape == p.shape
        and p.ndim == 1
        and np.all(d2 >= 0)
        and np.all(p >= 0)
        and np.isfinite(d2).all()
        and abs(p.sum() - 1) < 1.0e-7,
        "Invalid distribution",
    )
    coarse = 1.0 / (1.0 + np.exp(np.minimum(80.0, (d2 - 4.0) / 1.1)))
    benefit = coarse
    w = coarse * (1.0 - coarse) / 1.1
    if fine:
        narrow = 1.0 / (1.0 + np.exp(np.minimum(80.0, (d2 - 1.0) / 0.5)))
        benefit = benefit + 0.25 * narrow
        w += 0.5 * narrow * (1.0 - narrow)
    return float(p @ benefit), p * w


def step(system, guard, x, residual, scale):
    j = eddy.jacobian(x, system.hinges)
    raw = np.linalg.solve(sluice.metric(j), j.T @ residual)
    delta = sluice.cap(j, raw * scale, radius=0.95, turn=0.45)
    y = eddy.move(x, system.hinges, delta)
    return seasons.adjust(system, y, guard)


def improve(system, guard, xyz, p, x, fine):
    mapped, d2 = ford.closest(x, xyz, system.symmetry)
    value, w = coverage(d2, p, fine)
    if w.sum() > 1.0e-10:
        residual = (w / w.sum()) @ (mapped - x).reshape(len(p), -1)
        if np.linalg.norm(residual) > 1.0e-6:
            for scale in (1.0, 0.5, 0.25):
                z = step(system, guard, x, residual, scale)
                q = ford.closest(z, xyz, system.symmetry)[1]
                if coverage(q, p, fine)[0] > value + 1.0e-8:
                    return z
    return x


def compare(system, guard, xyz, idx, p, control):
    x = xyz[idx]
    shift = dict(aphelion.weights(xyz, system.symmetry, idx, p))["shell"]
    yield "wider", step(system, guard, x, shift, 1.0)
    for name, start in (("initial", x), ("later", control)):
        for mode in ("coarse", "fine"):
            q = start
            blocked = False
            for j in range(1, 4):
                if not blocked:
                    trial = improve(system, guard, xyz, p, q, mode == "fine")
                    blocked = trial is q
                    q = trial
                if j in (1, 3):
                    yield f"{name}.{mode}.{j}", q


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, inputs, prior, columns, names = _ctx
    ctrl, _, rows, ids, _, choices = inputs
    data = capsule.get(base / "zenith", rows[i])
    mask = ~data["fit"]
    points = data["xyz"][mask]
    ref = capsule.get(base / "aphelion", prior[i])["xyz"]
    system = chemistry.prepare(*_t.inputs(_t.ids[i]))
    guard = sluice.Clearance(system)
    require(
        np.array_equal(data["ids"][mask], ids[i, ids[i] >= 0])
        and ephemeris.fingerprint(system.mol, ref[0]) == ctrl["expected"][i]
        and rows[i]["fold"] == ctrl["member"][i],
        "Wrong baseline",
    )
    output = {"truss": ref[0]}
    for tag, (indices, probs) in choices.items():
        k = indices[i]
        n = min(len(points), probs.shape[1])
        xyz = points[:n]
        p = probs[i, :n]
        x = dict(aphelion.propose(system, guard, xyz, k, p))[".shell.whole.1"]
        require(np.array_equal(x, ref[columns[tag]]), "Changed Aphelion control")
        output[tag] = x
        for label, point in compare(system, guard, xyz, k, p, x):
            output[tag + "." + label] = point
    raw = np.stack(list(output.values()))
    require(list(output) == names and np.isfinite(raw).all(), "Missing coordinates")
    entry = capsule.put(out, i, xyz=raw)
    return dict(
        **entry, fold=rows[i]["fold"], positions=len(names), seconds=monotonic() - start
    )


def run(kit, base, out, workers):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        inputs, budget, stamp = aphelion.source(t, base)
        book, proof = daybreak.check(t, base, base / "aphelion")
        n = len(t.ids)
    require(book["inputs"] == stamp and book["models"] == budget, "Changed controls")
    counts = dict(truss=999)
    cols = {}
    for name in aphelion.START:
        cols[name] = book["names"].index(name + ".shell.whole.1")
        counts[name] = counts[name + ".wider"] = budget[name]
        for where in ("initial", "later"):
            for mode in ("coarse", "fine"):
                for j in (1, 3):
                    counts[f"{name}.{where}.{mode}.{j}"] = budget[name]
    _ctx = base, out, inputs, book["rows"], cols, list(counts)
    out.mkdir(exist_ok=False)
    rows = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, r in enumerate(pool.map(one, range(n), chunksize=3), 1):
            rows.append(r)
            if i % 500 == 0 or i in (1, n):
                print(i, len(counts), round(monotonic() - start, 2), flush=True)
    ctrl = inputs[0]
    write(
        out / "manifest.json",
        dict(
            source=sha(__file__),
            training=ctrl["data"],
            control=digest(ctrl),
            names=list(counts),
            models=counts,
            baseline="truss",
            rows=rows,
            frozen=digest(rows),
            seconds=monotonic() - start,
            workers=workers,
            inputs=proof,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
