"""Transfer a fixed orientation decision to the flow of displaced proposals."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.special import softmax

from docking.rapids import sluice
from docking.tributary import chemistry, eddy
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import packet
from . import (
    aphelion,
    capsule,
    daybreak,
    enceladus,
    ephemeris,
    horologe,
    seasons,
    titan,
)
from .samples import require

COMMON = 999 + 1944 + 610


def choices(matrix, previous, models):
    """Provide indices and score distributions. Include every head actually used."""
    prior, teacher, reduced = models
    original = matrix[:5, :330] @ prior
    balance = horologe.decide(original, previous, 1.25)
    ref = softmax(original)
    yield "balance", balance, ref, COMMON + len(prior)
    smooth = matrix @ teacher
    for n in (5, 9):
        pick = horologe.decide(smooth[:n], previous, 0.5)
        yield f"smooth{n}", pick, softmax(smooth[:n]), COMMON + len(teacher)
    for name in enceladus.BUDGET:
        z = matrix[:5] @ reduced[name]
        trial = horologe.decide(z, previous, 0.5)
        used = enceladus.BUDGET[name]
        w = softmax(z)
        if name != "residual":
            yield name, trial, w, COMMON + used
        both = trial if trial == balance else previous
        yield "agree." + name, both, (w + ref) / 2, COMMON + len(prior) + used


def movement(system, guard, points, idx, p):
    x = points[idx]
    residual = dict(aphelion.weights(points[: len(p)], system.symmetry, idx, p))[
        "shell"
    ]
    j = eddy.jacobian(x, system.hinges)
    delta = np.linalg.solve(sluice.metric(j), j.T @ residual)
    trial = sluice.cap(j, delta, radius=0.65, turn=0.32)
    y = (
        eddy.move(x, system.hinges, trial)
        if np.max(np.abs(trial)) >= 1.0e-10
        else x.copy()
    )
    return seasons.adjust(system, y, guard)


def setup(t, base):
    rows, inputs, stamp = titan.read(t, base)
    prior = inputs[4]
    models, weights = enceladus.read(t, base)
    old, ref = daybreak.check(t, base, base / "cassini")
    require(digest(prior) == old["frozen"], "Wrong prior")
    counts = dict(truss=999, flow=3883)
    for name, _, _, count in choices(np.zeros((9, 358)), 0, models[1]):
        if name != "balance":
            counts["flow." + name] = count
        counts["flow." + name + ".shell"] = count
    require(
        len(counts) == 17
        and max(counts.values()) <= 4096
        and counts["flow.balance.shell"] == counts["flow"],
        "Excessive coefficient cost",
    )
    meta = dict(
        source=sha(__file__),
        control=ref,
        features=stamp,
        heads=weights,
        protocol=sha(aphelion.__file__),
    )
    return (rows, prior, models, inputs[2], inputs[5]), counts, meta


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, inputs, names = _ctx
    rows, prior, models, ctrl, col = inputs
    r = rows[i]
    k = r["fold"]
    data = capsule.get(base / "titan", r)
    x, y = data["x"], data["xyz"]
    old = capsule.get(base / "cassini", prior[i])["xyz"]
    s = chemistry.prepare(*_t.inputs(_t.ids[i]))
    guard = sluice.Clearance(s)
    require(
        k == ctrl["member"][i]
        and ephemeris.fingerprint(s.mol, old[0]) == ctrl["expected"][i],
        "Wrong control",
    )
    results = dict(truss=old[0], flow=old[col])
    for name, j, p, count in choices(x, r["original"], models[k]):
        require(
            count <= 4096 and 0 <= j < len(p) <= len(y) and abs(p.sum() - 1.0) < 1e-8,
            "Inconsistent selector",
        )
        if name == "balance":
            require(
                j == r["choice"]
                and ephemeris.fingerprint(s.mol, old[col])
                == ephemeris.fingerprint(s.mol, y[j]),
                "Cassini decision changed",
            )
        else:
            results["flow." + name] = y[j]
        results["flow." + name + ".shell"] = movement(s, guard, y, j, p)
    raw = np.stack(list(results.values()))
    require(list(results) == names and np.isfinite(raw).all(), "Missing prediction")
    rec = capsule.put(out, i, xyz=raw)
    return dict(**rec, fold=k, positions=len(names), seconds=monotonic() - start)


def run(kit, base, out, workers):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        inputs, counts, proof = setup(t, base)
        size = len(t.ids)
    _ctx = base, out, inputs, list(counts)
    rows = []
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(
        workers, mp_context=mp.get_context("fork"), initializer=init, initargs=(kit,)
    ) as pool:
        for i, r in enumerate(pool.map(one, range(size), chunksize=4), 1):
            rows.append(r)
            if i % 500 == 0 or i in (1, size):
                print(i, len(counts), round(monotonic() - start, 2), flush=True)
    ctrl = inputs[3]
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
