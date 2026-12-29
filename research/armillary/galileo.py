"""Paired comparison of the new loss against frozen Aphelion controls."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.special import softmax

from docking.rapids import ford, sluice
from docking.tributary import chemistry, eddy
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import packet
from . import (
    almagest,
    aphelion,
    capsule,
    copernicus,
    daybreak,
    deferent,
    ephemeris,
    pleiades,
    seasons,
)
from .samples import require


CONTROLS = ("smooth", "agree")


def logits(t, base):
    fit = load(base / "copernicus.json")
    stages, source, folds = copernicus.inputs(t, base)
    s, x, raw, _ = stages
    require(
        fit["source"] == source
        and fit["seal"] == digest(fit["models"])
        and set(fit["models"]) == set(copernicus.trials()),
        "Unverified risk model",
    )
    values = {name: np.full((len(t.ids), 9), np.nan) for name in fit["models"]}
    for k, proof in folds:
        _, check = s.split(k)
        features, ok = pleiades.design(s, x, raw, check, 9, True)
        for name, records in fit["models"].items():
            model = records[str(k)]
            beta = np.array(model["beta"])
            require(
                model["train"] == proof
                and beta.shape == (358,)
                and np.isfinite(beta).all(),
                "Wrong outer exclusion",
            )
            z = features @ beta
            values[name][s.case[check]] = np.where(ok, z, -np.inf)
    require(
        all(
            np.all(v[:, 0] == 0)
            and not np.isnan(v).any()
            and np.array_equal(np.isfinite(v), s.grid[s.check, :9] >= 0)
            for v in values.values()
        ),
        "Missing decisions",
    )
    return s, values, digest(fit)


def new_pick(ctrl, z, old, balance):
    if ctrl == "smooth":
        return almagest.keep(z, old, 0.5)
    require(ctrl == "agree", "Unknown control")
    replacement = almagest.keep(z[:, :5], old, 0.5)
    return np.where(replacement == balance, replacement, old)


def designs(inputs, extra, balance):
    _, _, _, _, old, decisions = inputs
    plans = {}
    budget = {"truss": 999}
    for control in CONTROLS:
        choice, p = decisions[control]
        prior = np.pad(p, ((0, 0), (0, 9 - p.shape[1])))
        base = {"smooth": 3301, "agree": 3631}[control]
        budget[control] = base
        plans[control] = (choice, prior, "shell")
        for label, (kernel, _, _, joint) in copernicus.trials().items():
            z = extra[label]
            probability = softmax(z, axis=1)
            name = f"{control}.{label}"
            plans[name + ".move"] = (choice, probability, kernel)
            plans[name + ".average"] = (choice, (probability + prior) * 0.5, kernel)
            budget[name + ".move"] = base + 358
            budget[name + ".average"] = base + 358
            if joint:
                new = new_pick(control, z, old, balance)
                plans[name + ".only"] = (new, None, None)
                plans[name + ".both"] = (new, probability, kernel)
                budget[name + ".only"] = base
                budget[name + ".both"] = base
    require(
        max(budget.values()) <= 4096 and list(budget)[1:] == list(plans), "Invalid path"
    )
    return plans, budget


def source(t, base):
    inputs, _, origin = aphelion.source(t, base)
    s, z, stamp = logits(t, base)
    prior, control = daybreak.check(t, base, base / "aphelion")
    old = almagest.read(base, almagest.analemma, s)
    balance = np.asarray(old["choices"]["response.rings.5.first.hold1.25"])
    require(
        prior["inputs"] == origin and np.array_equal(inputs[3], s.grid[s.check, :9]),
        "Mismatch with frozen controls",
    )
    plans, budget = designs(inputs, z, balance)
    columns = {k: prior["names"].index(k + ".shell.whole.1") for k in CONTROLS}
    return (
        (inputs[:5], prior["rows"], columns, plans),
        budget,
        dict(fit=stamp, original=control),
    )


def group(system, xyz, idx):
    x = xyz[idx]
    mapped, d2 = ford.closest(x, xyz, system.symmetry)
    j = eddy.jacobian(x, system.hinges)
    vectors = np.linalg.solve(
        sluice.metric(j), j.T @ (mapped - x).reshape(len(xyz), -1).T
    )
    weights = {
        name: np.exp(deferent.log_kernel(d2[None], np.array([idx]), name)[0])
        for name in aphelion.KERNELS
    }
    return vectors, weights, j


def adjust(system, xyz, guard, idx, probs, kind, cache):
    x = xyz[idx]
    if probs is None:
        return x
    if idx not in cache:
        cache[idx] = group(system, xyz, idx)
    vec, kernels, j = cache[idx]
    w = probs[: len(xyz)] * kernels[kind]
    require(np.isfinite(w).all() and w.sum() > 0, "Invalid vote")
    u = vec @ (w / w.sum())
    delta = sluice.cap(j, u, radius=0.65, turn=0.32)
    p = (
        eddy.move(x, system.hinges, delta)
        if np.max(np.abs(delta)) >= 1.0e-10
        else x.copy()
    )
    return seasons.adjust(system, p, guard)


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, inputs, prior, columns, plans = _ctx
    ctrl, old, rows, ids, original = inputs
    system = chemistry.prepare(*_t.inputs(_t.ids[i]))
    guard = sluice.Clearance(system)
    record = capsule.get(base / "zenith", rows[i])
    mask = ~record["fit"]
    xyz = record["xyz"][mask]
    ref = capsule.get(base / "escapement", old[i])["xyz"]
    controls = capsule.get(base / "aphelion", prior[i])["xyz"]
    require(
        rows[i]["fold"] == ctrl["member"][i]
        and np.array_equal(ids[i, ids[i] >= 0], record["ids"][mask])
        and np.array_equal(xyz[original[i]], ref[1])
        and ephemeris.fingerprint(system.mol, ref[0]) == ctrl["expected"][i]
        and np.array_equal(controls[0], ref[0]),
        "Wrong baseline",
    )
    outputs = [ref[0]]
    cache = {}
    for name, (picks, distribution, kind) in plans.items():
        idx = picks[i]
        p = None if distribution is None else distribution[i]
        if name in columns:
            m = min(len(xyz), 5 if name == "agree" else 9)
            point = dict(aphelion.propose(system, guard, xyz[:m], idx, p[:m]))[
                ".shell.whole.1"
            ]
            require(np.array_equal(controls[columns[name]], point), "Changed movement")
            replay = adjust(system, xyz, guard, idx, p, kind, cache)
            require(
                np.allclose(replay, point, atol=1.0e-9, rtol=0),
                "Movement implementations disagree",
            )
        else:
            point = adjust(system, xyz, guard, idx, p, kind, cache)
        outputs.append(point)
    z = np.stack(outputs)
    require(np.isfinite(z).all(), "Proposed invalid coordinates")
    rec = capsule.put(out, i, xyz=z)
    return dict(
        **rec, positions=len(z), fold=rows[i]["fold"], seconds=monotonic() - start
    )


def run(kit, base, out, workers):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        inputs, budget, proof = source(t, base)
        size = len(t.ids)
    _ctx = base, out, *inputs
    out.mkdir(exist_ok=False)
    rows = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, r in enumerate(pool.map(one, range(size), chunksize=3), 1):
            rows.append(r)
            if i % 500 == 0 or i in (1, size):
                print(i, len(budget), round(monotonic() - start, 2), flush=True)
    ctrl = inputs[0][0]
    write(
        out / "manifest.json",
        dict(
            source=sha(__file__),
            training=ctrl["data"],
            control=digest(ctrl),
            names=list(budget),
            models=budget,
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
