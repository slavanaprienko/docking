"""Syzygy. Estimate one contact energy from scores and local corrections.

The original displacement field is reconstructed as a check. The joint
penalty uses both sets of derivative observations. The inference side
retains only a single 2,553-coefficient energy per variant.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import solve

from docking.keystone import truss
from docking.tributary import chemistry
from research.keystone.truss import fit_score, project
from research.rapids import current, loom
from research.tributary.kit import Training, sha, digest, load, write
from . import capsule, equinox, heliograph, libration, pendulum, sunline
from .samples import require


CORE = 609
D = CORE + libration.WIDTH
GAMMAS = (0.01, 0.1, 1.0)
PENALTY = (0.01, 0.05)


def roster():
    return [
        *(f"rank.{r:g}" for r in PENALTY),
        *("one." + k for k in pendulum.SETS),
        *(f"{name}.{s:g}" for name in ("joint", "smooth") for s in GAMMAS),
    ]


def ridge(gram, reg):
    scale = np.maximum(gram.diagonal(), 0.04)
    scale[[truss.COLUMNS.index(v) for v in truss.BURIED]] *= 0.5
    scale[:CORE] *= 0.01
    scale[CORE:] *= reg
    return np.diag(scale)


def line(gram, rhs, prior):
    """Solve in the score space spanned by the original terms and one potential."""
    gate = gram[:CORE, CORE:] @ prior
    var = prior @ gram[CORE:, CORE:] @ prior
    require(np.isfinite(var) and var > 0, "No variation in extra score")
    sub = np.empty((CORE + 1, CORE + 1))
    sub[:-1, :-1] = gram[:CORE, :CORE]
    sub[-1, :-1] = sub[:-1, -1] = gate
    sub[-1, -1] = var
    penalty = ridge(sub, 0.01)
    penalty[-1, -1] = 0.01 * var
    b = np.r_[rhs[:CORE], prior @ rhs[CORE:]]
    w = solve(sub + penalty, b, assume_a="pos")
    return np.r_[w[:-1], w[-1] * prior], float(w[-1])


def coupled(gram, rhs, h, center, scale, gamma):
    """Return rank fits with matched nonzero and zero derivative targets."""
    require(gamma > 0 and scale > 0, "Invalid force scale")
    g = gram + ridge(gram, 0.01)
    q = (gamma / scale) * h
    g[CORE:, CORE:] += q
    y = np.column_stack((rhs, rhs))
    y[CORE:, 0] += q @ center
    return solve(g, y, assume_a="pos")


def estimates(eq, original, forces):
    g, b, m = eq["rank"]
    g, rhs = g / m, b[:, 1] / m
    core = fit_score(g[:CORE, :CORE], rhs[:CORE])
    er = float(np.max(abs(core - original)))
    h, y, n = eq["motion"]
    require(n > 0 and m > 0, "Missing training examples")
    h = h + pendulum.RIDGE * np.diag(
        np.maximum(h.diagonal(), h.diagonal().mean() * 0.02)
    )
    check = solve(h, y, assume_a="pos")
    prior = forces["both.oriented"]
    em = float(np.max(abs(check - prior)))
    require(er < 1e-5 and em < 1e-5, f"Control drift rank {er} move {em}")
    params = {}
    for r in PENALTY:
        params[f"rank.{r:g}"] = solve(g + ridge(g, r), rhs, assume_a="pos")
    amplitudes = {}
    for k in pendulum.SETS:
        params["one." + k], amplitudes[k] = line(g, rhs, forces[k + ".oriented"])
    for s in GAMMAS:
        fits = coupled(g, rhs, h, amplitudes["both"] * prior, prior @ h @ prior, s)
        for k, v in zip(("joint", "smooth"), fits.T, strict=True):
            params[f"{k}.{s:g}"] = v
    require(
        set(params) == set(roster())
        and all(w.shape == (D,) and np.isfinite(w).all() for w in params.values()),
        "Invalid energy comparison",
    )
    return dict(
        weights={k: v.tolist() for k, v in params.items()},
        amplitudes=amplitudes,
        error=[er, em],
        mass=m,
        directions=n,
    )


def inputs(t, base):
    _, rows, labels, registry, key = equinox.verified(t, base, base / "equinox.json")
    forces, _, proof = pendulum.read(t, base, base / "pendulum.json")
    stamp = dict(
        control=key,
        energy=proof,
        code=sha(__file__),
        objective=sha(current.__file__),
        links=sha(pendulum.__file__),
        terms=libration.source(),
        data=t.provenance(),
    )
    return rows, labels, registry, forces, stamp


def ranking(job):
    mask, ids = job
    base, rows, labels, weights = _rank
    batch = []
    for i in ids:
        record = capsule.get(base / "orrery", rows[i])
        label = capsule.get(base / "quadrant", labels[i])
        system = chemistry.prepare(*pendulum._kit.inputs(pendulum._kit.ids[i]))
        a, b = record["counts"][:2]
        region = slice(a, a + b)
        require(
            np.array_equal(system.symmetry, record["symmetry"]), "Changed atom order"
        )
        raw = record["x"][:, region].T.copy()
        values = libration.Potential(system).batch(record["xyz"][region], False)[0]
        x = np.column_stack((project(raw), values.astype("f")))
        d = label["d"][region]
        require(len(x) == len(d) == len(label["y"]), "Bad Reach stream")
        case = loom.Alternative(x, label["y"], weights[i], d, None)
        batch.append(current.preference(case, x, d))
    return mask, len(ids), equinox.stats(batch)


def train(kit, base, model, workers):
    global _rank
    start = monotonic()
    with Training(kit) as t:
        rows, labels, registry, forces, stamp = inputs(t, base)
        maps, _ = pendulum.epicycle.read(t, base)
        weights = np.array([t.data.rows[k]["weight"] for k in t.ids])
        _rank = base, rows, labels, weights
        pendulum._context = base, rows, labels, maps, weights
        memberships = equinox.memberships(t)

        def jobs(n):
            return [
                (mask, ids[j : j + n])
                for mask, ids in memberships.items()
                for j in range(0, len(ids), n)
            ]

        result = {(k,): {} for k in range(1, 6)}
        total = sum(map(len, memberships.values()))
        with ProcessPoolExecutor(
            workers,
            initializer=pendulum.init,
            initargs=(kit,),
            mp_context=mp.get_context("fork"),
        ) as pool:
            n = 0
            for mask, count, info in pool.map(ranking, jobs(64)):
                equinox.add(result, [(k,) for k in mask], "rank", info)
                n += count
                if n % 500 < count or n == total:
                    print("Rank", n, round(monotonic() - start, 1), flush=True)
            require(n == total, "Incomplete ranking")
            n = 0
            for mask, count, _, blocks in pool.map(pendulum.batch, jobs(96)):
                for value in blocks:
                    if value is not None:
                        g, b, u = value
                        equinox.add(
                            result,
                            [(k,) for k in mask],
                            "motion",
                            (g.astype(float), b.astype(float), u),
                        )
                n += count
                if n % 500 < count or n == total:
                    print("Derivatives", n, round(monotonic() - start, 1), flush=True)
            require(n == total, "Incomplete motion")
        fits = {}
        for pair, eq in result.items():
            train_keys, held = equinox.split(t, pair)
            row = estimates(eq, registry[pair][0]["reach"], forces[pair])
            fits[equinox.key(pair)] = dict(
                train=digest(train_keys), check=digest(held), **row
            )
            print(
                pair,
                row["error"],
                row["amplitudes"],
                round(monotonic() - start, 1),
                flush=True,
            )
        write(model, dict(source=stamp, models=fits, sealed=digest(fits)))


def read(t, base, model):
    rows, labels, registry, _, stamp = inputs(t, base)
    book = load(model)
    fits = book["models"]
    require(
        book["source"] == stamp
        and digest(fits) == book["sealed"]
        and set(fits) == {str(k) for k in range(1, 6)},
        "Unverified Syzygy energy",
    )
    names = ["reach", *roster()]
    matrices = {}
    for k, (train, check) in enumerate(t.folds, 1):
        m = fits[str(k)]
        require(
            m["train"] == digest(train)
            and m["check"] == digest(check)
            and len(m["error"]) == 2
            and all(0 <= v < 1e-5 for v in m["error"])
            and set(m["weights"]) == set(roster()),
            "Wrong fit or control",
        )
        weights = np.array([m["weights"][name] for name in roster()]).T.copy()
        require(
            weights.shape == (D, len(roster())) and np.isfinite(weights).all(),
            "Incorrect terms",
        )
        original, force = registry[k,]
        matrices[k] = original["reach"], weights, force
    return rows, labels, matrices, names, digest(book), stamp["control"]


def energies(data, system, model):
    original, weights, _ = model
    raw = data["x"].T.copy()
    control = raw @ truss.expand(original)
    terms = libration.Potential(system).batch(data["xyz"], False)[0].astype("f")
    score = project(raw) @ weights[:CORE] + terms @ weights[CORE:]
    require(np.isfinite(score).all(), "Nonfinite scores")
    return np.column_stack((control, score))


def choose(i):
    base, rows, matrices = _stage
    record = rows[i]
    training = pendulum._kit
    system = chemistry.prepare(*training.inputs(training.ids[i]))
    data = capsule.get(base / "orrery", record)
    require(np.array_equal(system.symmetry, data["symmetry"]), "Changed topology")
    score = energies(data, system, matrices[record["fold"]])
    return np.stack([heliograph.pick(system, data["xyz"], z) for z in score.T])


def freeze(kit, base, model, out, workers):
    global _stage
    start = monotonic()
    with Training(kit) as t:
        rows, _, matrices, names, proof, _ = read(t, base, model)
    _stage = base, rows, matrices
    out.mkdir(exist_ok=False)
    table = np.empty((len(rows), len(names), heliograph.ENTRIES), np.int32)
    with ProcessPoolExecutor(
        workers,
        initializer=pendulum.init,
        initargs=(kit,),
        mp_context=mp.get_context("fork"),
    ) as pool:
        for j, block in enumerate(pool.map(choose, range(len(rows)), chunksize=4), 1):
            table[j - 1] = block
            if j == 1 or j % 500 == 0 or j == len(rows):
                print(j, round(monotonic() - start, 2), flush=True)
    heliograph.valid(table, [r["poses"] for r in rows])
    path = out / "placements.npy"
    np.save(path, table, allow_pickle=False)
    write(
        out / "manifest.json",
        dict(
            source=sha(__file__),
            procedure=sha(heliograph.__file__),
            models=names,
            fit=proof,
            dimensions=dict.fromkeys(names[1:], D),
            choices=sha(path),
            seconds=monotonic() - start,
            workers=workers,
        ),
    )


def replay(path, proof, names, rows):
    stamp = load(path / "manifest.json")
    p = path / "placements.npy"
    require(
        stamp["source"] == sha(__file__)
        and stamp["procedure"] == sha(heliograph.__file__)
        and stamp["fit"] == proof
        and stamp["models"] == names
        and stamp["dimensions"] == dict.fromkeys(names[1:], D)
        and stamp["choices"] == sha(p),
        "Unverified spatial choices",
    )
    table = np.load(p, allow_pickle=False)
    require(
        table.shape == (len(rows), len(names), heliograph.ENTRIES), "Missing choices"
    )
    heliograph.valid(table, [r["poses"] for r in rows])
    return table, stamp


def score(kit, base, model, path, out):
    with Training(kit) as t:
        rows, labels, _, names, proof, ref = read(t, base, model)
        table, stamp = replay(path, proof, names, rows)
        result, selected = sunline.diagnostics(
            t, base, labels, names, table, stamp, ref
        )
        write(
            out,
            dict(
                source=sha(__file__),
                predictions=digest(stamp),
                geometry=result,
                poses=sum(r["poses"] for r in rows),
                selected=selected,
            ),
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "model"):
        p.add_argument(k, type=Path)
    p.add_argument("--predict", type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.score:
        score(a.kit, a.base, a.model, a.predict, a.score)
    elif a.predict:
        freeze(a.kit, a.base, a.model, a.predict, a.workers)
    else:
        train(a.kit, a.base, a.model, a.workers)
