"""Fit one displacement potential on residuals of doubly excluded poses."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import solve

from docking.tributary import chemistry
from research.tributary.kit import Training, sha, digest, load, write
from research.tributary.sample import packet
from . import (
    azimuth,
    capsule,
    epicycle,
    equinox,
    libration,
    pendulum,
    roseglass,
    sundial,
)
from .samples import require

KINDS = ("first", "all", "edge")
PENALTIES = (0.05, 0.50)


def amounts(dist, slot):
    """Normalized within-complex weights for all three comparisons."""
    d = np.asarray(dist)
    pos = np.asarray(slot)
    require(
        len(d) > 0
        and len(d) == len(pos)
        and np.isfinite(d).all()
        and min(d) >= 0
        and max(d) <= 3.5
        and min(pos) >= 0
        and max(pos) < 5
        and len(np.unique(pos)) == len(pos),
        "Invalid training modes",
    )
    raw = 1.0 / np.sqrt(pos + 1.0)
    mid = np.exp(-0.5 * ((d - 2) / 0.58) ** 2)
    w = np.stack((pos == 0, raw, raw * mid)).astype(float)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
    w[2] *= mid.max()
    return w


def source(t, base):
    s = sundial.read(t, base / "early")
    _, links, rows, _, key = azimuth.verified(
        t, base, base / "equinox.json", base / "azimuth"
    )
    require(
        s.header["input"] == key and s.header["criterion"] == "RMSD and clearance",
        "Invalid displacement targets",
    )
    maps, verified = epicycle.read(t, base)
    models, sizes, proof = pendulum.read(t, base, base / "pendulum.json")
    pairs = roseglass.allocation(s)
    permitted = {p: set(equinox.split(t, p)[0]) for p in equinox.KEYS}
    for j, p in enumerate(pairs):
        i = s.case[j]
        require(
            t.ids[i] not in permitted[p]
            and (int(s.fold[j]), p) in links[i]
            and len(p) == 2 - int(s.held[j]),
            "Incomplete upstream exclusion",
        )
    require(sizes["both.oriented"] == libration.WIDTH, "Wrong field")
    stamp = dict(
        code=sha(__file__),
        targets=verified,
        matrix=digest(s.header),
        nested=digest(pairs),
        generator=key,
        core=proof,
        coefficient_count=libration.WIDTH,
    )
    return s, rows, maps, {k: models[k,]["both.oriented"] for k in range(1, 6)}, stamp


def fit(g, b, prior, gamma):
    require(
        np.isfinite(g).all()
        and np.isfinite(b).all()
        and np.isfinite(prior).all()
        and len(prior) == len(b)
        and gamma > 0
        and g.trace() > 0,
        "Invalid tangent fit",
    )
    diag = gamma * np.maximum(g.diagonal(), 0.02 * g.diagonal().mean())
    rhs = np.column_stack((b, b + diag * prior))
    return solve(g + np.diag(diag), rhs, assume_a="pos")


def init(kit):
    global _kit
    _kit = packet(kit)


def tensors(s, rows, maps, base, j, k):
    require(s.fold[j] == k and not s.held[j], "Cannot use check or other fold")
    i = s.case[j]
    record = capsule.get(base / "azimuth", rows[i])
    sel = np.flatnonzero((record["origin"] == 0) & (record["fold"] == k))[:5]
    g = s.grid[j, :5]
    ids = g[g >= 0]
    dist = s.d[ids]
    require(
        len(sel) == len(ids)
        and np.array_equal(s.raw[ids], record["raw"][sel])
        and np.isfinite(dist).all(),
        "Unmatched nested poses",
    )
    take = np.flatnonzero(dist <= 3.5)
    if not len(take):
        return
    weights = amounts(dist[take], take)
    system = chemistry.prepare(*_kit.inputs(_kit.ids[i]))
    potential = libration.Potential(system)
    target = capsule.get(base / "epicycle", maps[i])
    for m, v in enumerate(take):
        x = record["xyz"][sel[v]]
        goal = epicycle.closest(x, target["positions"], target["order"], dist[v])
        x, y = potential.example(x, goal)
        yield (
            x.astype("f"),
            y.astype("f"),
            weights[:, m] * np.sqrt(s.weight[j]) / len(y),
        )


def block(job):
    k, ids = job
    arrays = [[], [], []]
    n = np.zeros(len(KINDS), int)
    for j in ids:
        for x, y, w in tensors(*_context, j, k):
            n += w > 0
            arrays[0].append(x)
            arrays[1].append(y)
            arrays[2].append(np.tile(w.astype("f"), (len(x), 1)))
    if not arrays[0]:
        return k, len(ids), n, [None] * len(KINDS)
    x, y, w = map(np.concatenate, arrays)
    result = []
    for row in w.T:
        nz = row > 0
        a = np.sqrt(row[nz])
        if len(a):
            design = x[nz] * a[:, None]
            result.append((design.T @ design, design.T @ (y[nz] * a), len(a)))
        else:
            result.append(None)
    return k, len(ids), n, result


def run(kit, base, out, workers):
    global _context
    start = monotonic()
    with Training(kit) as t:
        s, rows, maps, priors, stamp = source(t, base)
        _context = s, rows, maps, base
        jobs = []
        for k in range(1, 6):
            fit_rows, _ = s.split(k)
            jobs.extend(
                (k, fit_rows[j : j + 160]) for j in range(0, len(fit_rows), 160)
            )
        entries = {k: {} for k in priors}
        counts = np.zeros((5, len(KINDS)), int)
        n = np.zeros(5, int)
        models = {}
        with ProcessPoolExecutor(
            workers,
            initializer=init,
            initargs=(kit,),
            mp_context=mp.get_context("fork"),
        ) as pool:
            for k, amount, used, parts in pool.map(block, jobs):
                n[k - 1] += amount
                counts[k - 1] += used
                for name, value in zip(KINDS, parts, strict=True):
                    if value is not None:
                        a, b, u = value
                        equinox.add(
                            entries, [k], name, (a.astype(float), b.astype(float), u)
                        )
                if n.sum() % 1000 < amount:
                    print(
                        "Nested lists",
                        int(n.sum()),
                        round(monotonic() - start, 1),
                        flush=True,
                    )
        for k, (train, check) in enumerate(t.folds, 1):
            require(
                len(train) == n[k - 1] and counts[k - 1].min() > 0,
                "Missing training rows",
            )
            params = {}
            for key in KINDS:
                g, b, _ = entries[k][key]
                for r in PENALTIES:
                    z = fit(g, b, priors[k], r)
                    for label, w in zip(("direct", "prior"), z.T, strict=True):
                        params[f"{key}.{label}.{r:g}"] = w.tolist()
            models[str(k)] = dict(
                train=digest(train),
                check=digest(check),
                counts=counts[k - 1].tolist(),
                weights=params,
            )
            print(k, counts[k - 1], round(monotonic() - start, 2), flush=True)
        write(out, dict(source=stamp, models=models, sealed=digest(models)))


def read(t, base):
    _, _, _, prior, stamp = source(t, base)
    book = load(base / "perihelion.json")
    data = book["models"]
    require(
        stamp == book["source"] and digest(data) == book["sealed"] and len(data) == 5,
        "Unrecognized correction",
    )
    tags = [
        f"{k}.{label}.{r:g}"
        for k in KINDS
        for r in PENALTIES
        for label in ("direct", "prior")
    ]
    models = {}
    for k, (train, check) in enumerate(t.folds, 1):
        m = data[str(k)]
        require(
            m["train"] == digest(train)
            and m["check"] == digest(check)
            and set(m["weights"]) == set(tags),
            "Wrong late training exclusion",
        )
        models[k] = {
            "base": prior[k],
            **{name: np.array(m["weights"][name]) for name in tags},
        }
        require(
            all(
                v.shape == (libration.WIDTH,) and np.isfinite(v).all()
                for v in models[k].values()
            ),
            "Invalid late weights",
        )
    return models, digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
