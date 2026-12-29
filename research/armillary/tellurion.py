"""Tellurion. Fit context-dependent weights for orientation comparisons.

All interactions multiply a physical measurement by a query-level number.
Center and scale the latter on the training partition. Fold these constants
into the linear score before making predictions on other proteins.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from research.tributary.kit import Training, digest
from . import bezel, kepler, libration, mariner, pleiades, sundial
from .samples import require


MOLECULE = ("atoms", "rotors", "flatness", "charged", "neutral_polar", "query_aromatic")
SITE = ("density", "metals", "balance", "offset", "spread", "concentration")
LANDSCAPE = ("effective", "agreement", "spread", "surface", "polar")
# 13 original summaries, six local-energy components and 27 contributions
# averaged over the supporting placements.
INTERACT = np.r_[0:13, 267, 268, 270, 271, 272, 277, 330:357]
BLOCKS = dict(
    constant=[],
    molecule=list(range(6)),
    site=list(range(6, 12)),
    inputs=list(range(12)),
    landscape=list(range(12, 17)),
    all=list(range(17)),
)
WIDTH = 357


def characterize(x):
    require(
        x.ndim == 2 and x.shape[1] == len(mariner.NAMES) and np.isfinite(x).all(),
        "Invalid input description",
    )
    table = x[:, [mariner.NAMES.index(n) for n in (*MOLECULE, *SITE)]].copy()
    require(table[:, 0].min() > 0, "Empty molecule")
    table[:, 4:6] /= table[:, 0, None]
    return table


def intrinsic(v):
    require(
        v.ndim == 3 and v.shape[2] == 27 and np.isfinite(v).all(), "Incomplete votes"
    )
    w = np.exp(2.5 * (v[:, :, 0] - v[:, :, 0].max(1, keepdims=True)))
    w /= w.sum(1, keepdims=True)
    return np.column_stack(
        (
            1 / (w * w).sum(1),
            (v[:, :, 3] * w).sum(1),
            np.std(v[:, :, 0], axis=1),
            np.std(v[:, :, 12], axis=1),
            np.std(v[:, :, 11], axis=1),
        )
    )


def calibrate(z):
    mu = z.mean(0)
    scale = np.maximum(z.std(0), 1.0e-4)
    return mu, scale


def project(x, z, cols):
    require(
        len(x) == len(z) and len(x.shape) == 2 and len(z.shape) == 2,
        "Bad shape for context",
    )
    if not z.shape[1]:
        return np.ascontiguousarray(x, dtype=float)
    terms = (z[:, :, None] * x[:, None, cols]).reshape(len(x), -1)
    return np.column_stack((x, terms)).astype(float, copy=False)


def collapse(beta, mu, scale, cols, dim):
    require(
        mu.shape == scale.shape
        and len(beta) == 1 + dim + len(mu) * len(cols)
        and np.isfinite(beta).all()
        and (scale > 0).all()
        and len(np.unique(cols)) == len(cols),
        "Wrong interaction coefficients",
    )
    direct = beta[: 1 + dim].copy()
    other = beta[dim + 1 :].reshape(len(mu), len(cols)) / scale[:, None]
    direct[1 + cols] -= mu @ other
    return np.r_[direct, other.ravel()]


def linear(x, z, i, w, y, offset, cost):
    direct, columns = x.shape[1], INTERACT
    mean, sd = calibrate(z)
    d = project(x, (z[i] - mean) / sd, columns)
    data = np.column_stack((offset, d))
    magnitude = np.sqrt(np.maximum(1.0e-6, w @ (data * data)))
    magnitude[0] = 1.0
    ridge = np.full(len(magnitude), 0.04)
    ridge[0] *= 0.15
    ridge[1] *= 0.10
    ridge[1 + direct :] = cost
    weight = bezel.solve(data / magnitude, y, w, ridge) / magnitude
    beta = collapse(weight, mean, sd, columns, direct)
    return beta, mean, sd, weight


def features(s, raw, x):
    h = np.arange(len(s.case))
    u, _, v, legal = kepler.get_arrays(s, raw, x, h, 9, 0, "mean")
    grid = s.grid[:, :9]
    extra = np.zeros((len(s.x), WIDTH), float)
    extra[grid[legal]] = u[legal]
    return extra, intrinsic(v)


def task(job):
    s, x, context, folds, meta, control = _state
    name, cost, n, loss = job
    columns = BLOCKS[name]
    z = context[:, columns]
    tag = f"{name}.{cost:g}.{n}.{loss}"
    start = monotonic()
    ztable = np.full((len(s.check), n), np.nan)
    parameters = {}
    for k, (allowed, _) in enumerate(folds, 1):
        train, check = s.split(k)
        i, a, b, offset, y, w = kepler.edges(s, train, n, loss)
        grid = s.grid[train, :n]
        diff = x[grid[i, b]] - x[grid[i, a]]
        beta, mu, sd, fitted = linear(diff, z[train], i, w, y, offset, cost)
        ix = s.grid[check, :n]
        j, slot = np.nonzero(ix >= 0)
        base = x[ix[j, slot]] - x[ix[j, 0]]
        case = z[check[j]]
        # Score only the original per-query input. No fitted mean or scale
        # needs to be stored, or recomputed on a new batch.
        value = project(base, case, INTERACT) @ beta[1:] + (slot > 0) * beta[0]
        previous = (
            project(base, (case - mu) / sd, INTERACT) @ fitted[1:]
            + (slot > 0) * fitted[0]
        )
        require(
            np.allclose(previous, value, rtol=1.0e-8, atol=1.0e-8),
            "Folding normalization changed the score",
        )
        row = np.full(ix.shape, -np.inf)
        row[j, slot] = value
        ztable[s.case[check]] = row
        parameters[str(k)] = dict(train=digest(allowed), beta=beta.tolist())
    count = 915 + libration.WIDTH + len(beta)
    require(
        count + 84 <= 4096 and not np.isnan(ztable).any(), "Over budget or unscored"
    )
    record = dict(
        count=count, weights=parameters, source=meta, source_hash=meta["source_hash"]
    )
    picks, models = pleiades.choices(ztable, s.choice[s.check], n, tag, record)
    if not columns:
        for key, v in picks.items():
            old = key.replace("constant.0.", "mean.start.")
            require(np.array_equal(v, control[old]), "Mismatched constant version")
    print(tag, count, round(monotonic() - start, 2), flush=True)
    return picks, models


def run(kit, base, out, workers):
    global _state
    from research.tributary.kit import load

    with Training(kit) as t:
        x, raw, s, folds, meta = pleiades.setup(t, base)
        m, proof = mariner.read(t, base / "mariner.json")
        direct, land = features(s, raw, x)
        context = np.column_stack((characterize(m)[s.case], land))
        original = load(base / "kepler.json")
        require(
            original["study"] == digest(s.header)
            and original["predictions"] == digest(original["choices"]),
            "Unverified controls",
        )
        meta = dict(
            **meta,
            input=proof,
            observations=list(MOLECULE + SITE + LANDSCAPE),
            interact=INTERACT.tolist(),
            control=digest(original),
        )
        _state = s, direct, context, folds, meta, original["choices"]
        del x, raw
        trials = [
            (key, penalty, n, loss)
            for key in BLOCKS
            for penalty in ((0.0,) if key == "constant" else (0.04, 0.16))
            for n, loss in kepler.LIMITS
        ]
        choices = {}
        models = {}
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            for c, m in pool.map(task, trials):
                choices.update(c)
                models.update(m)
        require(len(models) == 3 * len(trials), "Incomplete context comparisons")
        sundial.save(out, s, __file__, models, choices)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
