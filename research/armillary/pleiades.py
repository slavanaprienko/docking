"""Pleiades. Fit the probability that the best orientation is one of the valid ones.

The solver can share credit between distinct successes for the same query.
It has no access to an upstream selector's decisions on a fitting example.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from research.tributary.kit import Training, digest
from . import constellation, dial, kepler, libration, sundial
from .samples import require


@dataclass
class Conditional:
    """Penalized negative log likelihood for sets of acceptable alternatives."""

    x: np.ndarray
    rows: np.ndarray
    slots: np.ndarray
    legal: np.ndarray
    logtarget: np.ndarray
    weights: np.ndarray
    ridge: np.ndarray
    mass: bool

    def __call__(self, beta):
        scores = np.full(self.legal.shape, -np.inf)
        scores[self.rows, self.slots] = self.x @ beta
        norm = logsumexp(scores, axis=1, keepdims=True)
        residual = np.exp(scores - norm)
        if self.mass:
            good = logsumexp(scores + self.logtarget, axis=1, keepdims=True)
            residual -= np.exp(scores + self.logtarget - good)
            nll = norm[:, 0] - good[:, 0]
        else:
            desired = np.exp(self.logtarget)
            residual -= desired
            nll = norm[:, 0] - (desired * np.where(self.legal, scores, 0.0)).sum(1)
        err = (self.weights[:, None] * residual)[self.rows, self.slots]
        value = self.weights @ nll + 0.5 * (self.ridge @ (beta * beta))
        return value, self.x.T @ err + self.ridge * beta


def targets(distance, y, legal, goal):
    """Return unnormalized membership for the set loss and log probabilities otherwise."""
    require(
        goal in ("set", "uniform", "tight", "soft")
        and distance.shape == legal.shape == y.shape
        and legal.dtype.kind == "b"
        and np.isin(y[legal], [0, 1]).all()
        and np.isfinite(distance[legal]).all()
        and np.min(distance[legal]) >= 0
        and not np.any(legal & (y == 1) & (distance > 2)),
        "Incomplete fitting labels",
    )
    hit = legal & (y == 1)
    keep = hit.any(1) & (legal & ~hit).any(1)
    q = np.where(hit, 0.0, -np.inf)
    if goal == "tight":
        q = np.where(hit, -0.5 * distance**2, -np.inf)
    if goal == "soft":
        # Include close misses even if no alternative qualifies. Checks beyond
        # 2.001 were unnecessary and contribute only a soft geometry target.
        known_bad = (distance <= 2.001) & ~hit
        q = np.where(legal & ~known_bad, -0.5 * (distance / 1.15) ** 2, -np.inf)
        keep = (legal.sum(1) >= 2) & (q.max(1) > -0.5 * (3.5 / 1.15) ** 2)
    q = q[keep]
    if goal != "set":
        q -= logsumexp(q, axis=1, keepdims=True)
    return keep, q


def design(s, x, raw, rows, n, extra):
    grid = s.grid[rows, :n]
    legal = grid >= 0
    require(legal[:, 0].all() and n in (5, 9), "No initial mode")
    if extra:
        features = kepler.get_arrays(s, raw, x, rows, n, 0, "mean")[0]
    else:
        features = np.asarray(x[np.maximum(0, grid)], dtype=float)
    # Offset and differences, as in the pairwise comparison. The reference
    # mode always has logit zero. Missing slots get masked out of the softmax.
    features -= features[:, :1].copy()
    features[:, 0] = 0.0
    offset = np.ones_like(legal, float)
    offset[:, 0] = 0.0
    return np.concatenate((offset[:, :, None], features), axis=2), legal


def solve(features, legal, target, weight, mass):
    rows, slots = np.nonzero(legal)
    x = features[rows, slots]
    w = weight / weight.sum()
    measure = (w / np.maximum(1, legal.sum(1) - 1))[rows]
    scale = np.sqrt(np.maximum(1.0e-6, measure @ (x * x)))
    scale[0] = 1.0
    regularizer = np.full(len(scale), 0.04)
    regularizer[0] *= 0.15
    regularizer[1] *= 0.1
    require(
        np.isfinite(scale).all()
        and np.isfinite(x).all()
        and np.isfinite(w).all()
        and np.min(w) > 0
        and np.isfinite(target.max(1)).all(),
        "Invalid list design",
    )
    objective = Conditional(x / scale, rows, slots, legal, target, w, regularizer, mass)
    fit = minimize(
        objective,
        np.zeros(len(scale)),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=500, ftol=1e-11, gtol=1e-6),
    )
    require(fit.success and np.isfinite(fit.x).all(), str(fit.message))
    return fit.x / scale, float(fit.fun), int(fit.nit)


def job(trial):
    x, raw, s, folds, source = _ctx
    n, extra, goal, power = trial
    start = monotonic()
    z = np.full((len(s.check), n), np.nan)
    model = {}
    for k, (allowed, _) in enumerate(folds, 1):
        train, check = s.split(k)
        g = s.grid[train, :n]
        keep, q = targets(s.d[g], s.y[g], g >= 0, goal)
        a = train[keep]
        features, legal = design(s, x, raw, a, n, extra)
        beta, loss, steps = solve(
            features, legal, q, s.weight[a] ** power, goal == "set"
        )
        xx, ok = design(s, x, raw, check, n, extra)
        z[s.case[check]] = np.where(ok, xx @ beta, -np.inf)
        model[str(k)] = dict(
            train=digest(allowed),
            contributions=len(a),
            beta=beta.tolist(),
            loss=loss,
            steps=steps,
        )
    tag = f"{'support' if extra else 'direct'}.{n}.{goal}.{power:g}"
    print(tag, len(beta), round(monotonic() - start, 2), flush=True)
    count = 915 + libration.WIDTH + len(beta)
    require(
        count + 84 <= 4096 and np.all(z[:, 0] == 0.0) and not np.isnan(z).any(),
        "Unfinished comparison",
    )
    info = dict(
        count=count, weights=model, source=source, source_hash=source["source_hash"]
    )
    return tag, info, z


def choices(z, old, n, tag, model):
    rows = np.arange(len(z))
    best = z.argmax(1)
    require(
        z.shape == (len(old), n)
        and np.isfinite(z[rows, old]).all()
        and np.isfinite(z[rows, best]).all(),
        "Illegal mode",
    )
    picks = {tag: best}
    models = {tag: model}
    for margin in (0.5, 1.25):
        name = f"{tag}.hold{margin:g}"
        picks[name] = np.where(z[rows, best] > z[rows, old] + margin, best, old)
        models[name] = dict(
            base=tag,
            margin=margin,
            count=model["count"] + 84,
            source_hash=model["source_hash"],
        )
    return picks, models


def setup(t, base):
    s, x, _, info = dial.setup(t, base)
    other, raw, source = constellation.read(t, base)
    require(digest(s.header) == digest(other.header), "Mismatched lists")
    return x, raw, s, t.folds, dict(**info, support=source)


def run(kit, base, out, workers):
    global _ctx
    with Training(kit) as t:
        _ctx = setup(t, base)
        s = _ctx[2]
        trials = [
            (n, extra, goal, p)
            for n in (5, 9)
            for extra in (False, True)
            for goal in ("uniform", "tight", "set", "soft")
            for p in (0.0, 0.5, 1.0)
        ]
        records = {}
        predictions = {}
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            for tag, model, z in pool.map(job, trials, chunksize=1):
                picks, meta = choices(z, s.choice[s.check], z.shape[1], tag, model)
                records.update(meta)
                predictions.update(picks)
        require(len(records) == len(trials) * 3, "Missing trials")
        sundial.save(out, s, __file__, records, predictions)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
