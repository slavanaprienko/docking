"""Kepler. Learn a correction to the spatial vote from its effect on ranking.

No artificial poses enter these lists. Each observation has a receptor,
query and 48 placements from the six original searches. A voter can affect
several candidate orientations. Train on paired differences in the value
of an entire neighborhood after the mobility correction.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from research.tributary.kit import Training, digest
from . import bezel, constellation, dial, libration, sundial
from .samples import require

VOTES = ("anchor", "single", "mean", "learned")
LIMITS = ((5, "first"), (9, "pair"))
RIDGE = 0.04
GAIN = 2.0


def factors(voters, d2, indices, method):
    """Base vote, support for a small change and the raw voter descriptors."""
    n, m, _ = voters.shape
    require(
        method in VOTES
        and d2.shape == (n, indices.shape[1], m)
        and len(indices) == n
        and indices.min() >= -1
        and indices.max() < m
        and np.min(d2) >= 0
        and np.isfinite(d2).all()
        and np.isfinite(voters).all(),
        "Wrong spatial data",
    )
    original = 2.5 * voters[:, :, 0]
    z = original[:, None, :] - (0.5 / 1.05**2) * d2
    norm = logsumexp(z, axis=2)
    base = norm - logsumexp(original, axis=1)[:, None]
    if method == "single":
        weights = np.zeros_like(z)
        np.put_along_axis(weights, np.maximum(0, indices)[:, :, None], 1.0, axis=2)
    else:
        weights = np.exp(z - norm[:, :, None])
    # The first descriptor is the original relative score. Its difference
    # across poses can still be useful if another vote temperature is needed.
    x = voters - voters.mean(1, keepdims=True)
    return base, weights, x


def perturb(x, q, eta):
    a = (x.reshape(-1, x.shape[-1]) @ eta).reshape(x.shape[:2])
    t = np.tanh(a / GAIN)
    v = np.exp(GAIN * t)
    z = (q @ v[:, :, None])[:, :, 0]
    return np.log(z), v, z, 1.0 - t * t


@dataclass
class Loss:
    x: np.ndarray
    y: np.ndarray
    w: np.ndarray
    penalty: np.ndarray
    voters: np.ndarray
    weight: np.ndarray
    row: np.ndarray
    a: np.ndarray
    b: np.ndarray

    def __call__(self, beta):
        dim = self.x.shape[1]
        value = self.x @ beta[:dim]
        if len(beta) > dim:
            logq, v, z, deriv = perturb(self.voters, self.weight, beta[dim:])
            value += logq[self.row, self.b] - logq[self.row, self.a]
        residual = self.w * (expit(value) - self.y)
        loss = self.w @ (np.logaddexp(0, value) - self.y * value) + 0.5 * (
            self.penalty @ (beta**2)
        )
        grad = self.x.T @ residual
        if len(beta) > dim:
            incoming = np.zeros_like(z)
            np.add.at(incoming, (self.row, self.b), residual)
            np.add.at(incoming, (self.row, self.a), -residual)
            flow = ((incoming / z)[:, None, :] @ self.weight)[:, 0, :]
            delta = (flow * v * deriv).ravel() @ self.voters.reshape(
                -1, self.voters.shape[-1]
            )
            grad = np.r_[grad, delta]
        return loss, grad + self.penalty * beta


def get_arrays(s, raw, x, rows, n, center, method):
    base, weights, voters = factors(
        np.asarray(raw["voters"][rows], float),
        np.asarray(raw["d2"][rows, center, :n], float),
        raw["index"][rows, :n],
        method,
    )
    grid = s.grid[rows, :n]
    legal = grid >= 0
    direct = np.concatenate(
        (np.asarray(x[np.maximum(grid, 0)], float), base[:, :, None]), axis=2
    )
    require(np.array_equal(legal, raw["index"][rows, :n] >= 0), "Changed shortlists")
    if method in ("single", "mean"):
        direct = np.concatenate((direct, weights @ voters), axis=2)
    return direct, weights, voters, legal


def edges(s, rows, n, loss):
    left, right, offset, y, w = bezel.comparisons(s, rows, tuple(range(n)), loss)
    grid = s.grid[rows, :n]
    lookup = np.full(len(s.y), -1, int)
    good = grid >= 0
    lookup[grid[good]] = np.flatnonzero(good)
    i, a = np.divmod(lookup[left], n)
    j, b = np.divmod(lookup[right], n)
    require(
        i.min() >= 0
        and np.array_equal(i, j)
        and np.array_equal(grid[i, a], left)
        and np.array_equal(grid[i, b], right),
        "Bad index for decision",
    )
    return i, a, b, offset, y, w


def solve(s, raw, x, train, n, loss, center, method):
    i, a, b, switch, y, w = edges(s, train, n, loss)
    unique, local = np.unique(i, return_inverse=True)
    u, weights, voters, _ = get_arrays(s, raw, x, train[unique], n, center, method)
    direct = np.column_stack((switch, u[local, b] - u[local, a]))
    scale = np.sqrt(np.maximum(1e-6, w @ (direct**2)))
    scale[0] = 1.0
    if method == "learned":
        factor = np.maximum(1e-3, np.sqrt((voters**2).mean((0, 1))))
        voters = voters / factor
    else:
        factor = np.array([])
    cost = np.full(len(scale) + len(factor), RIDGE)
    cost[0] *= 0.15
    cost[1] *= 0.1
    objective = Loss(direct / scale, y, w, cost, voters, weights, local, a, b)
    out = minimize(
        objective,
        np.zeros(len(cost)),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=480, ftol=1e-11, gtol=5e-7),
    )
    require(out.success and np.isfinite(out.x).all(), str(out.message))
    return out.x / np.r_[scale, factor], float(out.fun), int(out.nit)


def predict(s, raw, x, held, n, center, method, beta):
    direct, q, v, legal = get_arrays(s, raw, x, held, n, center, method)
    cut = 1 + direct.shape[-1]
    require(
        len(beta) == cut + (v.shape[-1] if method == "learned" else 0)
        and np.isfinite(beta).all(),
        "Wrong fitted width",
    )
    scores = direct @ beta[1:cut]
    if method == "learned":
        scores += perturb(v, q, beta[cut:])[0]
    scores -= scores[:, [0]]
    scores[:, 1:] += beta[0]
    scores[~legal] = -np.inf
    require(np.isfinite(scores[legal]).all(), "Nonfinite prediction")
    return scores


def task(job):
    s, raw, x, folds, meta = _study
    n, loss, center, method = job
    tag = f"{method}.{('start', 'end')[center]}.{n}.{loss}"
    value = np.full((len(s.check), n), np.nan)
    coefs = {}
    start = monotonic()
    for k, (fitted, _) in enumerate(folds, 1):
        train, check = s.split(k)
        beta, obj, iters = solve(s, raw, x, train, n, loss, center, method)
        value[s.case[check]] = predict(s, raw, x, check, n, center, method, beta)
        coefs[str(k)] = dict(
            train=digest(fitted), beta=beta.tolist(), loss=obj, iterations=iters
        )
    old = s.choice[s.check]
    i = np.arange(len(old))
    best = value.argmax(1)
    require(
        not np.isnan(value).any()
        and np.isfinite(value[i, old]).all()
        and len({len(m["beta"]) for m in coefs.values()}) == 1,
        "Missing decision",
    )
    # One original placement score, initial motion and final contact model.
    count = 915 + libration.WIDTH + len(beta)
    require(count + 84 <= 4096, "Excessive model size")
    models = {
        tag: dict(
            count=count, weights=coefs, source=meta, source_hash=meta["source_hash"]
        )
    }
    picks = {tag: best}
    for margin in (0.5, 1.25):
        key = f"{tag}.hold{margin:g}"
        models[key] = dict(
            base=tag, count=count + 84, margin=margin, source_hash=meta["source_hash"]
        )
        picks[key] = np.where(value[i, best] > value[i, old] + margin, best, old)
    return tag, models, picks, monotonic() - start


def run(kit, base, out, workers):
    global _study
    with Training(kit) as t:
        s, x, _, meta = dial.setup(t, base)
        check, raw, source = constellation.read(t, base)
        require(digest(s.header) == digest(check.header), "Incompatible list versions")
        _study = s, raw, x, t.folds, dict(**meta, raw=source)
        jobs = [
            (n, loss, center, method)
            for n, loss in LIMITS
            for center in (0, 1)
            for method in VOTES
        ]
        choices = {}
        records = {}
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            for tag, models, picks, cost in pool.map(task, jobs):
                print(
                    tag,
                    len(models[tag]["weights"]["1"]["beta"]),
                    round(cost, 2),
                    flush=True,
                )
                records.update(models)
                choices.update(picks)
        sundial.save(out, s, __file__, records, choices)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
