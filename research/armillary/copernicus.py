"""Jointly learn the probability of an orientation and a correction to it.

The geometry of a projected step makes it possible to fit all parameters
from small quadratic forms. No fitted predictions from an earlier selector
participate in the new loss.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from research.tributary.kit import Training, digest, sha, write
from . import deferent, libration, pleiades
from .samples import require


def utility(e, goal):
    """Smooth risk and its derivative in squared Ångströms."""
    require(goal in ("square", "capture"), "Invalid displacement objective")
    if goal == "square":
        return e, np.ones_like(e)
    loose = expit((e - 4.0) / 1.1)
    strict = expit((e - 1.0) / 0.5)
    return (
        4.4 * loose + strict,
        4.0 * loose * (1.0 - loose) + 2.0 * strict * (1.0 - strict),
    )


@dataclass
class TangentRisk:
    x: np.ndarray
    row: np.ndarray
    slot: np.ndarray
    shape: tuple
    initial: np.ndarray
    affinity: np.ndarray
    gram: np.ndarray
    linear: np.ndarray
    norm: np.ndarray
    weight: np.ndarray
    goal: str
    classifier: pleiades.Conditional
    mix: float
    ridge: np.ndarray

    def __call__(self, beta):
        z = np.full(self.shape, -np.inf)
        z[self.row, self.slot] = self.x @ beta
        q = softmax(z[self.initial] + self.affinity, axis=1)
        g = (self.gram @ q[:, :, None])[:, :, 0]
        err = self.norm + np.einsum("ij,ij->i", q, g - 2.0 * self.linear)
        loss, grad = utility(err, self.goal)
        # Differentiate the normalized vote including the probability of
        # keeping the starting pose. Sum all starts for each list.
        dq = (2.0 * self.weight * grad)[:, None] * (g - self.linear)
        dz = q * (dq - (q * dq).sum(1, keepdims=True))
        acc = np.zeros_like(z)
        np.add.at(acc, self.initial, dz)
        value = self.weight @ loss + 0.5 * self.ridge @ (beta * beta)
        derivative = self.x.T @ acc[self.row, self.slot] + self.ridge * beta
        if self.mix:
            entropy, diff = self.classifier(beta)
            value += self.mix * entropy
            derivative += self.mix * diff
        return value, derivative


def design(s, x, raw, cache, k, kernel, goal, power, mix):
    train, _ = s.split(k)
    g = s.grid[train, :9]
    active = cache["row"]
    selector = np.isin(active, train)
    row = active[selector]
    slot = cache["slot"][selector]
    rows, local = np.unique(row, return_inverse=True)
    require(
        len(rows)
        and not s.held[rows].any()
        and np.all(s.fold[rows] == k)
        and np.all(np.isin(rows, train)),
        "Unexpected risk example",
    )
    z, allowed = pleiades.design(s, x, raw, rows, 9, True)
    i, j = np.nonzero(allowed)
    features = z[i, j]
    case_weight = s.weight[rows] ** power
    relative = 1.0 / np.sqrt(slot + 1.0)
    weight = relative / np.bincount(local, relative)[local] * case_weight[local]
    weight /= weight.sum()
    case_weight /= case_weight.sum()
    measure = case_weight[i] / np.maximum(1, allowed.sum(1) - 1)[i]
    scale = np.maximum(1.0e-6, measure @ (features * features)) ** 0.5
    scale[0] = 1.0
    ridge = np.full(len(scale), 0.04)
    ridge[0] *= 0.15
    ridge[1] *= 0.1
    # For soft classification keep all eligible lists, excluding lists that
    # have no target left after the physical veto.
    keep, q = pleiades.targets(s.d[g], s.y[g], g >= 0, "soft")
    subset = train[keep]
    u, legal = pleiades.design(s, x, raw, subset, 9, True)
    a, b = np.nonzero(legal)
    w = s.weight[subset] ** power
    head = pleiades.Conditional(
        u[a, b] / scale, a, b, legal, q, w / w.sum(), np.zeros_like(ridge), False
    )
    require(
        np.array_equal(rows, subset) or np.all(np.isin(subset, rows)),
        "Classification without eligible movements",
    )
    affinity = deferent.log_kernel(cache["d2"][selector], slot, kernel)
    require(
        len(scale) == 358
        and np.isfinite(features).all()
        and np.isfinite(weight).all()
        and np.all(weight > 0)
        and np.isclose(weight.sum(), 1.0),
        "Wrong feature table",
    )
    objective = TangentRisk(
        features / scale,
        i,
        j,
        allowed.shape,
        local,
        affinity,
        cache["gram"][selector],
        cache["linear"][selector],
        cache["norm"][selector],
        weight,
        goal,
        head,
        mix,
        ridge,
    )
    return objective, scale


def trials():
    return {
        f"{k}.{loss}.{p:g}.{name}": (k, loss, p, mix)
        for k, loss, p, (name, mix) in product(
            ("near", "shell"),
            ("square", "capture"),
            (0.0, 0.5),
            (("step", 0.0), ("joint", 0.5)),
        )
    }


def fit(item):
    (k, train), (name, params) = item
    s, x, raw, cache = _context
    start = monotonic()
    objective, scale = design(s, x, raw, cache, k, *params)
    fit = minimize(
        objective,
        np.zeros(len(scale)),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=400, ftol=1.0e-10, gtol=2.0e-6),
    )
    require(
        fit.success and np.isfinite(fit.x).all() and np.isfinite(fit.fun),
        str(fit.message),
    )
    return (
        k,
        name,
        dict(
            train=train,
            examples=len(objective.weight),
            cases=objective.shape[0],
            objective=float(fit.fun),
            steps=int(fit.nit),
            beta=(fit.x / scale).tolist(),
        ),
        monotonic() - start,
    )


def inputs(t, base):
    x, raw, s, folds, evidence = pleiades.setup(t, base)
    other, cache, source = deferent.read(t, base, base / "deferent")
    require(
        digest(s.header) == digest(other.header)
        and np.array_equal(s.y, other.y)
        and np.array_equal(s.d, other.d, equal_nan=True),
        "Changed training lists",
    )
    stamp = dict(
        design=evidence,
        targets=source,
        code=sha(__file__),
        width=358,
        upstream=915 + libration.WIDTH,
        loss=sha(pleiades.__file__),
    )
    return (
        (s, x, raw, cache),
        stamp,
        [(k, digest(frame[0])) for k, frame in enumerate(folds, 1)],
    )


def run(kit, base, out, workers):
    global _context
    start = monotonic()
    with Training(kit) as t:
        _context, stamp, folds = inputs(t, base)
    experiments = trials()
    jobs = list(product(folds, experiments.items()))
    results = {n: {} for n in experiments}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for i, (k, name, fit_record, cost) in enumerate(pool.map(fit, jobs), 1):
            results[name][str(k)] = fit_record
            print(
                i,
                len(jobs),
                k,
                name,
                fit_record["cases"],
                fit_record["steps"],
                round(cost, 2),
                round(monotonic() - start, 2),
                flush=True,
            )
    require(all(len(w) == 5 for w in results.values()), "Unfinished experiments")
    write(
        out,
        dict(
            source=stamp,
            models=results,
            seal=digest(results),
            seconds=monotonic() - start,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
