"""Linear scoring experiments on paired pose contrasts. Training data only."""

import numpy as np
from scipy.linalg import solve

from docking.tributary import observables
from .training import case_weights, target


def equations(cases, power):
    """All within-case pairwise differences via the centered design matrix.

    The normal matrix is several orders of magnitude smaller than the full
    design. Only one fitting fold, in bounded chunks, enters this calculation.
    """
    p = len(observables.names())
    gram = np.zeros((p, p))
    rhs = np.zeros(p)
    w = case_weights(cases, power)
    for start in range(0, len(cases), 256):
        chunk = cases[start : start + 256]
        n = sum(len(c.y) for c in chunk)
        a = np.empty((n, p), np.float32)
        b = np.empty(n, np.float32)
        i = 0
        for j, c in enumerate(chunk):
            y = target(c.y)
            y -= y.mean()
            # Weight by case, discount pools with no good candidate. Avoid
            # forcing a confident decision between two very poor placements.
            scale = np.sqrt(w[start + j] / len(y)) * min(
                1.0, np.exp(0.43 * (2.5 - c.y.min()))
            )
            stop = i + len(y)
            a[i:stop] = (c.x - c.x.mean(axis=0)) * scale
            b[i:stop] = y * scale / max(y.std(), 0.075)
            i = stop
        gram += a.T @ a
        rhs += a.T @ b
    return gram / len(cases), rhs / len(cases)


def solve_score(eq, ridge, which=None):
    g, b = eq
    if ridge <= 0:
        raise ValueError("Positive regularization required")
    active = np.arange(len(b)) if which is None else np.array(which, dtype=int)
    m = g[np.ix_(active, active)]
    # A diagonal penalty protects rarely observed contact types. At inference
    # there is one coefficient per retained measurement and no intercept.
    penalty = np.maximum(m.diagonal(), 0.04)
    beta = np.zeros_like(b)
    beta[active] = solve(m + ridge * np.diag(penalty), b[active], assume_a="pos")
    return beta


def design(subset):
    if subset == "all":
        return None
    if subset == "core":
        return [
            i
            for i, n in enumerate(observables.names())
            if n.startswith(
                (
                    "pose.",
                    "contact.",
                    "intra.",
                    "site.",
                    "packing.",
                    "geometry.",
                    "torsion.",
                )
            )
        ]
    if subset == "nores":
        return [
            i for i, n in enumerate(observables.names()) if not n.startswith("residue.")
        ]
    raise ValueError(subset)


def train(cases, settings):
    eq = equations(cases, settings["power"])
    return solve_score(eq, settings["ridge"], design(settings["subset"]))


def experiment(cases):
    eq = equations(cases, 0.5)
    for subset in ("core", "nores", "all"):
        for ridge in (0.03, 0.3, 3.0):
            yield f"flint_{subset}_{ridge:g}", solve_score(eq, ridge, design(subset))
