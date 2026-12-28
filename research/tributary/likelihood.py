"""Fit a small listwise score on plausible alternatives from each fitting case.

The likelihood approximates the probability of a near-native binding mode.
All matrices, including the preconditioner, are rebuilt for each fit.
"""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize

from docking.tributary import observables
from . import flint
from .kit import Training, digest, sha, write
from .training import Dataset, record, aggregate, display, case_weights


def data_matrix(cases, active, power):
    # Select a low-energy shortlist, similar-energy decoys from the tail,
    # and sampled near-native poses including failures of the initial score.
    # No crystal coordinates are inserted as candidates.
    blocks = []
    mass = []
    quality = []
    sizes = []
    for c in cases:
        y = c.y
        best = y.min()
        if best > 4.0 or len(y) < 2:
            quality.append(0.0)
            continue
        n = len(y)
        keep = np.unique(
            np.r_[
                np.arange(min(n, 20)),
                np.linspace(0, n - 1, 12, dtype=int),
                np.argsort(y, kind="stable")[:6],
            ]
        )
        feats = c.x[keep][:, active]
        blocks.append(feats - feats.mean(axis=0))
        y = y[keep]
        target = np.exp(-0.5 * (y / 1.1) ** 2) * (1.0 + 2.0 * (y <= 2.0))
        mass.append(target / target.sum())
        quality.append(float(np.exp(-0.65 * max(0.0, best - 1.8) ** 2)))
        sizes.append(len(keep))
    w = case_weights(cases, power) * np.asarray(quality)
    w = w[w > 0]
    if not len(w):
        raise ValueError("Need a nonempty, informative fitting set")
    w /= w.sum()
    x = np.concatenate(blocks)
    return x, np.concatenate(mass), np.asarray(sizes), w


def solve(data, regularizer):
    x, q, sizes, w = data
    offsets = np.cumsum(sizes) - sizes
    which = np.repeat(np.arange(len(sizes)), sizes)
    # Precondition by the local curvature at a uniform pose distribution.
    low = x * np.sqrt(w[which] / sizes[which]).astype("f")[:, None]
    h = (low.T @ low).astype(float)
    del low
    penalty = regularizer * np.maximum(0.04, h.diagonal())
    chol = cholesky(h + np.diag(penalty), lower=True)

    def objective(z):
        beta = solve_triangular(chol, z, trans="T", lower=True, check_finite=False)
        logits = (x @ beta.astype("f")).astype(np.float64)
        centered = logits - np.maximum.reduceat(logits, offsets)[which]
        exp = np.exp(centered)
        sums = np.add.reduceat(exp, offsets)
        loss = np.log(sums) - np.add.reduceat(q * centered, offsets)
        residual = (exp / sums[which] - q) * w[which]
        grad = x.T @ residual.astype("f") + penalty * beta
        return w @ loss + 0.5 * (penalty * beta) @ beta, solve_triangular(
            chol, grad, lower=True, check_finite=False
        )

    res = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=120, ftol=1.0e-8, gtol=5.0e-6),
    )
    if (
        not np.isfinite(res.fun)
        or not np.isfinite(res.x).all()
        or np.max(np.abs(res.jac)) > 0.003
    ):
        raise RuntimeError(f"Unstable pose likelihood fit {res.message}")
    return solve_triangular(chol, res.x, trans="T", lower=True), dict(
        iterations=int(res.nit),
        loss=float(res.fun),
        max_gradient=float(np.max(np.abs(res.jac))),
        pairs=len(x),
        cases=len(w),
    )


def fit(cases, power=0.5, subset="nores", ridges=(0.01, 0.1)):
    active = flint.design(subset)
    if active is None:
        active = np.arange(len(observables.names()))
    problem = data_matrix(cases, active, power)
    for penalty in ridges:
        beta, stats = solve(problem, penalty)
        scores = np.zeros(len(observables.names()))
        scores[active] = beta
        yield penalty, scores, stats


def main(kit, samples, output):
    with Training(kit) as t:
        data = Dataset(t, samples)
        output.mkdir(parents=True, exist_ok=False)
        predictions = {}
        for j in range(1, 6):
            start = monotonic()
            train, check = data.split(j)
            w = flint.train(train, dict(power=0.5, ridge=0.03, subset="nores"))
            models = {}
            for ridge, v, stats in fit(train):
                name = f"listwise_{ridge:g}"
                models[name] = dict(coefficients=v.tolist(), optimization=stats)
                for c in check:
                    z = c.x @ v
                    ridge_score = c.x @ w
                    combined = z + ridge_score
                    original = -c.x[:, 0]
                    record(
                        predictions,
                        c,
                        [
                            (name, z),
                            (name + "_ridge", combined),
                            (name + "_vote", observables.vote(z, c.d, 0.4)),
                            (name + "_energy", z + 0.15 * original),
                            (
                                name + "_rigid",
                                z + (0.35 * original if c.torsions <= 2 else 0.0),
                            ),
                            (
                                name + "_hybrid",
                                combined
                                + (0.35 * original if c.torsions <= 2 else 0.0),
                            ),
                        ],
                    )
            write(
                output / f"fold{j}.json",
                dict(
                    fit_ids=digest([c.key for c in train]),
                    check_ids=digest([c.key for c in check]),
                    coefficients=w.tolist(),
                    models=models,
                ),
            )
            print(f"Fold {j} took {monotonic() - start:.1f}s", stats, flush=True)
        metrics = aggregate(data, predictions)
        display(metrics)
        write(output / "selection.json", predictions)
        write(output / "metrics.json", metrics)
        write(
            output / "manifest.json",
            dict(
                **data.provenance,
                source=sha(__file__),
                flint=sha(flint.__file__),
                selection=digest(predictions),
                metrics=digest(metrics),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "samples", "output"):
        p.add_argument(field, type=Path)
    main(**vars(p.parse_args()))
