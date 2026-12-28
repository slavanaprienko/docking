"""Gyre. Train on individual poses and on the orientation picked by a vote.

All inference scores are affine functions of physically defined terms. During
training, differentiate the mass accumulated in the neighborhood of each pose
and use it to compare distinct orientations. No gradients or training geometry
are needed at prediction time.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, logit
from research.tributary.kit import Training, digest, sha, load, write
from . import press, energy, beacon, choose

OMIT = ("pose.energy", "pose.external", "pose.strain", "intra.worst_torsion")


def covariance(x, weights):
    gram = np.zeros((x.shape[1], x.shape[1]))
    for first in range(0, len(x), 8192):
        a = slice(first, first + 8192)
        v = x[a] * np.sqrt(weights[a, None]).astype(x.dtype)
        gram += v.T @ v
    return gram


def optimize(x, gram, beta, risk, iterations=80):
    # A change of variables used only for conditioning the linear optimization.
    chol = cholesky(gram, lower=True)

    def vector(z):
        return solve_triangular(chol, z, trans="T", lower=True, check_finite=False)

    def loss(z):
        coef = vector(z)
        score = (x @ coef.astype(x.dtype)).astype(float)
        val, derivative, reg = risk(score, coef)
        grad = (x.T @ derivative.astype(x.dtype)).astype(float) + reg
        return val, solve_triangular(chol, grad, lower=True, check_finite=False)

    start = chol.T @ beta
    result = minimize(
        loss,
        start,
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=iterations, maxls=22, ftol=5e-8, gtol=3e-6),
    )
    stats = dict(
        loss=float(result.fun),
        converged=bool(result.success),
        reason=str(result.message),
        iterations=int(result.nit),
        calls=int(result.nfev),
        gradient=float(np.linalg.norm(result.jac, ord=np.inf)),
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError("Invalid empirical fit")
    return vector(result.x), stats


def individual(x, y, start, owner, weights, omit):
    # Absorb training-side centering into one intercept. Coordinate-only mode
    # deliberately omits the search energy and torsion annotations.
    x[:, omit] = 0.0
    mean = (weights.astype(x.dtype) @ x).astype(float)
    x -= mean.astype(x.dtype)
    x[:, omit[0]] = 1.0
    cov = covariance(x, weights)
    prior = float(weights @ y)
    penalty = 0.00065 * np.maximum(0.015, np.diag(cov))
    penalty[omit[0]] = 0.0
    h = prior * (1.0 - prior) * cov + np.diag(penalty)
    v = np.zeros(len(mean))
    v[omit[0]] = logit(prior)
    out = {}
    for label, strength in [("single", 0.0), ("relative", 0.12)]:
        total = np.add.reduceat(y, start)
        eligible = (total > 0) & (total < np.add.reduceat(np.ones_like(y), start))
        use = eligible * (strength / max(1, eligible.sum()))
        mass = y / np.maximum(1.0, total[owner])

        def risk(score, beta):
            val = weights @ (np.logaddexp(0.0, score) - y * score)
            deriv = (expit(score) - y) * weights
            if strength:
                prob, logz = choose.prob(score, start, owner)
                val += use @ logz - (mass * use[owner]) @ score
                deriv += use[owner] * (prob - mass)
            reg = penalty * beta
            return val + 0.5 * (reg @ beta), deriv, reg

        v, stats = optimize(x, h, v, risk)
        coef = v.copy()
        coef[omit] = 0
        constant = float(v[omit[0]] - coef @ mean)
        out[label] = dict(
            weights=coef.tolist(),
            intercept=constant,
            stats=stats,
            parameters=len(coef) - len(omit) + 1 + 306,
            prior=prior,
        )
    return out


def vote_loss(
    score, start, size, owner, kernel, target, weight, sharpness, strength=2.5
):
    """Log probability of a good orientation after smoothing and voting.

    Center each case, then scale by its score dispersion as at inference.
    Sharpness specifies how close a soft winner is to hard selection.
    """
    centered = score - (np.add.reduceat(score, start) / size)[owner]
    var = np.add.reduceat(centered**2, start) / size
    denom = np.sqrt(np.maximum(0.05**2, var))
    z = (strength / denom)[owner] * centered
    p, _ = choose.prob(z, start, owner)
    vote = kernel @ p + 1e-12
    assignment, _ = choose.prob(sharpness * np.log(vote), start, owner)
    mean = np.add.reduceat(assignment * target, start)
    loss = -weight @ np.log(mean)
    dvote = sharpness * assignment * weight[owner] * (1.0 - target / mean[owner]) / vote
    dp = kernel.T @ dvote
    dz = p * (dp - np.add.reduceat(p * dp, start)[owner])
    projection = np.add.reduceat(centered * dz, start) / (size * denom**2)
    projection[var <= 0.05**2] = 0.0
    grad = (strength / denom)[owner] * (dz - centered * projection[owner])
    return loss, grad


def collective(x, y, start, size, owner, w, kernel, init):
    best = np.minimum.reduceat(y, start)
    q = w * np.exp(-0.6 * np.maximum(0.0, best - 2.0) ** 2)
    q /= q.sum()
    x -= np.repeat(
        np.add.reduceat(x, start, axis=0) / size[:, None], size, axis=0
    ).astype(x.dtype)
    cov = covariance(x, (q / size)[owner])
    metric = cov + 0.03 * np.diag(np.maximum(0.04, np.diag(cov)))
    # A smoothed boundary supplies gradients for close misses. Closer poses
    # also carry credit inside the hard boundary.
    target = (
        0.008 + 0.63 * expit((2.0 - y) * 5.0) + 0.37 * np.exp(-0.5 * (y / 1.4) ** 2)
    )
    out = {}
    previous = init
    for name, temp, shrink in (
        ("vote", 1.0, 2.0),
        ("focus", 3.0, 3.0),
        ("peak", 6.0, 6.0),
    ):

        def risk(score, beta):
            value, derivative = vote_loss(
                score, start, size, owner, kernel, target, q, temp
            )
            offset = beta - init
            reg = shrink * (metric @ offset)
            return value + 0.5 * (offset @ reg), derivative, reg

        previous, stats = optimize(x, metric, previous, risk, 65)
        out[name] = dict(
            weights=previous.tolist(),
            intercept=0.0,
            stats=stats,
            parameters=len(previous) + 306,
        )
    return out


def verify_origin(t, table, path):
    a = load(path)
    m = table.meta
    if (
        a["data"] != t.provenance()
        or a["names"] != table.names
        or a["source"] != sha(energy.__file__)
        or a["raw"]["measurements"] != m["extra"]["reach"]
        or a["raw"]["search"]["pool"] != m["pools"]["reach"]["search"]
        or a["specs"]["induced"]["keep"] != list(range(len(table.names)))
    ):
        raise ValueError("Additional terms differ from initial score")
    out = {}
    for k, (fit, check) in enumerate(t.folds, 1):
        f = a["folds"][str(k)]
        if f["fit"] != digest(fit) or f["check"] != digest(check):
            raise ValueError("Initializer used different folds")
        out[k] = np.array(f["vectors"]["induced"])
    return out


def fitfold(k):
    start = monotonic()
    t, table = _train, _table
    fit, check = t.folds[k - 1]
    if set(fit) & set(check):
        raise ValueError("Fold collision")
    case, size, first, owner, ids = table.ranges(fit)
    weight = (1.0 / (len(case) * size))[owner]
    x = table.x[ids]
    d = table.y[ids]
    y = (d <= 2.0).astype(float)
    omit = [table.names.index(n) for n in OMIT]
    print(k, "training", len(x), "positives", int(y.sum()), flush=True)
    models = individual(x, y, first, owner, weight, omit)
    print(
        k,
        "individual fits",
        round(monotonic() - start, 2),
        [m["stats"]["iterations"] for m in models.values()],
        flush=True,
    )
    del x
    kernel = table.kernel(ids, size, first, owner)
    x = table.x[ids]
    models.update(
        collective(
            x, d, first, size, owner, np.sqrt(table.weight[case]), kernel, _initial[k]
        )
    )
    del x, kernel
    if max(v["parameters"] for v in models.values()) > 999:
        raise ValueError("Outside original budget")
    print(
        k,
        "all fits",
        round(monotonic() - start, 2),
        [m["stats"]["iterations"] for m in models.values()],
        flush=True,
    )
    return str(k), dict(fit=digest(fit), check=digest(check), models=models)


def diagnostics(t, table, parts):
    # Separate from fitting and evaluated after freezing all five fits.
    result = {}
    for role in ("cross", "redock"):
        for key in ("single", "relative"):
            truth, probs, naive, first = [], [], [], []
            for k, (_, check) in enumerate(t.folds, 1):
                ids = [i for i in check if t.data.rows[i]["task"] == role]
                _, _, start, owner, rows = table.ranges(ids)
                fit = parts[str(k)]["models"][key]
                logits = table.x[rows] @ np.array(fit["weights"]) + fit["intercept"]
                truth.append(table.y[rows] <= 2.0)
                probs.append(expit(logits))
                naive.append(np.full(len(rows), fit["prior"]))
                hi = np.maximum.reduceat(logits, start)
                best = np.minimum.reduceat(
                    np.where(logits == hi[owner], np.arange(len(rows)), len(rows)),
                    start,
                )
                first.append(table.y[rows[best]] <= 2.0)
            result[role + "." + key] = dict(
                geometry=beacon.reliability(
                    np.concatenate(probs), np.concatenate(truth), np.concatenate(naive)
                ),
                hits=int(np.concatenate(first).sum()),
            )
    return result


def run(kit, matrix, initial, out, workers):
    global _train, _table, _initial
    with Training(kit) as _train:
        _table = press.Matrix(_train, matrix)
        _initial = verify_origin(_train, _table, initial)
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork")
        ) as ex:
            parts = dict(ex.map(fitfold, range(1, 6)))
        write(
            out,
            dict(
                data=_train.provenance(),
                source=sha(__file__),
                initial=sha(initial),
                matrix=digest(_table.meta),
                folds=parts,
                names=_table.names,
            ),
        )
        info = diagnostics(_train, _table, parts)
        write(out.with_suffix(".calibration.json"), dict(fits=sha(out), scores=info))
        for key, q in info.items():
            print(key, "geometry", q["hits"], q["geometry"]["auc"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for col in ("kit", "matrix", "initial", "out"):
        p.add_argument(col, type=Path)
    p.add_argument("--workers", type=int, default=5)
    run(**vars(p.parse_args()))
