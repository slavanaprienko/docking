"""Fit log-linear models of chemistry at a masked position.

Fitting consumes only the Oriel learning table. Use the intersection of the
two admissible fitting sets whenever a model supplies another fitting row.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from research.tributary.kit import Training, digest, sha, load, write
from . import oriel, equinox
from .samples import require

TESTS = ("range", "direction", "occupancy")
RATE = 0.0015


def columns(name):
    require(name in TESTS, "Unexpected atom task")
    return oriel.SPATIAL if name == "range" else np.arange(oriel.WIDTH)


def classes(name):
    return oriel.CLASSES + int(name == "occupancy")


def normalizer(inputs, weight, rate):
    """Whiten the scores with weighted second moments. Undo before export."""
    n, width = inputs.shape
    acc = np.zeros((width + 1, width + 1))
    block = np.empty((8192, width + 1))
    for a in range(0, n, len(block)):
        b = min(a + len(block), n)
        q = block[: b - a]
        q[:, 0] = 1.0
        q[:, 1:] = inputs[a:b]
        q *= np.sqrt(weight[a:b, None])
        acc += q.T @ q
    variance = np.diag(acc) - acc[:, 0] ** 2
    shrink = np.maximum(0.025, variance) * rate
    shrink[0] = 1e-6
    w = solve_triangular(np.linalg.cholesky(acc + np.diag(shrink)).T, np.eye(width + 1))
    return w, w.T @ (shrink[:, None] * w)


def evaluate(a, x, y, weight, penalty):
    """Weighted multinomial log loss and analytic gradient."""
    n = len(y)
    z = x @ a
    row = np.arange(n)
    z -= np.max(z, axis=1, keepdims=True)
    loss = -z[row, y]
    np.exp(z, out=z)
    den = z.sum(axis=1)
    loss += np.log(den)
    z /= den[:, None]
    z[row, y] -= 1.0
    z *= weight[:, None]
    ridge = penalty @ a
    return weight @ loss + 0.5 * (a * ridge).sum(), x.T @ z + ridge


def init_transform(penalty, freq):
    # In whitened coordinates covariance is I minus the transformed penalty.
    # The constant-softmax Fisher information separates into two small factors.
    eig, rotate = np.linalg.eigh(penalty)
    fac, channel = np.linalg.eigh(np.diag(freq) - np.outer(freq, freq))
    # A logit shift shared by all categories has zero likelihood gradient.
    # Drop it and keep the unique zero-sum minimum of the quadratic penalty.
    channel = channel[:, 1:]
    fac = fac[None, 1:]
    scale = 1.0 / np.sqrt(np.maximum(eig[:, None] + (1.0 - eig[:, None]) * fac, 5e-5))
    return rotate, channel, scale


def fit(x, y, w, k):
    require(
        x.ndim == 2
        and y.ndim == w.ndim == 1
        and len(y) == len(w) == len(x) > 0
        and np.all(w > 0)
        and np.isfinite(x).all()
        and np.isfinite(w).all()
        and y.dtype.kind in "iu"
        and y.min() >= 0
        and y.max() < k,
        "Bad contact data",
    )
    n, d = x.shape
    weight = w / w.sum()
    transform, penalty = normalizer(x, weight, RATE)
    z = np.empty((n, d + 1))
    for a in range(0, n, 8192):
        b = min(a + 8192, n)
        z[a:b] = x[a:b] @ transform[1:] + transform[0]
    freq = np.bincount(y, weights=weight, minlength=k)
    transform_x, transform_y, scale = init_transform(penalty, freq)

    def coefficients(a):
        return transform_x @ (a.reshape(scale.shape) * scale) @ transform_y.T

    def objective(a):
        f, g = evaluate(coefficients(a), z, y, weight, penalty)
        return f, ((transform_x.T @ g @ transform_y) * scale).ravel()

    bias = np.zeros((d + 1, k))
    bias[0] = np.log(freq + 0.0001)
    initial = (transform_x.T @ bias @ transform_y) / scale
    result = minimize(
        objective,
        initial.ravel(),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=350, ftol=1e-10, gtol=8e-6, maxcor=16),
    )
    require(result.success and np.isfinite(result.x).all(), str(result.message))
    coef = transform @ coefficients(result.x)
    require(np.isfinite(coef).all(), "Unusable fit")
    return coef, dict(
        loss=float(result.fun),
        size=n,
        mass=freq.tolist(),
        steps=result.nit,
        gradient=float(abs(result.jac).max()),
    )


def schema(t, m):
    records = {}
    idx = {i: j for j, i in enumerate(t.ids)}
    for pair in equinox.KEYS:
        train, check = equinox.split(t, pair)
        indices = np.array([idx[i] for i in train])
        rows = np.flatnonzero(np.isin(m.s.case, indices))
        require(
            len(indices) == len(set(train))
            and not set(train) & set(check)
            and len(rows) > 0
            and not np.isin(m.s.fold[rows[m.s.held[rows]]], pair).any(),
            "Incorrect exclusions",
        )
        for j in pair:
            require(set(train) <= set(t.folds[j - 1][0]), "Outside purge")
        records[equinox.key(pair)] = dict(
            fit=digest(train), check=digest(check), rows=indices
        )
    return records


def indices(m, row):
    return np.concatenate([np.arange(m.query[i], m.query[i + 1]) for i in row])


def task(job):
    key, name = job
    study, x, y, weight, records, proof, out = _job
    dest = out / f"{key}-{name}.json"
    if dest.exists():
        model = checked(dest, records[key], name, proof)
        return key, name, "archived", model.size
    start = monotonic()
    info = records[key]
    ids = indices(study, info["rows"])
    poses = oriel.OBS if name == "occupancy" else 3
    take = (ids[:, None] * oriel.OBS + np.arange(poses)).ravel()
    target = np.repeat(y[ids], poses)
    if poses > 3:
        target.reshape(-1, poses)[:, 3:] = oriel.CLASSES
    predictor = x[np.ix_(take, columns(name))]
    coeff, summary = fit(
        predictor, target, np.repeat(weight[ids], poses), classes(name)
    )
    data = dict(
        source=proof,
        task=name,
        fit=info["fit"],
        check=info["check"],
        model=coeff.tolist(),
        summary=summary,
        parameters=coeff.size,
    )
    tmp = dest.with_suffix(".tmp")
    write(tmp, dict(values=data, seal=digest(data)))
    tmp.replace(dest)
    return key, name, summary["steps"], round(monotonic() - start, 1)


def checked(path, info, name, proof):
    a = load(path)
    b = a["values"]
    beta = np.asarray(b["model"])
    require(
        a["seal"] == digest(b)
        and b["fit"] == info["fit"]
        and b["check"] == info["check"]
        and b["source"] == proof
        and b["task"] == name
        and beta.shape == (len(columns(name)) + 1, classes(name))
        and beta.size == b["parameters"]
        and np.isfinite(beta).all(),
        "Changed masked-atom fit",
    )
    return beta


def source(m, training):
    return dict(code=sha(__file__), inputs=m.source, measurements=training)


def run(kit, base, out, workers):
    global _job
    with Training(kit) as t:
        m = oriel.layout(t, base)
        x, y, stamp = oriel.read(m, base / "oriel-learn", fit=True)
        cases = schema(t, m)
        # Uniform contribution per molecule, then soften group imbalance.
        w = np.repeat(np.sqrt(m.s.weight[m.s.check]) / m.atoms, m.atoms)
    proof = source(m, stamp)
    out.mkdir(exist_ok=True)
    _job = m, x, y, w, cases, proof, out
    jobs = [(k, name) for name in TESTS for k in cases]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for result in pool.map(task, jobs):
            print(*result, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
