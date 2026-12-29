"""Apsis. Conditional empirical energies for the *first* cut of six searches.

The fitting set can use both conspicuous mistakes and rare successful
orientations. Only this step opens the training distances. Inference scores
all placements without this screen. The fitted potential is a single linear
combination of physical measurements, even when anchored at a previous fit.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import logsumexp

from research.tributary.kit import Training, digest, load, sha, write
from . import capsule, equinox, firmament
from .samples import require


CORE = 609
RADIAL = firmament.RADIAL
SHELL = firmament.SHELL
PEAKS = firmament.PEAKS
END = CORE + RADIAL + SHELL + PEAKS
WIDTH = 80
BLOCKS = ("core", "shape", "environment", "radial", "complete")


def evidence(t, base):
    _, rows, labels, registry, stamp = equinox.verified(t, base, base / "equinox.json")
    buf, offsets, key = firmament.read(t, base)
    require(len(offsets) == len(t.ids) + 1, "Unmatched placement features")
    meta = dict(data=t.provenance(), upstream=stamp, features=key, code=sha(__file__))
    return rows, labels, registry, buf, offsets, meta


def screen(score, counts, distances, width=WIDTH):
    """Retain leaders, native list ranks and scarce positives on the fitting side."""
    require(
        len(counts) == 6
        and min(counts) > 0
        and sum(counts) == len(score) == len(distances) >= width >= 32
        and np.isfinite(score).all()
        and np.isfinite(distances).all()
        and (distances >= 0).all(),
        "Invalid fitting list",
    )
    start = np.cumsum(counts) - counts
    front = [np.arange(min(n, 4)) + i for i, n in zip(start, counts, strict=True)]
    priority = np.concatenate(
        [
            *front,
            np.argsort(distances, kind="stable")[:8],
            np.argsort(-score, kind="stable")[:width],
        ]
    )
    out = np.array(list(dict.fromkeys(priority))[:width], dtype=int)
    require(len(out) == width, "Too few distinct placements")
    return np.sort(out)


def select(data, ids, name):
    """Do not pass the type-pair identity to the shape increment."""
    require(name in BLOCKS, "Unknown potential")
    x = data["core"][ids]
    if name == "core":
        return np.ascontiguousarray(x)
    more = data["extra"]
    if name == "environment":
        add = more[ids, RADIAL:].astype(np.float32)
    elif name == "complete":
        add = more[ids].astype(np.float32)
    else:
        add = more[ids, :RADIAL].astype(np.float32)
        if name == "shape":
            add = add.reshape(len(add), -1, 9).sum(1)
    return np.column_stack((x, add))


def case_targets(d, mass):
    """Allow uncertainty at the hit boundary. Keep some weight on near misses."""
    require(
        d.ndim == 2
        and d.shape[0] == len(mass)
        and np.isfinite(d).all()
        and d.min() >= 0
        and np.isfinite(mass).all()
        and min(mass) > 0,
        "Missing training outcome",
    )
    weight = np.sqrt(mass) * np.exp(np.minimum(0.0, 0.86 * (2.5 - d.min(1))))
    y = 0.60 * np.exp(-0.5 * (d / 1.50) ** 2) + 0.4 * (d <= 2.0)
    y = np.maximum(1.0e-12, y)
    return y / y.sum(1, keepdims=True), weight / weight.sum()


def objective(z, target, mass, any_share):
    """Negative log probability of a hit and a cross entropy stabilizer."""
    logp = z - logsumexp(z, axis=1, keepdims=True)
    grad = np.exp(logp) - target
    loss = -np.sum(target * logp, axis=1)
    if any_share:
        posterior = logp + np.log(target)
        norm = logsumexp(posterior, axis=1, keepdims=True)
        grad += any_share * (target - np.exp(posterior - norm))
        loss = (1.0 - any_share) * loss - any_share * norm[:, 0]
    return mass @ loss, mass[:, None] * grad


def roughness():
    """Penalty on adjacent changes of slope in each nine-knot potential."""
    knots = np.array([-0.95, -0.48, -0.14, 0.15, 0.48, 0.92, 1.55, 2.35, 3.20])
    slope = np.diff(np.eye(9), axis=0) / np.diff(knots)[:, None]
    return np.diff(slope, axis=0) * 0.4


def dimensions(name):
    return {
        "core": CORE,
        "shape": CORE + 9,
        "environment": END - RADIAL,
        "radial": CORE + RADIAL,
        "complete": END,
    }[name]


@dataclass
class Design:
    matrix: np.ndarray
    target: np.ndarray
    mass: np.ndarray
    scale: np.ndarray
    anchor: np.ndarray
    curvature: np.ndarray
    penalty: np.ndarray


def prepare(x, prior, y, weight, name):
    """Center within molecule. The solver's normalization cancels at deployment."""
    n, width = y.shape
    m = dimensions(name)
    require(x.shape == (n * width, m) and len(prior) == CORE, "Wrong design")
    # Keep the full table in float32. Only small blocks need double precision.
    scale = np.zeros(m)
    for a in range(0, n, 64):
        h = slice(a, min(a + 64, n))
        b = x.reshape(n, width, m)[h]
        b -= b.mean(1, dtype=np.float64, keepdims=True)
        scale += weight[h] @ np.mean(np.square(b), axis=1, dtype=np.float64)
    scale = np.sqrt(np.maximum(scale, 0.04))
    if name in ("radial", "complete"):
        # A common scale keeps adjacent knots of rare pairs comparable.
        grid = scale[CORE : CORE + RADIAL].reshape(-1, 9)
        grid[:] = np.sqrt((grid**2).mean(1, keepdims=True))
    elif name == "shape":
        scale[CORE:] = np.sqrt(np.mean(scale[CORE:] ** 2))
    x /= scale
    anchor = np.zeros(m)
    anchor[:CORE] = 4.5 * prior * scale[:CORE]
    penalty = np.eye(m)
    if name in ("radial", "complete", "shape"):
        D = roughness()
        for j in range(CORE, CORE + (9 if name == "shape" else RADIAL), 9):
            penalty[j : j + 9, j : j + 9] += 1.5 * D.T @ D
    # Precondition only. The exact objective and gradients use every placement.
    # Approximate the conditional covariance at the starting energy. Keep
    # its first 12 ranks exactly and stratify the tail with 12 more poses.
    z = (x @ anchor.astype("f")).reshape(n, width)
    order = np.argsort(-z, axis=1, kind="stable")
    cut = np.r_[np.arange(12), np.linspace(12, width, 13).astype(int)]
    j = (cut[1:] + cut[:-1] - 1) // 2
    p = np.take_along_axis(z, order[:, j], axis=1).astype(float)
    p = 0.80 * p + np.log(np.diff(cut))
    p = np.exp(p - logsumexp(p, axis=1, keepdims=True))
    p = 0.9 * p + 0.1 * np.diff(cut) / width
    measured = x[(np.arange(n)[:, None] * width + order[:, j]).ravel()].reshape(
        n, len(j), m
    )
    measured -= np.einsum("ij,ijk->ik", p.astype("f"), measured)[:, None, :]
    measured *= np.sqrt(weight[:, None, None] * p[:, :, None]).astype("f")
    measured = measured.reshape(-1, m)
    gram = (measured.T @ measured).astype(float)
    require(
        np.isfinite(gram).all() and np.isfinite(x).all(), "Nonfinite placement terms"
    )
    return Design(x, y, weight, scale, anchor, gram, penalty)


def solve(d, reg, share, initial=None):
    """Solve for a regularized *change* to the score and fold it into one vector."""
    regularizer = reg * d.penalty
    root = np.linalg.cholesky(d.curvature + regularizer)
    u = solve_triangular(root.T, np.eye(len(root)))

    def evaluate(v):
        delta = u @ v
        logits = (d.matrix @ (d.anchor + delta).astype("f")).astype(float)
        cost, grad = objective(logits.reshape(d.target.shape), d.target, d.mass, share)
        pen = regularizer @ delta
        g = (d.matrix.T @ grad.ravel().astype("f")).astype(float)
        return cost + 0.5 * (delta @ pen), u.T @ (g + pen)

    v = (
        np.zeros(len(root))
        if initial is None
        else root.T @ (initial * d.scale - d.anchor)
    )
    result = minimize(
        evaluate,
        v,
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=200, maxls=45, ftol=3.0e-7, gtol=1.0e-5),
    )
    beta = (d.anchor + u @ result.x) / d.scale
    assert_ok = result.success or (
        result.nit == 200 and np.max(np.abs(result.jac)) < 2.0e-3
    )
    require(
        assert_ok and np.isfinite(beta).all(),
        f"Unstable potential {result.message} {result.nit} {np.max(np.abs(result.jac))}",
    )
    return beta, dict(
        iterations=int(result.nit),
        error=float(np.max(np.abs(result.jac))),
        loss=float(result.fun),
        converged=bool(result.success),
    )


def batch(indices, prior, labels, base, buf, offsets, mass):
    selected = []
    distances = []
    for i in indices:
        region = slice(offsets[i], offsets[i + 1])
        q = capsule.get(base / "quadrant", labels[i])["d"]
        prediction = buf["core"][region] @ prior
        ids = screen(prediction, buf["runs"][i], q)
        selected.append(ids + offsets[i])
        distances.append(q[ids])
    y, w = case_targets(np.array(distances), mass[indices])
    return np.concatenate(selected), y, w


def fit_one(job):
    pair, ids, fit_stamp, check_stamp, block, out = job
    start = monotonic()
    base, labels, weights, buf, offsets, mass, cert = _training
    prior = weights[pair][0]["reach"]
    selected, y, w = batch(ids, prior, labels, base, buf, offsets, mass)
    x = select(buf, selected, block)
    d = prepare(x, prior, y, w, block)
    records = {}
    for reg in (0.035, 0.18):
        previous = None
        for share in (0.0, 0.85):
            beta, report = solve(d, reg, share, previous)
            previous = beta
            key = f"{block}.{reg:g}.{share:g}"
            records[key] = dict(coef=beta.tolist(), report=report)
            print(
                equinox.key(pair),
                key,
                report["iterations"],
                round(report["error"], 6),
                round(monotonic() - start, 1),
                flush=True,
            )
    dest = out / f"{equinox.key(pair)}-{block}.json"
    temp = dest.with_suffix(".part")
    write(
        temp,
        dict(
            source=cert,
            fit=fit_stamp,
            check=check_stamp,
            n=len(ids),
            block=block,
            sample=digest(selected.tolist()),
            results=records,
        ),
    )
    temp.replace(dest)
    return dest


def validate(path, cert, train, check, block):
    data = load(path)
    require(
        data["source"] == cert
        and data["fit"] == digest(train)
        and data["check"] == digest(check)
        and data["n"] == len(train)
        and data["block"] == block,
        "Unmatched potential training",
    )
    expected = {
        f"{block}.{reg:g}.{share:g}" for reg in (0.035, 0.18) for share in (0.0, 0.85)
    }
    require(set(data["results"]) == expected, "Missing potential")
    for r in data["results"].values():
        require(
            len(r["coef"]) == dimensions(block) and np.isfinite(r["coef"]).all(),
            "Wrong energy",
        )
    return data


def fit(kit, base, out, workers, blocks=BLOCKS, nested=False):
    global _training
    out.mkdir(exist_ok=True)
    with Training(kit) as t:
        _, labels, registry, buf, offsets, cert = evidence(t, base)
        mass = np.array([t.data.rows[key]["weight"] for key in t.ids])
        index = {k: i for i, k in enumerate(t.ids)}
        _training = base, labels, registry, buf, offsets, mass, cert
        jobs = {}
        for block in blocks:
            for pair in equinox.KEYS:
                if (len(pair) == 2) != nested:
                    continue
                train, check = equinox.split(t, pair)
                require(not set(train).intersection(check), "Included check case")
                dest = out / f"{equinox.key(pair)}-{block}.json"
                if dest.exists():
                    validate(dest, cert, train, check, block)
                    continue
                ids = np.array([index[k] for k in train])
                jobs[dest] = pair, ids, digest(train), digest(check), block, out
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for f in as_completed([pool.submit(fit_one, j) for j in jobs.values()]):
            result = f.result()
            require(result in jobs, "Unscheduled potential")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--blocks", nargs="+", choices=BLOCKS, default=BLOCKS)
    p.add_argument("--nested", action="store_true")
    fit(**vars(p.parse_args()))
