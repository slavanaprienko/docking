"""Bolero. Refit the energy against convincing impostors in each fitting case.

The hard set includes high-scoring poses, near-reference poses and a systematic
sample from the rest. Only fitting cases enter this step. All new coefficients
replace the original energy vector, leaving a single predictor at inference.
"""

from concurrent.futures import ProcessPoolExecutor
import argparse
import multiprocessing
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.special import expit

from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import read_case, read_jobs, run_jobs
from research.quartz import pools
from . import rhythm, cadence, gyre, motif, choose

METHODS = (
    ("density", 0.1),
    ("density", 1.0),
    ("hit", 0.1),
    ("hit", 1.0),
    ("event", 0.35),
    ("event", 1.5),
)


def prepare(x, d, initial):
    score = x @ initial.astype(x.dtype)
    idx = np.unique(
        np.r_[
            np.argsort(-score, kind="stable")[:48],
            np.argsort(d, kind="stable")[:16],
            np.linspace(0, len(d) - 1, 16, dtype=int),
        ]
    )
    a = x[idx]
    center = a.mean(0, keepdims=True)
    return (a - center) * (2.5 / max(0.05, score.std())), d[idx]


def conditional(score, target, start, owner, weights, event):
    prob, logz = choose.prob(score, start, owner)
    if event:
        # Reward total probability assigned to any plausible match.
        mass = np.add.reduceat(prob * target, start)
        return -weights @ np.log(mass), weights[owner] * prob * (
            1 - target / mass[owner]
        )
    return weights @ logz - (target * weights[owner]) @ score, weights[owner] * (
        prob - target
    )


def solve(x, d, start, size, weights, initial):
    owner = np.repeat(np.arange(len(size)), size)
    quality = weights * np.exp(
        -0.6 * np.maximum(0.0, np.minimum.reduceat(d, start) - 2.0) ** 2
    )
    quality /= quality.sum()
    # Use the initial score for conditioning. This matrix is never exported.
    p, _ = choose.prob((x @ initial.astype(x.dtype)).astype(float), start, owner)
    w = quality[owner] * (0.45 * p + 0.55 / size[owner])
    gram = gyre.covariance(x, w)
    penalty = gram + 0.10 * np.diag(np.maximum(0.08, np.diag(gram)))
    solutions = {}
    for family, reg in METHODS:
        utility = (
            0.02 + 0.70 * expit(5.0 * (2.0 - d)) + 0.28 * np.exp(-0.5 * (d / 1.45) ** 2)
        )
        if family == "density":
            y, _ = choose.prob(-0.5 * (d / 1.2) ** 2, start, owner)
        elif family == "hit":
            y = utility**2 / np.add.reduceat(utility**2, start)[owner]
        elif family == "event":
            y = utility
        else:
            raise ValueError("Unknown conditional objective")

        def risk(z, beta):
            loss, grad = conditional(z, y, start, owner, quality, family == "event")
            delta = beta - initial
            shrink = reg * (penalty @ delta)
            return loss + 0.5 * delta @ shrink, grad, shrink

        beta, stats = gyre.optimize(x, gram + reg * penalty, initial, risk, 70)
        solutions[f"{family}-{reg:g}"] = dict(weights=beta.tolist(), stats=stats)
    return solutions


def fitfold(k):
    t = _train
    fit, check = t.folds[k - 1]
    if set(fit) & set(check) or k not in _prior:
        raise ValueError("Wrong partition")
    initial = _prior[k][0]["shell-tight"]
    begin = monotonic()
    pairs = [prepare(*_cases[i], initial) for i in fit]
    sizes = np.array([len(z) for z, _ in pairs])
    starts = np.cumsum(np.r_[0, sizes[:-1]])
    x = np.concatenate([v for v, _ in pairs])
    d = np.concatenate([v for _, v in pairs])
    del pairs
    weight = np.sqrt([t.data.rows[i]["weight"] for i in fit])
    print(k, "contrasts", len(x), flush=True)
    models = solve(x, d, starts, sizes, weight, initial)
    print(
        k,
        round(monotonic() - begin, 2),
        [v["stats"]["iterations"] for v in models.values()],
        flush=True,
    )
    return str(k), dict(fit=digest(fit), check=digest(check), models=models)


def anchors(t, root):
    return motif.folds(t, root / "anchor", surface=root / "shoal-fit.json")


def train(kit, root, fit, workers):
    global _train, _cases, _prior
    with Training(kit) as _train:
        _prior, proof = anchors(_train, root)
        rows, meta, _ = rhythm.verified(_train, root)
        dist, trace = pools.targets(_train, root, ("first", "reach", "folio"))
        _cases = {}
        for i, r in zip(_train.ids, rows, strict=True):
            x = np.ascontiguousarray(
                read_case(root / "rhythm", r)["x"][:, :609], dtype="f"
            )
            d = dist[i]
            if len(x) != len(d) or not np.isfinite(x).all() or not np.isfinite(d).all():
                raise ValueError("Missing measurements")
            _cases[i] = x, d
        print("Collected", len(_cases), "cases", flush=True)
        with ProcessPoolExecutor(
            min(workers, 5), mp_context=multiprocessing.get_context("fork")
        ) as pool:
            results = dict(pool.map(fitfold, range(1, 6)))
        write(
            fit,
            dict(
                data=_train.provenance(),
                source=sha(__file__),
                initial=proof,
                terms=digest(meta),
                targets=trace,
                solver=sha(gyre.__file__),
                folds=results,
            ),
        )


def validate(t, root, fit, meta):
    models, proof = anchors(t, root)
    run = load(fit)
    if (
        run["data"] != t.provenance()
        or run["source"] != sha(__file__)
        or run["initial"] != proof
        or run["solver"] != sha(gyre.__file__)
        or run["terms"] != digest(meta)
    ):
        raise ValueError("Unverified fold energy")
    result = {}
    for k, (fit_ids, check) in enumerate(t.folds, 1):
        field = run["folds"][str(k)]
        if field["fit"] != digest(fit_ids) or field["check"] != digest(check):
            raise ValueError("Changed fold")
        terms = {}
        for family, reg in METHODS:
            key = f"{family}-{reg:g}"
            c = np.array(field["models"][key]["weights"])
            if c.shape != (609,) or not np.isfinite(c).all():
                raise ValueError("Changed energy")
            terms[key] = c
        result[k] = terms
    return models, result, digest(run)


def place(kit, root, fit, out, workers):
    with Training(kit) as t:
        rows, meta, _ = rhythm.verified(t, root)
        models, terms, stamp = validate(t, root, fit, meta)
        m = load(root / "dovetail/manifest.json")
        old = read_jobs(root / "dovetail")
        if (
            digest(old) != m["jobs_sha256"]
            or m["data"] != t.provenance()
            or [v["id"] for v in old] != t.ids
        ):
            raise ValueError("Missing control")
        tasks = []
        for row, ref in zip(rows, old, strict=True):
            fold = row["fold"]
            rank, force = models[fold]
            tasks.append(
                (
                    kit,
                    root,
                    (row, rank["shell-tight"], force),
                    terms[fold],
                    ref,
                    m["names"].index("strong"),
                    out,
                )
            )
        out.mkdir(exist_ok=False)
        jobs = run_jobs(tasks, cadence.place, out, workers)
        if [r["id"] for r in jobs] != t.ids:
            raise ValueError("Missing cases")
        names = ["strong", *terms[1]]
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                fit=stamp,
                control=digest(m),
                names=names,
                parameters={k: 915 for k in names},
                jobs_sha256=digest(jobs),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "root", "fit"):
        p.add_argument(key, type=Path)
    p.add_argument("--place", type=Path)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    if a.place:
        place(a.kit, a.root, a.fit, a.place, a.workers)
    else:
        train(a.kit, a.root, a.fit, a.workers)
