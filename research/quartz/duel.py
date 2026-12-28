"""Fit the change in recovery when another orientation replaces the incumbent.

Use the nested outer training side from Jasper. Study a squared-error estimate
of net wins, a conditional logit on discordant outcomes, and the more limited
decision between the first two orientations. Each method needs one set of
277 contrasts and one intercept, in addition to Jade's 679 coefficients.
"""

import argparse
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve
from scipy.special import expit

from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import numeric_save
from . import selector

METHODS = ("tack", "duel", "second")


def pairs(x, d, guard):
    if (
        x.ndim != 2
        or not len(x)
        or len(x) != len(d)
        or not np.isfinite(x).all()
        or not np.isfinite(d).all()
    ):
        raise ValueError("Missing comparisons")
    delta = np.asarray(x[1:], dtype=float) - x[0]
    features = np.column_stack((np.ones(len(delta)), delta))
    good = ((d <= 2.0) & (x[:, guard] >= 0.75)).astype(float)
    target = good[1:] - good[0]
    return features, target


def estimate(x, y, weight, method):
    if method not in METHODS or x.shape[1] + 679 >= 1000:
        raise ValueError("Unknown comparison or too many coefficients")
    if method != "tack":
        take = y != 0.0
        x, y, weight = x[take], y[take], weight[take]
    if not (
        len(weight) > 0
        and len(x) == len(y) == len(weight)
        and np.all(weight > 0.0)
        and np.isfinite(x).all()
        and np.isfinite(y).all()
        and np.isfinite(weight).all()
    ):
        raise ValueError("No useful training pairs")
    w = weight / weight.sum()
    scale = np.sqrt(np.maximum(0.01, w @ (x * x)))
    design = x / scale
    penalty = np.full(x.shape[1], 0.10)
    penalty[0] = 0.005
    if method == "tack":
        h = design.T @ (w[:, None] * design)
        b = solve(h + np.diag(penalty), design.T @ (w * y), assume_a="pos")
    else:
        # Penalized conditional likelihood given exactly one of two poses wins.
        b = np.zeros(len(scale))
        binary = (y > 0.0).astype(float)
        for _ in range(40):
            prob = expit(design @ b)
            grad = design.T @ (w * (prob - binary)) + penalty * b
            if np.max(np.abs(grad)) < 1.0e-8:
                break
            h = design.T @ ((w * prob * (1 - prob))[:, None] * design)
            b -= solve(h + np.diag(penalty), grad, assume_a="pos")
        else:
            raise RuntimeError("Pairwise likelihood did not converge")
    if not np.isfinite(b).all():
        raise ValueError("Nonfinite pair coefficients")
    return b / scale


def fit(t, blocks, names):
    guard = names.index("move.gap")
    models = {}
    for k, (allowed, check) in enumerate(t.folds, 1):
        rows = blocks[k]
        if set(rows) != set(allowed) or set(rows) & set(check):
            raise ValueError("Invalid fitting set")
        samples = []
        for i in allowed:
            x, d = rows[i]
            if len(d) < 2:
                continue
            xx, y = pairs(x, d, guard)
            rank = np.arange(1, len(x))
            w = 1.0 / rank
            factor = np.sqrt(t.data.rows[i]["weight"])
            samples.append((xx, y, factor * w / w.sum(), rank, np.full(len(w), factor)))
        x, y, w, r, unit = map(np.concatenate, zip(*samples, strict=True))
        fits = {}
        for method in METHODS:
            take = (r == 1) if method == "second" else (r >= 1)
            weight = unit if method == "second" else w
            beta = estimate(x[take], y[take], weight[take], method)
            fits[method] = dict(zip(["intercept", *names], beta.tolist(), strict=True))
        models[str(k)] = dict(
            fit=digest(allowed),
            check=digest(check),
            pairs=len(y),
            discordant=int((y != 0.0).sum()),
            weights=fits,
        )
        print("fold", k, "pairs", len(y), "discordant", int((y != 0.0).sum()))
    return models


def decision(x, names, weights, method):
    if (
        method not in METHODS
        or set(weights) != {"intercept", *names}
        or len(weights) + 679 >= 1000
    ):
        raise ValueError("Incorrect duel terms")
    if not (
        x.ndim == 2 and x.shape[1] == len(names) and len(x) and np.isfinite(x).all()
    ):
        raise ValueError("Missing orientation measurements")
    choices = x[1:2] if method == "second" else x[1:]
    contrasts = np.asarray(choices, dtype=float) - x[0]
    delta = weights["intercept"] + contrasts @ np.asarray([weights[n] for n in names])
    if not np.isfinite(delta).all():
        raise ValueError("Invalid pairwise prediction")
    return int(np.argmax(np.r_[0.0, delta]))


def run(kit, root, out):
    with Training(kit) as t:
        names, blocks, held, meta = selector.dataset(t, root, root / "jasper")
        models = fit(t, blocks, names)
        out.mkdir(exist_ok=False)
        rows = []
        for i in t.ids:
            k, x, coords = held[i]
            w = models[str(k)]["weights"]
            selected = [0] + [decision(x, names, w[m], m) for m in METHODS]
            fp = numeric_save(out / (i + ".npz"), xyz=coords[selected])
            flags = (x[selected, names.index("move.gap")] >= 0.75).tolist()
            rows.append(
                dict(
                    id=i,
                    fold=k,
                    choices=selected,
                    poses=len(selected),
                    steric=flags,
                    sha256=fp,
                )
            )
        with (out / "jobs.jsonl").open("x") as handle:
            for r in rows:
                handle.write(json.dumps(r, allow_nan=False, sort_keys=True) + "\n")
        write(out / "models.json", models)
        write(
            out / "manifest.json",
            dict(
                **meta,
                names=["jade", *METHODS],
                models=digest(models),
                source=sha(__file__),
                features=names,
                coefficients=680 + len(names),
                jobs_sha256=digest(rows),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
