"""Route one query between Jade, Surface and the six-search score.

An input policy must finish before any of the three searches. An output
policy can inspect their predictions. Candidate sets and fitting records
are shared, so the two policies can be compared case by case.
"""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from research.tributary.kit import Training
from . import polaris, sundial, mariner, bezel
from .samples import require

FIRST = np.array([0, 9, 18])


def input_fields(x):
    a, b = len(mariner.MOL), len(mariner.MOL) + len(mariner.SITE)
    yield "always", x[:, :0]
    yield "molecule", x[:, :a]
    yield "pocket", x[:, a:b]
    yield "both", x
    left = x[:, [0, 2, 5, 9, 11, 12]]
    right = x[:, [a + 3, a + 4, a + 8, a + 11, a + 13, a + 14]]
    yield (
        "products",
        np.column_stack(
            (x, (left[:, :, None] * right[:, None, :]).reshape(len(x), -1))
        ),
    )


def observed(s, pairs):
    first = s.grid[:, FIRST]
    second = s.grid[:, FIRST + 1]
    other = np.where(second < 0, first, second)
    main = s.x[first, :13]
    delta = main - s.x[other, :13]
    score = s.x[first, 13:52]
    near = pairs[:, FIRST][:, :, FIRST]
    # One row per expert. The observations include relative position,
    # contact overlap and variation in the three independently fitted scores.
    absolute = np.concatenate((main, delta, score), 2)
    center = absolute.mean(axis=1, keepdims=True)
    d = np.concatenate((np.exp(-0.5 * near[..., :2]), near[..., 2:]), 3)
    return np.column_stack(
        (
            absolute.reshape(len(main), -1),
            (absolute - center).reshape(len(main), -1),
            d[:, 0, 1],
            d[:, 0, 2],
            d[:, 1, 2],
        )
    )


def linear(x, y, w, reg):
    """Learn a gain relative to the first expert. Fold scaling is absorbed."""
    w = w / w.sum()
    mean = w @ x
    centered = x - mean
    scale = np.sqrt(np.maximum(1e-8, w @ (centered**2)))
    design = centered / scale
    target = y[:, 1:] - y[:, 0:1]
    avg = w @ target
    cov = design.T * w
    beta = solve(
        cov @ design + reg * np.eye(design.shape[1]),
        cov @ (target - avg),
        assume_a="pos",
    )
    b = beta / scale[:, None]
    return np.vstack((avg - mean @ b, b))


def duel(x, y, w, reg):
    """Fit a shared utility only where two first poses disagree on success."""
    i, j, k = np.nonzero(np.triu(y[:, :, None] != y[:, None, :], 1))
    features = np.column_stack((np.ones(len(x)), x))
    diff = np.eye(3)[k, 1:] - np.eye(3)[j, 1:]
    a = (features[i, :, None] * diff[:, None, :]).reshape(len(i), -1)
    v = w[i] / np.bincount(i)[i]
    v /= v.sum()
    rms = np.sqrt(np.maximum(1e-6, v @ (a * a)))
    penalty = np.full(a.shape[1], reg)
    penalty[:2] *= 0.04
    beta = bezel.solve(a / rms, y[i, k], v, penalty) / rms
    return beta.reshape(-1, 2)


def run(kit, base, cache, out, joint=False):
    with Training(kit) as t:
        require(cache.resolve() == (base / "polaris").resolve(), "Different table")
        s, pairs, _, old = polaris.study(t, base, joint=joint)
        desc, stamp = mariner.read(t, base / "mariner.json")
        fields = dict(input_fields(desc[s.case]))
        pre = set(fields)
        post = observed(s, pairs)
        fields["predictions"] = post
        fields["hybrid"] = np.column_stack((desc[s.case], post))
        assisted = np.column_stack(
            (s.choice[s.check], 9 + old.optic, np.full(len(t.ids), 18))
        )
        models = {}
        choices = {}
        for name, x in fields.items():
            for kind, method, rate in (("duel", duel, 0.10), ("gain", linear, 2.0)):
                label = f"{name}.{kind}"
                params = {}
                z = np.full((len(t.ids), 2), np.nan)
                for k in range(1, 6):
                    fit, check = s.split(k)
                    y = s.y[s.grid[fit][:, FIRST]].astype(float)
                    require((y >= 0).all(), "Check outcome in training")
                    w = np.sqrt(s.weight[fit])
                    beta = method(x[fit], y, w, rate)
                    params[str(k)] = beta.tolist()
                    z[s.case[check]] = x[check] @ beta[1:] + beta[0]
                require(np.isfinite(z).all(), "Invalid router")
                coefficient_count = 2 * (x.shape[1] + 1)
                total = polaris.BASE + coefficient_count
                require(total + 168 <= 4096, "Model too large")
                gate = np.column_stack((np.zeros(len(z)), z)).argmax(1)
                ids = np.arange(len(z))
                counts = np.bincount(gate, minlength=3)
                choices[label] = FIRST[gate]
                choices[label + ".selected"] = assisted[ids, gate]
                models[label] = dict(
                    count=total,
                    router=coefficient_count,
                    pre=name in pre,
                    folds=params,
                    routes=counts.tolist(),
                    descriptors=stamp,
                )
                models[label + ".selected"] = dict(count=total + 168, base=label)
                print(label, coefficient_count, counts.tolist(), flush=True)
        sundial.save(out, s, __file__, models, choices)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "cache", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--joint", action="store_true")
    run(**vars(p.parse_args()))
