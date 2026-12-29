"""Bezel. Learn which of the competing orientations deserves the first rank.

One linear score per comparison. For the switching loss the reference is
the highest spatial vote from Reach. An additional intercept is common to
all challengers. Labels for the held blocks are absent from the input.
"""

import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from docking.keystone import dovetail
from research.tributary.kit import Training, digest, load
from . import asterism, azimuth, sundial
from .samples import require

BASIC = 13
CHEMISTRY = 13 + 693
SCORES = CHEMISTRY + len(asterism.NAMES)
COMPONENTS = (azimuth.WIDTH - SCORES) // 3
PROPOSALS = (tuple(range(5)), tuple(range(9)), (0, 9, 13), tuple(range(17)))


def fields(ctrl):
    voter = ctrl["parameters"]["1"]["selector"]
    prior = [*dovetail.SIMPLE, *ctrl["terms"][357:593]]
    fixed = [
        k
        for k, name in zip([*range(13), *range(13 + 373, 13 + 609)], prior, strict=True)
        if name in voter
    ]
    require(
        len(fixed) == 83
        and all(set(m["selector"]) == set(voter) for m in ctrl["parameters"].values()),
        "Unexpected selector terms",
    )
    all_scores = list(range(SCORES, azimuth.WIDTH))
    main = list(range(SCORES, SCORES + COMPONENTS))
    star = np.arange(CHEMISTRY, SCORES).reshape(4, 2, 8, 3)
    global_vote = star[:, :, 0, :].ravel().tolist()
    fragments = star[:, 1, :, :].ravel().tolist()
    runs = star[:, 0, :, :].ravel().tolist()
    data = dict(
        original=fixed,
        margins=main,
        spatial=main + global_vote,
        atoms=main + star[:, 1, :2, :].ravel().tolist(),
        shape=main + fragments,
        runs=main + runs,
        chemical=fixed + main,
        whole=fixed + main + global_vote,
        pieces=fixed + main + fragments,
        alt=all_scores,
        mixture=fixed + all_scores + fragments,
        detailed=list(range(CHEMISTRY)) + fragments + all_scores,
    )
    return {k: np.asarray(v) for k, v in data.items()}


def trials():
    # A source-specific ablation can only depend on its own candidate list.
    for name in (
        "original",
        "margins",
        "spatial",
        "atoms",
        "shape",
        "runs",
        "chemical",
        "whole",
        "pieces",
    ):
        for which in ("first", "pair"):
            yield name, 0, which, 0.04
        yield name, 1, "pair", 0.04
    for name in ("alt", "mixture"):
        for p in (0, 2, 3):
            for which in ("first", "pair"):
                yield name, p, which, 0.04
    for name in ("pieces", "mixture", "detailed"):
        for reg in (0.012, 0.18):
            yield name, 0 if name == "pieces" else 3, "pair", reg


def comparisons(s, train, slots, loss):
    table = s.grid[train][:, slots]
    okay = table >= 0
    y = s.y[np.maximum(table, 0)]
    require((y[okay] >= 0).all(), "Hidden labels in a training comparison")
    compete = okay[:, :, None] & okay[:, None, :] & (y[:, :, None] != y[:, None, :])
    if loss == "first":
        i, b = np.nonzero(compete[:, 0])
        a = np.zeros_like(b)
    elif loss == "pair":
        i, a, b = np.nonzero(np.triu(compete, k=1))
    else:
        raise ValueError("Unexpected comparison")
    # Normalize the total weight per case. A large search list may produce
    # many correlated contrasts for only one query.
    left, right = np.asarray(slots)[a], np.asarray(slots)[b]
    priority = np.array([*range(9), *range(4), *range(4)])
    w = 1.0 / np.sqrt(1 + priority[left] + priority[right])
    w = w / np.bincount(i, w)[i] * np.sqrt(s.weight[train[i]])
    return (
        table[i, a],
        table[i, b],
        (a == 0).astype(float),
        y[i, b].astype(float),
        w / w.sum(),
    )


def solve(x, y, w, rate):
    def objective(beta):
        z = x @ beta
        return w @ (np.logaddexp(0, z) - y * z) + 0.5 * rate @ (beta**2), x.T @ (
            w * (expit(z) - y)
        ) + rate * beta

    out = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=400, ftol=1.0e-11, gtol=5.0e-7),
    )
    require(out.success, str(out.message))
    return out.x


def train_model(s, examples, columns, reg):
    a, b, switch, y, w = examples
    x = np.column_stack(
        (switch, s.x[np.ix_(b, columns)].astype(float) - s.x[np.ix_(a, columns)])
    )
    scale = np.sqrt(np.maximum(1.0e-6, w @ (x * x)))
    scale[0] = 1.0
    penalty = np.full(len(scale), reg)
    penalty[0] *= 0.15
    # An estimated baseline confidence costs one learned coefficient.
    penalty[1:][columns == 0] *= 0.1
    return solve(x / scale, y, w, penalty) / scale


def predict(s, held, slots, columns, beta):
    grid = s.grid[held][:, slots]
    val = s.x[np.ix_(np.maximum(grid.ravel(), 0), columns)] @ beta[1:]
    val = val.reshape(grid.shape)
    val -= val[:, [0]]
    val[:, 1:] += beta[0]
    val[grid < 0] = -np.inf
    return val


def run(kit, base, cache, out):
    with Training(kit) as t:
        s = sundial.read(t, cache)
        ctrl = load(base / "ephemeris/control.json")
        require(
            ctrl["data"] == t.provenance()
            and load(base / "azimuth/manifest.json")["control"] == digest(ctrl),
            "Different control",
        )
        cols = fields(ctrl)
        picks = dict(
            truss=s.choice[s.check],
            reach=np.zeros(len(t.ids), int),
            six=np.full(len(t.ids), 9),
            focus=np.full(len(t.ids), 13),
        )
        models = {}
        examples = {}
        for name, p, loss, reg in trials():
            indices = cols[name]
            slots = PROPOSALS[p]
            experts = 3 if p >= 2 or name in {"alt", "mixture", "detailed"} else 1
            n = 306 + 609 * experts + 1 + len(indices)
            require(
                n + 84 <= 4096 and (experts == 3 or max(indices) < SCORES + COMPONENTS),
                "Expert budget",
            )
            trial = f"{name}.{len(slots)}.{loss}.{reg:g}"
            z = np.full((len(t.ids), len(slots)), np.nan)
            folds = {}
            for k in range(1, 6):
                a, b = s.split(k)
                if (k, p, loss) not in examples:
                    examples[k, p, loss] = comparisons(s, a, slots, loss)
                ex = examples[k, p, loss]
                beta = train_model(s, ex, indices, reg)
                folds[str(k)] = dict(
                    coefficients=beta.tolist(),
                    cases=len(a),
                    pairs=len(ex[0]),
                    training=digest(t.folds[k - 1][0]),
                )
                z[s.case[b]] = predict(s, b, slots, indices, beta)
            require(
                np.isfinite(z[:, 0]).all() and not np.isnan(z).any(),
                "Incomplete predictions",
            )
            chosen = z.argmax(1)
            check = np.asarray(slots)[chosen]
            picks[trial] = check
            models[trial] = dict(
                count=n,
                columns=indices.tolist(),
                experts=experts,
                slots=list(slots),
                folds=folds,
            )
            # The original selector is only a fallback at inference. Its
            # weights and its predictions never entered the fitting table.
            if p != 2:
                ci = s.choice[s.check]
                r = np.arange(len(ci))
                for margin in (0.5, 1.25):
                    label = f"{trial}.hold{margin:g}"
                    picks[label] = np.where(z[r, chosen] > z[r, ci] + margin, check, ci)
                    models[label] = dict(count=n + 84, base=trial, margin=margin)
            print(trial, n, int(np.sum(check != picks["truss"])), flush=True)
        sundial.save(out, s, __file__, models, picks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "base", "cache", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
