"""Navigator. How well can query and site descriptors route three energy fits?

The pre-search router cannot inspect any predicted coordinate. Its prediction
is an energy index. The post-search control can use the actual support margins,
including disagreements among the three fitted scoring rules.
"""

import argparse
from pathlib import Path
import numpy as np
from scipy.special import expit
from research.tributary.kit import Training
from . import bezel, sundial, pilot
from .samples import require

FIRST = np.array([0, 9, 13])
BASE = 306 + 3 * 609


def designs(s, desc):
    # Expert-specific offsets and interactions are identifiable relative to
    # expert 0. No outcome or group information is used as a covariate.
    eye = np.eye(3)[None, :, 1:]

    def gates(x):
        z = np.column_stack((np.ones(len(x)), x))
        return (z[:, None, :, None] * eye[:, :, None, :]).reshape(len(x), 3, -1)

    raw = desc[s.case]
    mol = raw[:, : len(pilot.LIGAND)]
    site = raw[:, len(pilot.LIGAND) : -1]
    n = len(raw)
    yield "constant", gates(raw[:, :0])
    yield "ligand", gates(mol)
    yield "site", gates(site)
    inputs = gates(raw)
    yield "inputs", inputs
    interactions = (mol[:, :, None] * site[:, None, :]).reshape(n, -1)
    yield "coupled", gates(np.column_stack((raw, interactions)))
    top = s.grid[:, FIRST]
    second = s.grid[:, FIRST + 1]
    main = s.x[top, :13]
    gap = main - s.x[np.where(second >= 0, second, top), :13]
    cross = s.x[top, bezel.SCORES :]
    direct = np.concatenate((main, gap, cross), axis=2)
    yield "observed", np.concatenate((gates(raw[:, :0]), direct), axis=2)
    yield "combined", np.concatenate((inputs, direct), axis=2)
    # Allow ligand flexibility, charge and receptor crowding to change
    # how much to trust a score or a mode-support margin.
    factors = raw[:, [0, 1, 10, len(pilot.LIGAND) + 2]]
    mixed = (
        np.concatenate([main[:, :, [0, 3, 8, 10]], gap[:, :, [0, 3, 8, 10]]], axis=2)[
            :, :, :, None
        ]
        * factors[:, None, None, :]
    ).reshape(n, 3, -1)
    yield "adaptive", np.concatenate((inputs, direct, mixed), axis=2)


def compare(s, x, fit, test, reg):
    y = s.y[s.grid[fit][:, FIRST]]
    require(np.min(y) >= 0, "A check outcome reached the router")
    eligible = np.triu(y[:, :, None] != y[:, None, :], 1)
    a, b, c = np.nonzero(eligible)
    diff = x[fit[a], c] - x[fit[a], b]
    weight = np.sqrt(s.weight[fit[a]]) / np.bincount(a)[a]
    weight /= weight.sum()
    rms = np.sqrt(np.maximum(1.0e-6, weight @ (diff**2)))
    rates = np.full(len(rms), reg)
    rates[:2] *= 0.08
    beta = bezel.solve(diff / rms, y[a, c].astype(float), weight, rates) / rms
    z = x[test] @ beta
    return z - z[:, :1], beta


def classify(s, x, fit, test, reg):
    # Alternative fit. Predict the binary event directly, including cases
    # where all three experts succeeded or none succeeded.
    y = s.y[s.grid[fit][:, FIRST]].ravel()
    require(np.min(y) >= 0, "A check outcome reached the classifier")
    train = x[fit].reshape(len(y), -1)
    v = np.repeat(np.sqrt(s.weight[fit]), 3)
    v /= v.sum()
    center = v @ train
    scale = np.sqrt(np.maximum(1.0e-6, v @ ((train - center) ** 2)))
    z = np.column_stack((np.ones(len(y)), (train - center) / scale))
    penalty = np.r_[0.002, np.full(len(scale), reg)]
    beta = bezel.solve(z, y, v, penalty)
    coef = beta[1:] / scale
    offset = beta[0] - center @ coef
    return expit(x[test] @ coef + offset), np.r_[offset, coef]


def run(kit, base, cache, out, *, legacy):
    with Training(kit) as t:
        s = sundial.read(t, cache)
        items = pilot.project(t, legacy)
        models = {}
        picks = {}
        for name, x in designs(s, items):
            pre = name not in ("observed", "combined", "adaptive")
            for reg in (0.02, 0.18):
                for kind in ("duel", "event"):
                    trial = f"{name}.{kind}.{reg:g}"
                    book = {}
                    q = np.full((len(t.ids), 3), np.nan)
                    for k in range(1, 6):
                        a, b = s.split(k)
                        scores, beta = (compare if kind == "duel" else classify)(
                            s, x, a, b, reg
                        )
                        q[s.case[b]] = scores
                        book[str(k)] = beta.tolist()
                    require(np.isfinite(q).all(), "Non-finite router")
                    route = q.argmax(1)
                    counts = np.bincount(route, minlength=3).tolist()
                    choice = FIRST[route]
                    picks[trial] = choice
                    models[trial] = dict(
                        count=BASE + len(book["1"]),
                        folds=book,
                        pre=pre,
                        routes=counts,
                        loss=kind,
                    )
                    # An independent comparison retains the original selector
                    # whenever that same engine was chosen.
                    picks[trial + ".voter"] = np.where(
                        route == 0, s.choice[s.check], choice
                    )
                    models[trial + ".voter"] = dict(
                        count=BASE + len(book["1"]) + 84, base=trial
                    )
                    print(trial, counts, flush=True)
        sundial.save(out, s, __file__, models, picks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "base", "cache", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--legacy", type=Path, required=True)
    run(**vars(p.parse_args()))
