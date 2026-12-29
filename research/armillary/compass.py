"""Rank the pooled poses using rescoring and chemical consensus across engines.

All candidates are measured with the same two empirical potentials. Distances
between placements and overlap between ligand-receptor interaction fingerprints
are measured relative to the same independent lists, even for the extra Truss
candidate. The training method never sees a six-search check outcome.
"""

import argparse
from pathlib import Path
import numpy as np

from research.keystone import choose
from research.tributary.kit import Training, sha, write, digest
from .samples import read, require
from .pilot import useful
from .measure import measured
from .after import matched, recalculate


def support(valid, x, comparison, chemical=True):
    """Ordered poses are weighted per source. Additional copies cast no extra votes."""
    features = []
    for begin in (0, 9):
        ref = slice(begin, begin + 9)
        score = np.where(valid[:, ref], x[:, ref, 0], -np.inf)
        score -= score.max(axis=1, keepdims=True)
        m = comparison[:, :, :, 0][:, :, ref]
        c = comparison[:, :, :, 1][:, :, ref]
        near = score[:, None, :]
        for metric, scale in ((m, 0.7), (m, 1.6), (c, 1.1)):
            a = np.exp(-0.5 * metric / scale**2)
            q = np.max(near - 0.5 * metric / scale**2, axis=2)
            features.extend((a[:, :, 0], np.exp(q), np.maximum(-5.0, q)))
        if chemical:
            for j in (2, 3, 4):
                overlap = comparison[:, :, ref, j]
                features.extend(
                    (overlap[:, :, 0], np.max(overlap * np.exp(0.4 * near), axis=2))
                )
    return np.stack(features, axis=2).astype("f")


def predictors(s, arrays, energy):
    grid = s.row
    idx = np.maximum(grid, 0)
    valid = grid >= 0
    energy = energy[idx]
    common = s.common[idx]
    d = arrays["overlap"]
    geo = support(valid, common, d, False)
    contacts = support(valid, common, d, True)
    # The six-search first pose is only tested as an alternative at inference.
    # The fit targets apply purely to orientations, never to a source id.
    yield "energy", energy
    yield "geometry", geo
    yield "contacts", contacts
    yield "joint", np.concatenate((contacts, energy), axis=2)
    shape = arrays["empirical"][:, 373:609][idx]
    yield "surface", np.concatenate((contacts, energy, shape), axis=2)
    local = arrays["local"][idx]
    yield "local", np.concatenate((contacts, energy, local), axis=2)


def contests(s, train, kind, limit=5):
    idx = s.row[train, :18]
    keep = (idx >= 0) & (np.arange(18)[None, :] % 9 < limit)
    target = np.zeros_like(keep)
    target[keep] = useful(s, idx[keep])
    if kind == "first":
        a, j = np.nonzero((target != target[:, 0:1]) & keep)
        i = np.zeros_like(j)
    elif kind == "pairs":
        pairs = (
            (target[:, :, None] != target[:, None, :])
            & keep[:, :, None]
            & keep[:, None, :]
        )
        a, i, j = np.nonzero(pairs & np.triu(np.ones((18, 18), bool), 1))
    else:
        raise ValueError(kind)
    # Weight close contenders more than long shots. Distribute each case's
    # total influence over all of its useful comparisons.
    w = 1.0 / np.sqrt(1 + i % 9 + j % 9)
    weight = w / np.bincount(a, weights=w)[a] * np.sqrt(s.weight[train[a]])
    return train[a], i, j, target[a, j].astype(float), weight / weight.sum()


def fit(x, pairs, ridge):
    a, i, j, y, w = pairs
    diff = (x[a, j] - x[a, i]).astype(float)
    scale = np.maximum(np.sqrt(w @ (diff**2)), 1.0e-3)
    beta = choose.logistic(diff / scale, y, w, np.full(diff.shape[1], ridge))
    return beta / scale


def scores(s, x, kind, reg):
    foldfits = {}
    z = np.full((len(s.check), 19), np.nan)
    for k in range(1, 6):
        fitrows, check = s.split(k)
        beta = fit(x, contests(s, fitrows, kind), reg)
        foldfits[str(k)] = beta.tolist()
        z[s.case[check]] = x[check] @ beta
    require(np.isfinite(z).all(), "Invalid pose preference")
    return np.where(s.row[s.check] >= 0, z, -np.inf), foldfits


def take(z, prefix, values):
    # Compare two lists alone and then all three engines. Favour the incumbent
    # on exact ties and report both the unpenalized and cautious selection.
    for name, v, base, bias in (
        ("two", z[:, :18], 0, 0.0),
        ("three", z, 18, 0.0),
        ("reserve", z, 18, 1.0),
        ("strict", z, 18, 2.0),
    ):
        best = np.argmax(v, axis=1)
        at = np.arange(len(v))
        values[prefix + "." + name] = np.where(
            v[at, best] > v[:, base] + bias, best, base
        ).tolist()


def run(kit, jade, root, cache, folder, out):
    with Training(kit) as t:
        s = read(t, cache)
        features = measured(s, folder)
        records, assignment = matched(t, s, jade, root)
        energy = recalculate(s, features["empirical"], records, assignment)
        choices = {}
        models = {}
        for name, design in predictors(s, features, energy):
            for kind, reg in (("first", 0.10), ("pairs", 0.10), ("first", 0.025)):
                if kind == "pairs" and design.shape[2] > 150:
                    continue
                key = f"{name}.{kind}.{reg}"
                z, foldfits = scores(s, design, kind, reg)
                take(z, key, choices)
                # Count all values per branch even though the field is shared.
                models[key] = dict(
                    two=1594 + design.shape[2],
                    three=2593 + design.shape[2],
                    folds=foldfits,
                )
                print(
                    key,
                    design.shape[2],
                    "variables,",
                    sum(i != 18 for i in choices[key + ".reserve"]),
                    "switches at a unit margin",
                    flush=True,
                )
        write(
            out,
            dict(
                cache=digest(s.certificate),
                source=sha(__file__),
                features=sha(folder / "measure.json"),
                models=models,
                choices=choices,
                predictions=digest(choices),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "jade", "root", "cache", "folder", "out"):
        p.add_argument(field, type=Path)
    run(**vars(p.parse_args()))
