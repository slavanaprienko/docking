"""Gimbal. Fit a small non-neural decision rule to candidates from different scores."""

from pathlib import Path
import argparse
import numpy as np
from research.tributary.kit import Training, load, digest
from . import _gimbal, bezel, pilot, sextant, sundial
from .samples import require


def apply(x, tree, depth):
    require(
        len(tree) == depth * 2 + (1 << depth) and np.isfinite(tree).all(), "Bad tree"
    )
    ids = np.zeros(len(x), int)
    for k, v in tree[: 2 * depth].reshape(-1, 2):
        require(int(k) == k and 0 <= k < x.shape[1], "Bad tree column")
        ids = ids * 2 + (x[:, int(k)] > v)
    return tree[2 * depth + ids]


def data(s, desc, probe, rows, n, kind):
    table = s.grid[rows, :n]
    i, j = np.nonzero(table >= 0)
    ids = table[i, j]
    ref = table[i, 0]
    query = desc[s.case[rows[i]]]
    own = s.x[ids, :13]
    margin = own - s.x[ref, :13]
    rank = np.column_stack((j % 9, j >= 9, j >= 13))
    base = np.column_stack((rank, own, margin))
    if kind == "score":
        return base, i, j, ids
    site = np.arange(sextant.SITES).reshape(8, -1)[:, [1, 3, 4]].ravel()
    features = [base, query, probe[np.ix_(ids, site)] - probe[np.ix_(ref, site)]]
    if n > 9:
        z = (
            bezel.SCORES
            + np.arange(3 * bezel.COMPONENTS).reshape(3, -1)[:, [1, 3, -3, -1]].ravel()
        )
        features.extend(
            (s.x[np.ix_(ids, z)] - s.x[np.ix_(ref, z)], probe[ids, sextant.SITES :: 4])
        )
    return np.column_stack(features), i, j, ids


def train(s, desc, probe, fold, n, kind, depth, steps):
    a, b = s.split(fold)
    x, i, j, raw = data(s, desc, probe, a, n, kind)
    y = s.y[raw]
    require(np.isin(y, [0, 1]).all(), "Missing fitting supervision")
    pos = np.bincount(i, y)[i]
    w = (0.35 + 0.65 * (pos > 0)) * np.sqrt(s.weight[a[i]])
    popularity = np.array([*range(9), *range(4), *range(4)])
    w1 = 1.0 / np.sqrt(1 + popularity[j])
    w *= w1 / np.bincount(i, w1)[i]
    w *= len(a) / w.sum()
    trees = _gimbal.forest(x, y, w, depth, steps, 0.14, 1.6)
    require(np.isfinite(trees).all(), "Failed tree fit")
    xx, r, c, _ = data(s, desc, probe, b, n, kind)
    out = np.full((len(b), n), -np.inf)
    out[r, c] = 0.0
    for j, tree in enumerate(trees, 1):
        out[r, c] += apply(xx, tree, depth)
        if j == steps // 2 or j == steps:
            yield j, trees[:j], s.case[b], out.copy()


def run(kit, base, cache, out, legacy):
    with Training(kit) as t:
        s = sundial.read(t, cache)
        inputs = pilot.project(t, legacy)
        extra = sextant.read(s, base / "sextant")
        stamp = digest(load(base / "sextant/index.json"))
        picks = {}
        models = {}
        control = s.choice[s.check]
        idx = np.arange(len(t.ids))
        for n, kind, depth in (
            (5, "score", 2),
            (5, "site", 2),
            (9, "site", 3),
            (17, "site", 2),
            (17, "site", 3),
        ):
            m = 96
            trees = {step: {} for step in (m // 2, m)}
            v = {step: np.full((len(t.ids), n), np.nan) for step in trees}
            for k in range(1, 6):
                for step, weights, where, z in train(
                    s, inputs, extra, k, n, kind, depth, m
                ):
                    v[step][where] = z
                    trees[step][str(k)] = weights.tolist()
            for h, z in v.items():
                label = f"{n}.{kind}.{depth}.{h}"
                cost = 306 + 609 * (3 if n > 9 else 1) + h * (2 * depth + (1 << depth))
                require(
                    cost + 84 <= 4096 and not np.isnan(z).any(),
                    "Bad tree budget or list",
                )
                alt = z.argmax(1)
                picks[label] = alt
                models[label] = dict(count=cost, trees=trees[h], probe=stamp)
                print(label, cost, int(sum(alt != control)), flush=True)
                for threshold in (0.45, 1.0):
                    key = f"{label}.hold{threshold:g}"
                    update = z[idx, alt] > z[idx, control] + threshold
                    picks[key] = np.where(update, alt, control)
                    models[key] = dict(count=cost + 84, margin=threshold, base=label)
        sundial.save(out, s, __file__, models, picks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "base", "cache", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--legacy", type=Path, required=True)
    run(**vars(p.parse_args()))
