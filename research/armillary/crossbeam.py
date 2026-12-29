"""Crossbeam. Select an individual pose using evidence from both search lists."""

import argparse
from pathlib import Path

import numpy as np

from research.tributary.kit import Training, digest, sha, write
from research.keystone import choose
from .samples import read, require, COMMON
from .pilot import useful
from .astrolabe import read_matrix


def base_features(x):
    """Return the raw score terms with a separate offset per first choice."""
    a, j = np.split(x, 2, axis=1)
    owner = np.tile(np.arange(18)[None], (len(x), 1))
    # Include the relative score on its own engine. The absolute values have
    # different scales. Pose count cannot be read from a neighboring query.
    order = owner % 9
    flags = np.stack(
        (owner != 0, owner >= 9, owner == 9, np.log1p(order)), axis=2
    ).astype("f")
    scores = x[:, :, [0, 2, 3, 8]]
    relative = np.concatenate((a - a[:, 0:1, :], j - j[:, 0:1, :]), 1)[:, :, [0, 2, 8]]
    return np.concatenate(
        (flags, x, relative, scores * (owner >= 9)[:, :, None]), axis=2
    )


def votes(x, valid, d, pool="max"):
    """Pose proximity to each branch. A max vote is invariant to duplicates."""
    row = np.arange(x.shape[1])
    vals = []
    for src in (0, 9):
        reg = slice(src, src + 9)
        h = x[:, reg, 0].astype(float)
        w = np.where(valid[:, reg], h, -np.inf)
        score = w - w.max(axis=1, keepdims=True)
        other = row[None, :, None] != row[reg][None, None, :]
        for k, width in ((0, 1.0), (0, 2.25), (1, 1.25)):
            disp = d[:, k, :18, reg].astype(float)
            kern = -0.5 * disp / width**2
            for power in (0.0, 1.0):
                u = np.where(
                    other & valid[:, None, reg],
                    kern + (score[:, None, :] if power else 0.0),
                    -np.inf,
                )
                if pool == "max":
                    nearest = u.max(axis=2)
                elif pool == "sum":
                    nearest = np.log(1.0e-30 + np.exp(u).sum(axis=2))
                else:
                    raise ValueError("Unknown pooling rule")
                vals.extend([np.exp(nearest), np.maximum(-6, nearest)])
            vals.append(np.exp(kern[:, :, 0]))
    v = np.stack(vals, axis=2).astype("f")
    # Branch-specific columns are useful when one search is consistently
    # stronger. The symmetric columns can be learned with fewer observations.
    size = v.shape[-1] // 2
    first, second = v[:, :, :size], v[:, :, size:]
    opposite = np.where((row < 9)[None, :, None], second, first)
    return np.concatenate((v, opposite), axis=2)


def design(s, d):
    valid = s.row[:, :18] >= 0
    idx = np.where(valid, s.row[:, :18], 0)
    x = np.where(valid[:, :, None], s.common[idx], 0.0)
    require(np.isfinite(x).all(), "Bad features")
    yield "scores", base_features(x)
    for mode in ("max", "sum"):
        yield mode, np.concatenate((base_features(x), votes(x, valid, d, mode)), axis=2)


def fit(s, blocks, x, limit=5, form="first", ridge=0.10, balance=0.5):
    """Fit one conditional margin per query. Label-free design, fit labels only."""
    idx = s.row[blocks, :18]
    valid = (idx >= 0) & (np.arange(18)[None, :] % 9 < limit)
    if form == "two":
        valid[:, np.arange(18) % 9 != 0] = False
    target = np.zeros_like(valid)
    target[valid] = useful(s, idx[valid])
    if form in ("first", "two"):
        a, b = np.nonzero((target != target[:, 0:1]) & valid)
        pair = x[blocks[a], b] - x[blocks[a], 0]
        weights = s.weight[blocks[a]] ** balance / np.maximum(1, b % 9 + (b >= 9))
        y = target[a, b].astype(float)
    elif form == "pairs":
        a, i, j = np.nonzero(
            (target[:, :, None] != target[:, None, :])
            & valid[:, :, None]
            & valid[:, None, :]
            & np.triu(np.ones((18, 18), bool), 1)
        )
        pair = x[blocks[a], j] - x[blocks[a], i]
        weights = s.weight[blocks[a]] ** balance / np.maximum(1, np.bincount(a)[a])
        y = target[a, j].astype(float)
    else:
        raise ValueError(form)
    pair = pair.astype(float)
    weights /= weights.sum()
    scale = np.maximum(np.sqrt(weights @ (pair * pair)), 0.001)
    punish = ridge * np.ones(pair.shape[1])
    punish[:3] *= 0.2
    punish[4 + COMMON.index(choose.SUPPORT)] *= 0.10
    beta = choose.logistic(pair / scale, y, weights, punish)
    return beta / scale


def run(kit, cache, geometry, out):
    with Training(kit) as t:
        s = read(t, cache)
        d = read_matrix(s, geometry)
        proposals = {}
        records = {}
        for key, x in design(s, d):
            require(np.isfinite(x).all(), "Bad features")
            for form, limit, lam in (
                ("two", 1, 0.10),
                ("first", 5, 0.10),
                ("pairs", 5, 0.10),
                ("first", 9, 0.10),
                ("first", 5, 0.025),
            ):
                if key == "sum" and (form != "first" or lam != 0.1 or limit != 5):
                    continue
                name = f"{key}.{form}{limit}.{lam}"
                fits = {}
                margin = np.full((len(s.check), 18), -np.inf)
                for k in range(1, 6):
                    train, check = s.split(k)
                    coef = fit(s, train, x, limit=limit, form=form, ridge=lam)
                    fits[str(k)] = coef.tolist()
                    hold = s.row[check, :18]
                    z = x[check].astype(float) @ coef
                    good = (hold >= 0) & (np.arange(18)[None, :] % 9 < limit)
                    margin[s.case[check]] = np.where(good, z - z[:, 0:1], -np.inf)
                require(
                    np.all(margin[:, 0] == 0) and not np.isnan(margin).any(),
                    "No check output",
                )
                vote = margin.argmax(axis=1)
                # Two transfers. First keep Truss whenever the fit chose the
                # three-search incumbent. Second permit changes only in cases
                # where Truss and that incumbent agree within a fixed 1.25 A.
                for prefix, answer in (
                    ("pair", vote),
                    ("transfer", np.where(vote == 0, 18, vote)),
                    (
                        "agree",
                        np.where(
                            (vote != 0) & (d[s.check, 0, 0, 18] <= 1.25**2), vote, 18
                        ),
                    ),
                ):
                    proposals[f"{prefix}.{name}"] = answer.tolist()
                n = 679 + 915 + len(coef)
                records[name] = dict(
                    key=key,
                    form=form,
                    limit=limit,
                    ridge=lam,
                    coefficients=fits,
                    pair_budget=n,
                    transfer_budget=n + 999,
                )
                print(
                    name,
                    len(coef),
                    "routing coefficients",
                    int((vote != 0).sum()),
                    "away from first",
                    flush=True,
                )
        write(
            out,
            dict(
                cache=digest(s.certificate),
                source=sha(__file__),
                geometry=sha(geometry / "header.json"),
                models=records,
                choices=proposals,
                predictions=digest(proposals),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "cache", "geometry", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
