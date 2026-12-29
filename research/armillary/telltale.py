"""Telltale. Estimate the value of replacing a pose with one of two lists.

Use only six-search Truss and two-search Jade. A change is helpful when
the original placement fails and a challenger succeeds. A change can also
lose a correct answer. Learn the probability that a pair differs in success
and, among disagreements, the probability the challenger wins. Their product
gives a signed expected gain with no reward for switching between two misses.
"""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit
from research.tributary.kit import Training, digest
from . import mariner, polaris, sundial
from .samples import require


BASE = 999 + 679
SOURCES = (0, 18)
CONTEXT = [0, 2, 3, 5, 6, 8, 9, 11, 12, 23, 24, 27, 28, 29, 33, 34, 65, 67]


def support(g, common, pairs):
    """One vote from each list on each proposal, with no resampling bonus."""
    valid = g >= 0
    responses = []
    for start in SOURCES:
        q = slice(start, start + 9)
        gap = common[np.maximum(g[:, q], 0), 0]
        relative = np.where(valid[:, q], np.minimum(gap - gap[:, :1], 0.0), -np.inf)
        fields = []
        for j, b in ((0, 0.85), (0, 1.85), (1, 1.25), (2, 0.25), (3, 0.25), (4, 0.32)):
            term = pairs[:, :, q, j]
            logp = -0.5 * term / b**2 if j < 2 else (term - 1.0) / b
            high = (logp + relative[:, None, :]).max(2)
            fields.extend((np.exp(logp[:, :, 0]), np.maximum(high, -5), np.exp(high)))
        responses.append(np.stack(fields, axis=2))
    selected = valid & np.isin(np.arange(g.shape[1]) // 9, (0, 2))[None, :]
    return np.column_stack([r[selected] for r in responses])


def inputs(s, pairs, desc):
    """No energy or distance to a proposal from a third source can enter."""
    grid = s.grid
    idx, col = np.nonzero((grid >= 0) & (np.arange(grid.shape[1]) // 9 != 1))
    active = grid[idx, col]
    head = grid[idx, 9 * (col // 9)]
    x = s.x[active, :13]
    own = x - s.x[head, :13]
    energy = s.x[np.ix_(active, [13, 39])]
    basic = np.column_stack(
        (
            col == 0,
            col == 18,
            col >= 18,
            np.log1p(col % 9),
            x[:, 0],
            x[:, 1],
            x[:, 3:8],
            x[:, 8] - x[:, 2],
            x[:, 9:],
            own[:, [0, 2, 8]],
            energy,
        )
    )
    votes = []
    for j in range(0, len(grid), 600):
        votes.append(support(grid[j : j + 600], s.x, pairs[j : j + 600]))
    signal = np.vstack(votes)
    require(signal.shape == (len(x), 36), "Bad paired votes")
    chemistry = s.x[np.ix_(active, np.r_[14:26, 40:52])]
    # Empirical potential evaluated in both score bases. The actual contact
    # profile is independent of the provenance of the pose.
    core = np.column_stack((basic, signal, chemistry))
    fields = dict(score=basic, support=core[:, : basic.shape[1] + 36], chemistry=core)
    factors = desc[s.case[idx]][:, CONTEXT]
    interaction = np.column_stack(
        (
            x[:, 0],
            x[:, 3],
            x[:, 8] - x[:, 2],
            signal[:, [2, 20]],
            signal[:, [11, 29]],
            energy,
        )
    )
    data = (interaction[:, :, None] * factors[:, None, :]).reshape(len(x), -1)
    fields["context"] = np.column_stack((core, data))
    fields["sites"] = np.column_stack(
        (core, s.x[active, 52:132], s.x[active, 132 + 693 : 132 + 693 + 208])
    )
    fields["radial"] = np.column_stack((core, s.x[active, -1404:]))
    # The index is local to the two selected lists.
    mapping = np.full(len(s.y), -1, dtype=int)
    mapping[active] = np.arange(len(active))
    return {k: v.astype("f", copy=False) for k, v in fields.items()}, mapping


@dataclass
class Pairs:
    ref: np.ndarray
    challenger: np.ndarray
    left: np.ndarray
    right: np.ndarray
    context: np.ndarray
    rows: np.ndarray
    slots: np.ndarray
    mass: np.ndarray


def match(s, geometry, mapping, basic, desc, rows, *, training):
    """No published winner appears as an input to fitting."""
    g = s.grid[rows]
    if training:
        require(
            not s.held[rows].any() and np.all(s.choice[rows] == -1),
            "Original decision in fit",
        )
        anchors = np.broadcast_to(np.arange(3), (len(rows), 3))
    else:
        require(
            s.held[rows].all()
            and np.all(s.choice[rows] >= 0)
            and np.all(s.choice[rows] < 5),
            "Missing comparator",
        )
        anchors = s.choice[rows, None]
    choices = np.r_[0:9, 18:27]
    keep = (
        (g[np.arange(len(g))[:, None], anchors] >= 0)[:, :, None]
        & (g[:, choices] >= 0)[:, None, :]
        & (anchors[:, :, None] != choices[None, None, :])
    )
    i, j, lane = np.nonzero(keep)
    a, b = anchors[i, j], choices[lane]
    left, right = g[i, a], g[i, b]
    ref, alt = mapping[left], mapping[right]
    require((ref >= 0).all() and (alt >= 0).all(), "Invalid comparison mapping")
    where = rows[i]
    q = geometry[where, a, b]
    rms = np.sqrt(np.maximum(q[:, :2], 0.0))
    u = basic[ref]
    v = basic[alt]
    # Symmetric evidence that these two poses could have different outcomes.
    features = np.column_stack(
        (
            np.ones(len(i)),
            rms,
            np.exp(-q[:, 0, None] / np.array([0.35, 2.0, 6.0, 18.0])),
            np.exp(-q[:, 1, None] / np.array([0.50, 5.0])),
            q[:, 2:],
            np.abs(u - v),
            np.maximum(u, v),
            desc[s.case[where]][:, CONTEXT],
        )
    )
    dis = 1.0 / (1.0 + a) ** 1.5 / np.sqrt(1.0 + (b % 9))
    # Include ties when learning the probability of a consequential decision.
    wt = dis / np.bincount(i, dis)[i] * np.sqrt(s.weight[where])
    return Pairs(ref, alt, left, right, features, where, b, wt / wt.sum())


def logistic(x, y, w, penalty, intercept=False):
    """Regularized logistic probability, with training-only normalization."""
    require(
        x.ndim == 2
        and len(y) == len(w) == len(x)
        and min(w) > 0
        and np.isin(y, [0, 1]).all()
        and np.isfinite(x).all(),
        "Invalid comparisons",
    )
    x = x.astype(float)
    w = w / w.sum()
    rms = np.sqrt(np.maximum(0.0001, w @ (x * x)))
    x /= rms
    rates = np.full(len(rms), penalty)
    if intercept:
        rates[0] = 0.00001
    else:
        rates[:5] *= 0.18
    metric = (x.T * w) @ x * 0.2 + np.diag(rates)
    u = solve_triangular(np.linalg.cholesky(metric).T, np.eye(len(rates)))

    def evaluate(v):
        b = u @ v
        z = x @ b
        return w @ (np.logaddexp(0, z) - y * z) + 0.5 * (b * rates) @ b, u.T @ (
            x.T @ (w * (expit(z) - y)) + rates * b
        )

    r = minimize(
        evaluate,
        np.zeros(len(rms)),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=140, gtol=1e-7, ftol=2e-10),
    )
    require(r.success and np.isfinite(r.x).all(), "Unstable pair probabilities")
    return u @ r.x / rms


def net(flip, win):
    """Expected valid hits gained, in units of one correct answer per case."""
    return flip * (2 * win - 1)


def trials():
    for mode in ("score", "support", "chemistry", "context", "sites", "radial"):
        yield mode, 0.085
    for mode in ("chemistry", "context", "sites"):
        yield mode, 0.32


def run(kit, base, cache, out, joint=False):
    start = monotonic()
    with Training(kit) as t:
        require(cache.resolve() == (base / "polaris").resolve(), "Wrong table")
        s, pairs, _, _ = polaris.study(t, base, joint=joint)
        desc, stamp = mariner.read(t, base / "mariner.json")
        d, mapping = inputs(s, pairs, desc)
        cases = len(t.ids)
        original = s.choice[s.check]
        options = list(trials())
        vectors = {k: {} for k in options}
        margins = {k: np.full((cases, 27), -np.inf) for k in options}
        conditional = {k: v.copy() for k, v in margins.items()}
        for k in range(1, 6):
            a, b = s.split(k)
            fit = match(s, pairs, mapping, d["score"], desc, a, training=True)
            held = match(s, pairs, mapping, d["score"], desc, b, training=False)
            y0, y1 = s.y[fit.left], s.y[fit.right]
            require(
                min(y0) >= 0 and min(y1) >= 0 and np.all(s.y[held.right] == -1),
                "Label crossed a fold",
            )
            switch = y0 != y1
            event = logistic(fit.context, switch.astype(float), fit.mass, 0.008, True)
            flip = expit(held.context @ event)
            row = s.case[held.rows]
            for label, reg in options:
                v = d[label]
                beta = logistic(
                    v[fit.challenger[switch]] - v[fit.ref[switch]],
                    y1[switch].astype(float),
                    fit.mass[switch],
                    reg,
                )
                z = (v[held.challenger] - v[held.ref]) @ beta
                win = expit(z)
                conditional[label, reg][row, held.slots] = 2 * win - 1
                margins[label, reg][row, held.slots] = net(flip, win)
                vectors[label, reg][str(k)] = dict(
                    event=event.tolist(), ranking=beta.tolist()
                )
                print(
                    k,
                    label,
                    reg,
                    int(switch.sum()),
                    round(monotonic() - start, 1),
                    flush=True,
                )
        models = {}
        picks = {}
        for label, reg in options:
            key = f"{label}.{reg:g}"
            record = vectors[label, reg]
            size = len(record["1"]["ranking"])
            ne = len(record["1"]["event"])
            require(BASE + size + ne <= 4096, "Exceeded the budget")
            for tag, z, limit in (
                ("direct", conditional[label, reg], 0.0),
                ("any", margins[label, reg], 0.0),
                ("ten", margins[label, reg], 0.1),
                ("quarter", margins[label, reg], 0.25),
            ):
                name = key + "." + tag
                best = z.argmax(1)
                keep = z[np.arange(cases), best] <= limit
                picks[name] = np.where(keep, original, best)
                models[name] = dict(
                    count=BASE + size + (ne if tag != "direct" else 0),
                    descriptors=stamp,
                    threshold=limit,
                    estimate=digest(record),
                    key=key,
                )
                if tag == "any":
                    models[name]["folds"] = record
        sundial.save(out, s, __file__, models, picks)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "cache", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--joint", action="store_true")
    run(**vars(p.parse_args()))
