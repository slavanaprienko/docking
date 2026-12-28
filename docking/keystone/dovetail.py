"""Dovetail. Compare distinct orientations after applying the motion field.

The additive model scores just one molecule in one site. No training data or
other prediction record is used. A switch away from the first orientation
requires a positive fitted margin.
"""

import numpy as np
from docking.rapids import ford, cairn, wick
from . import sites, skin

SIMPLE = (
    "vote.log_weight.2.5.1.05",
    "vote.log_weight.0.1.05",
    "vote.score",
    "vote.relative",
    "vote.log_weight.2.5.0.75",
    "vote.log_weight.2.5.1.7",
    "vote.rank",
    "move.strain",
    "move.rescored_total",
    "move.repel.max",
    "move.gap",
    "move.residual.rms",
    "move.total.rms",
)


def regions(modes, limit=9, cutoff=2.25):
    support = modes.expected(1.05, 2.5)
    chosen = []
    for k in np.argsort(-support, kind="stable"):
        if not chosen or np.all(modes.d2[k, chosen] >= cutoff**2):
            chosen.append(int(k))
            if len(chosen) == limit:
                break
    return np.array(chosen)


def rms(d):
    return np.sqrt(np.mean(np.sum(d * d, axis=-1), axis=-1))


def placements(system, field, guard, modes, index, force):
    avg = np.stack([modes.mean(system, j, 1.25, 2.0) for j in index])
    moved = np.stack([field.step(x, force, 1.0) for x in avg])
    safe = np.stack([guard.retract(x, 0.80) for x in moved])
    fixed = np.stack([wick.ease(system, x, guard) for x in safe])
    return avg, moved, safe, fixed


def table(system, pocket, field, guard, xyz, design, rank, force, limit=9):
    if design.shape[1] != len(rank) or len(rank) not in (373, 609):
        raise ValueError("Unexpected energy")
    scores = design @ rank
    modes = ford.Modes.select(system, xyz, scores)
    index = regions(modes, limit)
    ids = modes.indices[index]
    original = design[ids]
    avg, moved, safe, fixed = placements(system, field, guard, modes, index, force)
    polar, xp = sites.measure(system, fixed)
    surface, xs = skin.measure(system, fixed)
    measured, _ = pocket.measurements(
        fixed, np.zeros((len(fixed), 2)), np.zeros((len(fixed), len(system.hinges)))
    )
    after = cairn.reduce_pairs(measured.astype("f"))
    if len(rank) > 373:
        after = np.column_stack([after, xp, xs])
    keep = [
        j for j in range(len(rank)) if j not in (0, 1, 2, 69) and not 244 <= j < 265
    ]
    after_score = scores[ids] + (after - original)[:, keep] @ rank[keep]
    repeat = np.stack([field.step(x, force, 1.0) for x in fixed])

    def support(conf, radius):
        a = np.exp(-0.5 * modes.d2[index] / radius**2) * modes.weights(conf)
        return np.log(np.maximum(a.sum(1), 1.0e-14))

    base = np.column_stack(
        [
            support(2.5, 1.05),
            support(0.0, 1.05),
            scores[ids],
            modes.preference[index],
            support(2.5, 0.75),
            support(2.5, 1.7),
            np.log1p(index),
            original[:, 2],
            after_score,
            np.linalg.norm(safe - moved, axis=2).max(1),
            [guard.gap(x) for x in fixed],
            rms(repeat - fixed),
            rms(fixed - xyz[ids]),
        ]
    )
    x = np.column_stack([base, xp, xs]).astype("f")
    if not np.isfinite(x).all():
        raise ValueError("Bad mode score")
    return fixed, x, [*SIMPLE, *polar, *surface], ids, avg


def margin(x, terms, selector):
    if set(selector) != {"switch", *terms} or len(terms) != x.shape[1]:
        raise ValueError("Unexpected selector")
    v = np.array([selector[n] for n in terms])
    delta = x.astype(float) - x[0].astype(float)
    y = delta @ v
    y[1:] += selector["switch"]
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite margins")
    return y
