"""Rondo. Aggregate support for the same orientation across separate searches.

A large family of similar placements can come from one starting shape. These
policies let each search vote on a common shortlist or omit one search at
a time. All coordinates come from one docking input.
"""

import numpy as np
from docking.rapids import ford

STYLES = ("common", "equal", "tempered", "leave", "robust", "compact", "tolerant")


def support(d2, weight, group):
    ids = np.unique(group)
    if (
        d2.shape != (len(group), len(group))
        or weight.shape != (len(group),)
        or np.any(weight <= 0)
        or not np.isfinite(weight).all()
        or not np.isfinite(d2).all()
        or np.min(d2) < 0.0
        or len(ids) < 2
    ):
        raise ValueError("Incomplete shape support")
    mask = group[:, None] == ids[None, :]
    mass = mask * weight[:, None]
    total = mass.sum(0)
    byarm = mass / total
    kernel = np.exp(-0.5 * d2 / 1.05**2)
    votes = kernel @ byarm
    odds = total / total.sum()
    root = np.sqrt(odds)
    root /= root.sum()
    omit = np.maximum(0.0, (votes @ odds)[:, None] - votes * odds)
    complement = odds.sum() - odds
    leave = (omit / np.maximum(1.0e-15, complement)).min(axis=1)
    return {
        "common": votes @ odds,
        "equal": votes.mean(1),
        "tempered": votes @ root,
        "leave": 0.5 * (votes @ odds + leave),
        "robust": np.log(votes + 0.045) @ root,
        "compact": np.exp(-0.5 * d2 / 0.72**2) @ (byarm @ root),
        "tolerant": np.exp(-0.5 * d2 / 1.55**2) @ (byarm @ root),
    }


def regions(s, xyz, z, origin):
    if (
        xyz.shape != (len(z), len(s.ligand), 3)
        or not len(z)
        or origin.shape != z.shape
        or not np.isfinite(z).all()
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Malformed search pools")
    take = []
    for k in np.unique(origin):
        idx = np.flatnonzero(origin == k)
        take.extend(idx[np.argsort(-z[idx], kind="stable")[:24]])
    use = np.asarray(take)
    subset = xyz[use]
    modes = ford.Modes(
        subset,
        use,
        (z[use] - z.max()) / max(0.05, np.std(z)),
        ford.pair_distances(subset, s.symmetry),
    )
    v = support(modes.d2, modes.weights(2.5), origin[use])
    return modes, {k: int(v[k].argmax()) for k in STYLES}
