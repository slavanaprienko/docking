"""Combine two competing shortlists from one energy-ordered search."""

import numpy as np


def merge(poses, broad, grid, *, coverage=True, return_gains=False):
    """Return unique search IDs in alternating or greedy coverage order.

    Each list contributes equal mass, halving every three ranks. Credit a
    representative for nearby alternatives only to the extent that earlier
    choices have not already represented them. Distances use the input atom
    ordering and receptor frame. The kernel is a heuristic, not a probability.
    """
    poses = np.asarray(poses)
    arms = [np.asarray(a) for a in (broad, grid)]
    if (
        poses.ndim != 3
        or poses.shape[1] < 1
        or poses.shape[2] != 3
        or any(
            a.ndim != 1
            or a.dtype.kind not in "iu"
            or not len(a)
            or a.max() >= len(poses)
            or len(np.unique(a)) != len(a)
            or a.min() < 0
            for a in arms
        )
    ):
        raise ValueError("Expected two nonempty lists of unique pose IDs")
    weights = {}
    for rank in range(max(map(len, arms))):
        for arm in arms:
            if rank < len(arm):
                idx = int(arm[rank])
                weights[idx] = weights.get(idx, 0.0) + 2 ** (-rank / 3) / sum(
                    2 ** (-j / 3) for j in range(len(arm))
                )
    ids = np.array(list(weights))
    xyz = poses[ids].astype(float)
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite poses")
    if not coverage:
        if return_gains:
            raise ValueError("No coverage gains for alternation")
        return ids
    d2 = np.square(xyz[:, None] - xyz[None, :]).sum(-1).mean(-1)
    affinity = np.exp(-d2 / 2)
    mass = np.array(list(weights.values()))
    represented = np.zeros(len(ids))
    order = []
    gains = []
    for _ in ids:
        gain = np.maximum(affinity - represented, 0) @ mass
        gain[order] = -np.inf
        i = int(gain.argmax())
        order.append(i)
        gains.append(gain[i] / mass.sum())
        represented = np.maximum(represented, affinity[i])
    return (ids[order], np.array(gains)) if return_gains else ids[order]
