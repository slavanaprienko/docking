"""Combine ranked shortlists in the same receptor frame."""

import numpy as np


def merge(
    poses,
    broad,
    grid,
    *extra,
    logits=None,
    coverage=True,
    return_gains=False,
    partial_weight=0.0,
):
    """Return unique search IDs in alternating or greedy coverage order.

    Each list contributes equal mass, halving every three ranks. Credit a
    representative for nearby alternatives only to the extent that earlier
    choices have not already represented them. Distances use the input atom
    ordering and receptor frame. Optional aligned neural logits tilt the
    rank prior with a softmax at temperature two. Partial weight interpolates
    from whole-pose agreement to the mean agreement of individual atoms.
    These kernels provide heuristic weights.
    """
    if not 0 <= partial_weight <= 1 or (partial_weight and not coverage):
        raise ValueError("Partial agreement requires coverage and weight in [0, 1]")
    poses = np.asarray(poses)
    arms = [np.asarray(a) for a in (broad, grid, *extra)]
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
        raise ValueError("Expected nonempty lists of unique pose IDs")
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
    atom_d2 = np.square(xyz[:, None] - xyz[None, :]).sum(-1)
    affinity = np.exp(-atom_d2.mean(-1) / 2)
    if partial_weight:
        local = np.exp(-atom_d2 / 2).mean(-1)
        affinity += partial_weight * (local - affinity)
    mass = np.array(list(weights.values()))
    if logits is not None:
        scores = np.asarray(logits, dtype=float)
        if scores.shape != (len(poses),) or not np.isfinite(scores[ids]).all():
            raise ValueError("Expected one finite score per selected pose")
        mass *= np.exp(0.5 * (scores[ids] - scores[ids].max()))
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


def consensus(encoded, ccd, ranker, *slates, weights=None, contrast=None):
    """Rank independent slates in a shared heavy-atom order and receptor frame.

    Return indices into the concatenation, and marginal gains. Provide the
    already repaired coordinates. Repeated poses provide independent votes.
    """
    from .ranking import features

    if len(slates) < 2 or any(np.ndim(a) != 3 or not len(a) for a in slates):
        raise ValueError("Need at least two nonempty slates")
    xyz = np.concatenate(slates)
    row = features(encoded, ccd, xyz)
    logits = ranker.scores(row, prior=0)
    if contrast is not None:
        from .contrast import describe, blend

        logits = blend(contrast.predict(describe(row), num_threads=1), logits)
    if weights is not None:
        from .shells import evaluate

        logits = logits + evaluate(encoded, xyz, weights)
    groups = np.split(np.arange(len(xyz)), np.cumsum(list(map(len, slates)))[:-1])
    return merge(xyz, *groups, logits=logits, return_gains=True)
