"""Pose-level evidence for a pairwise decision tree ranker."""

import numpy as np


def describe(row):
    """Summarize advantages of each ligand atom over its other placements."""
    x = np.asarray(row["scalar"], np.float32) / 127
    coords = np.asarray(row["pos"], np.float32)
    if (
        x.ndim != 3
        or x.shape[-1] != 222
        or coords.shape != (*x.shape[:2], 3)
        or min(x.shape[:2]) < 1
        or not np.isfinite(x).all()
        or not np.isfinite(coords).all()
    ):
        raise ValueError("Expected finite poses and 222 channels per atom")
    # Relative support for matching substructures, independent of global pose rank.
    delta = coords[:, None] - coords[None]
    d2 = np.einsum("ijac,ijac->ija", delta, delta)
    supports = []
    for scale in (1.0, 3.0):
        supports.append((np.exp(-0.5 * d2 / scale**2).sum(1) - 1) / max(len(x) - 1, 1))
    centered = x - x.mean(0)
    consensus = supports[0] - supports[0].mean(0)
    local = consensus[..., None] * centered
    # A high mean can hide a strongly unfavorable placement of a single atom.
    blocks = [centered.mean(1), centered.max(1), centered.min(1), local.mean(1)]
    for v in supports:
        blocks.extend(
            [fn(v, axis=1, keepdims=True) for fn in (np.mean, np.std, np.min, np.max)]
        )
    return np.concatenate(blocks, axis=1)


def blend(tree, network):
    """Equal-weight combination on the scale of the neural scores."""
    a, b = np.asarray(tree, float), np.asarray(network, float)
    if (
        a.shape != b.shape
        or a.ndim < 1
        or not a.shape[-1]
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Incompatible ranker scores")
    ratio = b.std(-1, keepdims=True) / np.maximum(a.std(-1, keepdims=True), 1e-6)
    return 0.5 * (
        b + b.mean(-1, keepdims=True) + (a - a.mean(-1, keepdims=True)) * ratio
    )
