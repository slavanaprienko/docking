"""Fresco. A local energy fitted to the position of each ligand atom.

At prediction, each atom is described relative to the same atom in other
placements of this molecule. Only the query, receptor and box are needed.
"""

import numpy as np
from docking.rapids import _grotto

# hydrocarbon, aromatic, polar carbon, nitrogen, oxygen, remaining elements
CLASS = np.array([0, 1, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 3, 5])
WIDTH = 104
CLASSES = 6


def measure(s, xyz):
    raw = _grotto.atom_channels(s.box, s.protein, s.ligand, s.edges, xyz)
    if raw.shape != (len(xyz), len(s.ligand), WIDTH) or not np.isfinite(raw).all():
        raise ValueError("Unexpected per-atom contacts")
    return raw.astype("f"), CLASS[s.ligand[:, 3].astype(int)]


def centered(x):
    # Remove all atom-specific constants before fitting and inference.
    return x - x.mean(0, keepdims=True)


def evaluate(x, kind, beta):
    if (
        x.ndim != 3
        or x.shape[1:] != (len(kind), WIDTH)
        or beta.ndim != 2
        or len(beta) not in (1, CLASSES)
        or beta.shape[1] not in (60, WIDTH)
        or np.min(kind) < 0
        or np.max(kind) >= CLASSES
    ):
        raise ValueError("Unrecognized fragment energy")
    w = beta[kind] if len(beta) > 1 else np.repeat(beta, len(kind), axis=0)
    return np.einsum("ijk,jk->ij", x[:, :, : w.shape[1]], w, optimize=False)


def scale(x, axis=0, floor=0.05):
    return (x - x.mean(axis=axis, keepdims=True)) / np.maximum(
        floor, x.std(axis=axis, keepdims=True)
    )


def summary(raw, policy):
    if policy == "linear":
        return raw.mean(1)
    v = scale(raw, floor=0.08)
    if policy == "robust":
        return np.tanh(0.65 * v).mean(1)
    if policy == "weak":
        # Downweight orientations in which an entire arm fits poorly.
        return 0.65 * v.mean(1) + 0.35 * np.quantile(v, 0.20, axis=1)
    raise ValueError("Unknown atom pooling rule")


def combine(pose, local, share):
    if (
        not 0.0 < share < 1.0
        or pose.shape != local.shape
        or pose.ndim != 1
        or not np.isfinite(local).all()
        or not np.isfinite(pose).all()
    ):
        raise ValueError("Wrong ensemble")
    return (1.0 - share) * scale(pose) + share * scale(local, floor=0.015)
