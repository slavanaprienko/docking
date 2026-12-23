"""Label-free adjustment of an existing ligand order within its docked prefix."""

import numpy as np


def residual(attr, mask, value):
    """Remove additive atom composition trends, with unit ridge penalty."""
    attr = np.asarray(attr, float)
    mask = np.asarray(mask)
    value = np.asarray(value, float)
    if (
        attr.shape != (*mask.shape, 5)
        or mask.ndim != 2
        or mask.dtype.kind != "b"
        or not mask.any(1).all()
        or not len(value)
        or value.shape != (len(mask),)
        or not np.isfinite(attr).all()
        or not np.isfinite(value).all()
    ):
        raise ValueError("Expected one finite score and atom properties per compound")
    x = np.column_stack((mask.sum(1), (attr * mask[:, :, None]).sum(1)))
    x = (x - x.mean(0)) / np.maximum(x.std(0), 1.0e-8)
    y = value - value.mean()
    error = y - x @ np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
    return np.clip(error / max(error.std(), 1.0e-8), -3, 3)


def reorder(size, slots, signal, *, alone=False):
    """Preserve failed records in their original slots."""
    idx = np.asarray(slots)
    z = np.asarray(signal, float)
    if (
        idx.dtype.kind not in "iu"
        or idx.ndim != 1
        or idx.shape != z.shape
        or not np.isfinite(z).all()
        or len(np.unique(idx)) != len(idx)
        or (idx < 0).any()
        or (idx >= size).any()
    ):
        raise ValueError("Invalid score or slot")
    score = z if alone else -np.log1p(idx) + 0.5 * z
    order = np.arange(size)
    order[np.sort(idx)] = idx[np.lexsort((idx, -score))]
    return order
