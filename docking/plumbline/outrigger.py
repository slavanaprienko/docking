"""Outrigger measures partial spatial agreement between ligand poses.

An alternative rotamer can move one end of a ligand without displacing its
other contacts. Use the same continuous overlap kernel for each heavy atom,
then combine the overlaps across the molecule. All matches must correspond
to a single graph automorphism. No alignment or pocket labels are used.
"""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import chndtr


def overlap(graph, xyz, width):
    """Squared mean atom overlap with the same small-distance slope as RMSD."""
    x = np.asarray(xyz, dtype=float)
    if (
        not np.isfinite(width)
        or width <= 0
        or x.ndim != 3
        or len(x) == 0
        or x.shape[1:] != (graph.GetNumAtoms(), 3)
        or not x.shape[1]
        or not np.isfinite(x).all()
    ):
        raise ValueError("Need a graph and finite atom positions for each pose")
    size = x.shape[1]
    identity = tuple(range(size))
    cache = {}

    def kernel(i, j):
        if i > j:
            return kernel(j, i).T
        if (i, j) not in cache:
            d2 = cdist(x[:, i], x[:, j], "sqeuclidean")
            cache[i, j] = np.exp(-d2 / (4 * width**2))
        return cache[i, j]

    # Reuse the diagonal terms for groups untouched by a symmetry operation.
    base = sum(kernel(i, i) for i in range(size))
    best = base.copy()
    for perm in graph.GetSubstructMatches(
        graph, uniquify=False, useChirality=True, maxMatches=64
    ):
        if perm != identity:
            current = base.copy()
            for i, j in enumerate(perm):
                if i != j:
                    current += kernel(i, j) - kernel(i, i)
            np.maximum(best, current, out=best)
    return np.square(np.clip(np.maximum(best, best.T) / size, 0.0, 1.0))


def sphere(distance2, width, radius=2.0):
    """Mass in a ball for an isotropic displacement with RMS magnitude width.

    A vote approximates uncertainty by one three-dimensional translation
    whose magnitude equals the RMS distance between the two poses.
    """
    d2 = np.asarray(distance2, dtype=float)
    if (
        not np.isfinite((width, radius)).all()
        or min(width, radius) <= 0
        or not np.isfinite(d2).all()
        or np.any(d2 < 0)
    ):
        raise ValueError("Invalid distance or uncertainty")
    variance = width**2 / 3
    p = chndtr(radius**2 / variance, 3, d2 / variance)
    return p / chndtr(radius**2 / variance, 3, 0.0)


def consensus(values, distances, kernel, rule, separate=None):
    """Log support in candidate order, optionally rewarding separate searches.

    With two sources, half the mass counts as usual. The other half uses
    the geometric mean of the contributions from each search. A candidate
    can still win if only one search found its binding mode.
    """
    values = np.asarray(values, dtype=float)
    d2 = np.asarray(distances, dtype=float)
    kernel = np.asarray(kernel, dtype=float)
    if (
        values.ndim != 1
        or not 0 < values.size <= rule.limit
        or d2.shape != (values.size, values.size)
        or kernel.shape != d2.shape
        or not np.isfinite(values).all()
        or not np.isfinite(d2).all()
        or np.any(d2 < 0)
        or not np.isfinite(kernel).all()
        or np.any(kernel < 0)
    ):
        raise ValueError("Invalid population or spatial agreement")
    logit = (values - values.max()) / rule.temperature
    copies = np.exp(-0.5 * d2 / rule.duplicate**2).sum(axis=0)
    weights = np.exp(logit) / np.maximum(copies, 1.0) ** rule.attenuation
    mass = kernel @ weights
    if separate is not None:
        second = np.asarray(separate)
        if second.dtype != bool or second.shape != values.shape:
            raise ValueError("Expected two search groups")
        if second.any() and not second.all():
            a = kernel @ (weights * second)
            b = kernel @ (weights * ~second)
            mass = 0.5 * mass + np.sqrt(a * b)
    return (1 - rule.fraction) * logit + rule.fraction * np.log(
        np.maximum(mass, 1.0e-100)
    )
