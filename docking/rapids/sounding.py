"""Measure how a contact changes across competing poses in one search.

The neighbors are unlabeled trial poses of this same input molecule. Their
scores never enter the distance kernel. The radius is in angstroms.
"""

import numpy as np

from docking.tributary import observables
from . import cairn

CLASSES = ("C", "ar", "Cp", "donor", "acceptor", "other")
BANDS = ("near", "fit", "shell")


def names():
    raw = observables.names()
    keep, _, _ = cairn.core()
    return [raw[j] for j in keep] + [
        f"pooled.{a}-{b}.{band}" for a in CLASSES for b in CLASSES for band in BANDS
    ]


def basin(x, d, radius, mode):
    """Interpolate each neighborhood with one observation at the central pose."""
    n = len(x)
    if x.shape != (n, 373) or d.shape != (n, n) or n == 0 or radius <= 0:
        raise ValueError("Bad pose neighborhood")
    if mode not in ("depth", "contacts", "dispersion", "potential", "shrink"):
        raise ValueError("Unknown basin score")
    kernel = np.exp(-0.5 * (d / radius) ** 2)
    no_self = kernel.copy()
    np.fill_diagonal(no_self, 0.0)
    count = no_self.sum(axis=1)
    # Weight by a second, independently specified potential only when measuring
    # how the empirical docking energy affects neighboring poses.
    p = np.exp(np.maximum((np.min(x[:, 0]) - x[:, 0]) / 2.0, -35.0))
    z = no_self @ p
    w = kernel / kernel.sum(axis=1, keepdims=True)
    energy = x[:, 0]
    context = np.column_stack(
        [
            np.log1p(count),
            1.0 / (1.0 + count),
            np.log1p(z),
            z / (0.05 + count),
            z / p.sum(),
            w @ energy - energy,
        ]
    )
    if mode == "depth":
        return np.column_stack([x, context])
    if mode == "shrink":
        # Same coefficients act on the placement and its neighbors.
        return 0.5 * (x + w @ x)
    if mode == "potential":
        kernel = kernel * (0.1 + p)[None, :]
        w = kernel / kernel.sum(axis=1, keepdims=True)
    core = x[:, :265]
    mean = w @ core
    if mode == "dispersion":
        change = np.sqrt(np.maximum(0.0, w @ (core**2) - mean**2))
    else:
        change = mean - core
    return np.column_stack([x, context, change])
