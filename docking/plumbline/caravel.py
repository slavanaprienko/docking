"""Caravel resolves contacts by ligand chemistry and receptor environment.

A polar interaction with the backbone has different positional uncertainty
from one with a mobile side chain. For each ligand class, count the occupied
space of each receptor class at four radial shells and measure local
satisfaction, exposure and packing. All columns are explicit scalars.
"""

import numpy as np
from docking.refine.choice._environment import RECEPTOR_CLASSES, RADIAL_KNOTS
from .basis import Terms

CLASSES = (
    "alkyl",
    "aryl",
    "polar_carbon",
    "oxygen_acceptor",
    "hydroxyl",
    "nitrogen_donor",
    "nitrogen_other",
    "ion",
    "other",
)
SITES = (
    "buried",
    "dry_contact",
    "polar_unmet",
    "backbone_bond",
    "sidechain_bond",
    "available_partner",
    "field",
    "crowding",
)
NAMES = tuple(
    f"caravel.{group}.{name}"
    for group in CLASSES
    for name in (*[f"{atom}.{r:.2f}" for atom in RECEPTOR_CLASSES for r in RADIAL_KNOTS], *SITES)
)


def classes(atom):
    # First-match priority prevents counting a charged donor twice.
    key = np.select(
        [
            atom[:, 1] != 0.0,
            (atom[:, 19] > 0) & (atom[:, 11] > 0),
            atom[:, 19] > 0,
            (atom[:, 18] > 0) & (atom[:, 11] > 0),
            atom[:, 18] > 0,
            (atom[:, 17] > 0) & (atom[:, 6] > 0),
            (atom[:, 17] > 0) & (atom[:, 24] > 0),
            atom[:, 17] > 0,
        ],
        [7, 4, 3, 5, 6, 1, 2, 0],
        default=8,
    )
    return key


def describe(local):
    a = np.asarray(local)
    if a.ndim != 3 or a.shape[2] != 160 or min(a.shape) < 1:
        raise ValueError("Expected per-atom contact measurements")
    n, atoms, _ = a.shape
    # log(1 + local mass) saturates each ligand site separately. Co-located
    # atoms do not receive a linear reward for occupying the same shell.
    radial = np.log1p(np.maximum(a[..., 35:83], 0.0))
    buried = np.clip(a[..., 109], 0.0, 1.0)
    bb = np.maximum(a[..., 124], a[..., 130])
    side = np.maximum(a[..., 127], a[..., 133])
    satisfied = np.clip(np.maximum.reduce([bb, side, a[..., 119], a[..., 148]]), 0.0, 1.0)
    polar = np.maximum(a[..., 11], a[..., 12])
    sites = np.stack(
        [
            buried**2,
            buried * np.log1p(np.maximum(a[..., 114], 0.0)),
            polar * buried**2 * (1.0 - satisfied),
            bb * (1.0 + buried),
            side * (1.0 + buried),
            a[..., 134] * satisfied,
            a[..., 146] / (1.0 + np.abs(a[..., 146])),
            np.log1p(np.maximum(a[..., 117], 0.0)) * (1.0 + buried),
        ],
        axis=2,
    )
    x = np.zeros((n, len(CLASSES), radial.shape[2] + len(SITES)), dtype=np.float32)
    labels = classes(a[0])
    for k in np.unique(labels):
        ids = np.flatnonzero(labels == k)
        x[:, k, :48] = radial[:, ids].sum(1, dtype=np.float64)
        x[:, k, 48:] = sites[:, ids].sum(1, dtype=np.float64)
    x /= np.sqrt(atoms)
    if not np.isfinite(x).all():
        raise ValueError("Invalid shell exposure")
    return Terms(NAMES, x.reshape(n, -1))
