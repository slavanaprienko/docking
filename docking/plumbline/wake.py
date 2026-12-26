"""Wake estimates how often different low-energy poses place atoms in the same region.

Each query supplies its own reference distribution. A candidate cannot vote for
itself. We measure whole-pose agreement, center agreement and local agreement
separately. Local support can identify a common ring position even if the tail
of the ligand samples several conformations.
"""

import numpy as np
from scipy.spatial.distance import cdist

from .basis import Terms


def _groups(graph):
    atoms = list(graph.GetAtoms())
    return {
        "ring": np.array([a.IsInRing() for a in atoms]),
        "polar": np.array([a.GetAtomicNum() in (7, 8, 16) for a in atoms]),
        "nonpolar": np.array([a.GetAtomicNum() in (6, 9, 17, 35, 53) for a in atoms]),
        "charged": np.array([a.GetFormalCharge() != 0 for a in atoms]),
        "terminal": np.array([a.GetDegree() == 1 for a in atoms]),
        "junction": np.array([a.GetDegree() >= 3 for a in atoms]),
    }


def _moments(result, key, positions, masks):
    result[key + ".mean"] = positions.mean(1)
    result[key + ".weakest"] = positions.min(1)
    result[key + ".strongest"] = positions.max(1)
    result[key + ".spread"] = positions.std(1)
    result[key + ".log"] = np.log1p(32.0 * positions).mean(1)
    for tag, mask in masks.items():
        result[key + "." + tag] = positions[:, mask].sum(1) / max(1, mask.sum())


def agreement(graph, xyz, energy):
    x = np.asarray(xyz, dtype=np.float64)
    u = np.asarray(energy, dtype=np.float64)
    n, atoms = len(u), graph.GetNumAtoms()
    if (
        x.shape != (n, atoms, 3)
        or u.ndim != 1
        or not n
        or not atoms
        or not np.isfinite(x).all()
        or not np.isfinite(u).all()
    ):
        raise ValueError("Invalid pose bank")
    masks = _groups(graph)
    # Native search has already deduplicated the pool. Give the low-energy
    # tail equal votes so one unusually low energy cannot dictate consensus.
    ids = np.argsort(u, kind="stable")[:48]
    weights = np.ones((n, len(ids)), dtype=float)
    weights[ids, np.arange(len(ids))] = 0.0
    weights /= np.maximum(1.0, weights.sum(1, keepdims=True))
    center = x.mean(1)
    centered = x - center[:, None]
    flat = centered.reshape(n, -1)
    internal = cdist(flat, flat[ids], "sqeuclidean") / atoms
    centroid = cdist(center, center[ids], "sqeuclidean")
    bank = weights * np.exp(-0.5 * (u[ids] - u[ids[0]]))
    bank /= np.maximum(1.0e-100, bank.sum(1, keepdims=True))
    terms = {}
    for scale, width in (("tight", 1.0), ("wide", 2.5)):
        key = "wake." + scale
        slope = -0.5 / width**2
        for tag, d2 in (
            ("rmsd", internal + centroid),
            ("orientation", internal),
            ("translation", centroid),
        ):
            kernel = np.exp(slope * d2)
            k = key + "." + tag
            signal = np.einsum("ij,ij->i", kernel, weights)
            terms[k] = signal
            terms[k + "_log"] = np.log1p(32.0 * signal)
            terms[k + "_best"] = np.max(kernel * (weights > 0), axis=1)
            terms[k + "_thermal"] = np.einsum("ij,ij->i", kernel, bank)
    # Loop over atoms to bound scratch storage for large flexible molecules.
    close = np.empty((n, atoms))
    broad = np.empty_like(close)
    for j in range(atoms):
        d2 = cdist(x[:, j], x[ids, j], "sqeuclidean")
        close[:, j] = np.einsum("ij,ij->i", weights, np.exp(-0.5 * d2))
        broad[:, j] = np.einsum("ij,ij->i", weights, np.exp(-0.08 * d2))
    _moments(terms, "wake.tight.atom", close, masks)
    _moments(terms, "wake.wide.atom", broad, masks)
    matrix = np.column_stack(list(terms.values())).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite pose support")
    return Terms(tuple(terms), matrix)
