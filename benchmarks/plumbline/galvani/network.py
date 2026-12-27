"""Protein-only hydrogen geometry. Summaries are insensitive to the query."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .overlay import materialize
from .prepare import residues


@dataclass
class Structure:
    xyz: np.ndarray
    resid: np.ndarray
    side: np.ndarray
    acceptor: np.ndarray
    h: np.ndarray
    parent: np.ndarray
    satisfied: np.ndarray
    contact: np.ndarray
    bad: np.ndarray
    near_h: np.ndarray


def describe(protein, mode):
    changes, locations, _ = materialize(protein, mode)
    atoms = protein.atoms
    ids = {key: i for i, key in enumerate(residues(atoms))}
    lookup = {(ids[k], n): i for i, (k, _, n, _, _) in enumerate(atoms)}
    res = np.array([ids[k] for k, *_ in atoms])
    x = np.array(
        [changes.get((i, n), p) for i, (_, _, n, _, p) in zip(res, atoms, strict=True)]
    )
    side = np.array([n not in ("C", "CA", "O", "N", "OXT") for _, _, n, _, _ in atoms])
    rows = [
        (lookup[pair], point) for pair, points in locations.items() for point in points
    ]
    if not rows:
        raise ValueError("No polar hydrogens in prepared receptor")
    parent = np.array([i for i, _ in rows])
    h = np.array([p for _, p in rows])
    acc = np.array(
        [
            e == "O"
            or (c == "HIS" and n in ("ND1", "NE2") and not locations.get((i, n)))
            for i, (_, c, n, e, _) in zip(res, atoms, strict=True)
        ]
    )
    # A deliberately simple geometry diagnostic, not a hydrogen-bond energy.
    # Count each H at most once in each category. Exclude its entire residue.
    ht = cKDTree(h)
    hits = ht.sparse_distance_matrix(cKDTree(x), 2.5, output_type="coo_matrix")
    different = res[parent[hits.row]] != res[hits.col]
    a, b, r = hits.row[different], hits.col[different], hits.data[different]
    hb = np.zeros(len(h), bool)
    bad = np.zeros_like(hb)
    bad[a[r < 1.45]] = True
    delta = x[b] - h[a]
    arm = h[a] - x[parent[a]]
    cos = (delta * arm).sum(1) / np.maximum(r * np.linalg.norm(arm, axis=1), 1e-8)
    da = np.linalg.norm(x[b] - x[parent[a]], axis=1)
    ok = acc[b] & (cos >= np.sqrt(0.5)) & (da >= 2.4) & (da <= 3.5)
    hb[a[ok]] = True
    satisfied = np.zeros(len(x), bool)
    satisfied[b[ok]] = True
    satisfied[parent[hb]] = True
    u, v = ht.query_pairs(1.2, output_type="ndarray").T
    other = res[parent[u]] != res[parent[v]]
    near_h = np.zeros_like(hb)
    near_h[u[other]] = True
    near_h[v[other]] = True
    return Structure(x, res, side, acc, h, parent, satisfied, hb, bad, near_h)
