"""Catenary. Internal nonbonded contacts and Fourier terms for flexible bonds.

Every term uses the chemical graph and the predicted heavy-atom geometry. A
single query conformer is not treated as an experimental torsional restraint.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from scipy.spatial.distance import pdist

from .basis import Terms


def _rotors(graph):
    atoms = list(graph.GetAtoms())
    bonds = []
    for link in graph.GetBonds():
        if link.IsInRing() or link.GetBondType() != Chem.BondType.SINGLE:
            continue
        i, j = link.GetBeginAtomIdx(), link.GetEndAtomIdx()
        a, b = atoms[i], atoms[j]
        sides = [[k.GetIdx() for k in u.GetNeighbors() if k.GetIdx() != v] for u, v in ((a, j), (b, i))]
        if not all(sides):
            continue
        planar = sum(u.GetHybridization() == Chem.HybridizationType.SP2 for u in (a, b))
        if link.GetIsConjugated() and not (a.GetIsAromatic() and b.GetIsAromatic()):
            family = "conjugated"
        else:
            family = ("tetrahedral", "mixed", "planar")[planar]
        for s in sides[0]:
            for t in sides[1]:
                bonds.append((s, i, j, t, family, 1.0 / (len(sides[0]) * len(sides[1]))))
    return bonds


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def torsions(graph, xyz):
    """Average over all heavy substituents so the score ignores atom numbering."""
    bonds = _rotors(graph)
    if bonds:
        ia, ib, ic, id_, family, norm = zip(*bonds)
        line = xyz[:, ic] - xyz[:, ib]
        left = np.cross(line, xyz[:, ia] - xyz[:, ib])
        right = np.cross(line, xyz[:, id_] - xyz[:, ic])
        cosine = _dot(left, right) / np.sqrt(np.maximum(_dot(left, left) * _dot(right, right), 1.0e-12))
        cosine = np.clip(cosine, -1.0, 1.0)
        weight = np.asarray(norm) / np.sqrt(sum(norm))
        family = np.array(family)
    else:
        cosine = np.empty((len(xyz), 0))
        weight = np.empty(0)
        family = np.empty(0, dtype=str)
    c2 = 2.0 * cosine * cosine - 1.0
    c3 = (2.0 * c2 - 1.0) * cosine
    c6 = 2.0 * c3 * c3 - 1.0
    terms = {}
    for kind in ("tetrahedral", "mixed", "planar", "conjugated"):
        selected = family == kind
        for order, values in ((1, cosine), (2, c2), (3, c3), (6, c6)):
            terms[f"torsion.{kind}.cos{order}"] = values[:, selected] @ weight[selected]
    return terms


def internal(graph, xyz):
    """Resolve short-range clashes and long-range folding separately."""
    n = graph.GetNumAtoms()
    i, j = np.triu_indices(n, 1)
    graph_dist = Chem.GetDistanceMatrix(graph)[i, j]
    atoms = list(graph.GetAtoms())
    periodic = Chem.GetPeriodicTable()
    radius = np.array([periodic.GetRvdw(a.GetAtomicNum()) for a in atoms])
    charge = np.array([a.GetFormalCharge() for a in atoms])
    polar = np.array([a.GetAtomicNum() in (7, 8, 16) for a in atoms])
    hb = np.array([a.GetTotalNumHs() > 0 for a in atoms]) & polar
    distance = np.stack([pdist(p) for p in xyz])
    terms = {}
    for label, keep, reduce in (
        ("one_four", graph_dist == 3, 0.80),
        ("one_five", graph_dist == 4, 0.90),
        ("distant", graph_dist > 4, 1.0),
    ):
        a, b = i[keep], j[keep]
        both = polar[a] & polar[b]
        compatible = both & (hb[a] | hb[b])
        sigma = (radius[a] + radius[b]) * reduce - 0.38 * compatible
        d = distance[:, keep]
        gap = d - sigma
        clash = np.maximum(-gap, 0.0)
        # Cap the repulsive power only for numerical stability at short distance.
        sixth = np.minimum(sigma / np.maximum(d, 1.0e-6), 1.45) ** 6
        group = "self." + label + "."
        norm = np.sqrt(n)
        terms[group + "overlap"] = np.square(clash).sum(1) / norm
        terms[group + "peak"] = clash.max(1, initial=0.0)
        terms[group + "dispersion"] = np.minimum(1.0, sixth).sum(1) / norm
        terms[group + "repulsion"] = np.maximum(sixth - 1.0, 0.0).sum(1) / norm
        if label != "one_four":
            terms[group + "polar"] = np.exp(-np.square((d[:, compatible] - 2.9) / 0.5)).sum(1) / norm
            terms[group + "screened"] = ((1.0 / np.maximum(d, 1.0)) @ (charge[a] * charge[b])) / norm
            terms[group + "polar_crowding"] = np.exp(-np.square((d[:, both] - 3.1) / 0.7)).sum(1) / norm
    return terms


def strain(graph, xyz):
    x = np.asarray(xyz, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (graph.GetNumAtoms(), 3) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid internal coordinates")
    terms = {**torsions(graph, x), **internal(graph, x)}
    result = np.column_stack(tuple(terms.values())).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite internal score")
    return Terms(tuple(terms), result)
