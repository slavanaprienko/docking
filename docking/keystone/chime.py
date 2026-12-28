"""Compare individual contacts even if the rest of the ligand has moved."""

import numpy as np
from . import _chime


def orbits(n, symmetry):
    # The automorphism list can be truncated on a highly symmetric ligand.
    # Take the transitive closure of the known equivalences.
    groups = np.arange(n)
    maps = np.asarray(symmetry, int)
    if (
        maps.ndim != 2
        or maps.shape[1] != n
        or not len(maps)
        or not np.all(np.sort(maps, axis=1) == groups)
    ):
        raise ValueError("Bad symmetry permutation")
    # Follow directed edges. Every map is a permutation, so each edge
    # belongs to a cycle and no reverse scatter operation is necessary.
    for _ in range(n):
        other = np.minimum(groups, groups[maps].min(axis=0))
        if np.array_equal(other, groups):
            return groups
        groups = other
    raise ValueError("Inconsistent equivalence classes")


def terms(system, xyz, origin, energy):
    if (
        len(energy) != len(xyz)
        or len(energy) != len(origin)
        or not np.isfinite(energy).all()
    ):
        raise ValueError("Unpaired energies")
    ids = orbits(len(system.ligand), system.symmetry)
    w = np.empty(len(origin))
    for j in np.unique(origin):
        take = origin == j
        u = energy[take]
        w[take] = np.exp(np.clip((u.min() - u) / 2.0, -28.0, 0.0))
    names = _chime.names()
    if origin.dtype.kind not in "iu":
        raise ValueError("Expected integer search labels")
    x = _chime.measure(
        system.protein, system.ligand, xyz, ids.tolist(), origin.tolist(), w.tolist()
    )
    if x.shape != (len(xyz), len(names)) or not np.isfinite(x).all():
        raise ValueError("Incomplete contact profile")
    return names, x.astype("f")
