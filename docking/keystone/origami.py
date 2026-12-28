"""Origami. Choose complementary starting geometries using the query alone.

A new shape helps most when its differences survive the subsequent search.
Treat bond rotations that the search already makes differently from changes
inside rigid fragments such as rings, double bonds and amides.
"""

from dataclasses import replace
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdForceFieldHelpers as ff
from . import folio


def polished(system):
    """Locally optimize the starting geometry without embedding a new one."""
    base = system.ligand[:, :3]
    mol = Chem.AddHs(system.mol, addCoords=True)
    try:
        if not ff.MMFFHasAllMoleculeParams(mol):
            return base, False
        flag = ff.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", maxIters=500)
        clean = Chem.RemoveAllHs(mol)
        xyz = clean.GetConformer().GetPositions()
        if (
            flag != 0
            or not np.isfinite(xyz).all()
            or not folio.compatible(folio.stereo(system.mol), folio.stereo(clean))
        ):
            return base, False
    except (ValueError, RuntimeError, OverflowError):
        return base, False
    return xyz - xyz.mean(0), True


def locked(system):
    """Pairs whose distances are preserved under every permitted rotor."""
    n = len(system.edges)
    keep = ~np.eye(n, dtype=bool)
    for u, v, _, _, _, *others in system.hinges:
        inner = np.asarray([i for i in others if i != v], int)
        outer = np.asarray([i for i in range(n) if i != u and i not in others], int)
        keep[np.ix_(inner, outer)] = False
        keep[np.ix_(outer, inner)] = False
    return np.triu(keep, 1).nonzero()


def fixed_distances(x, locked_pairs):
    a, b = locked_pairs
    return np.linalg.norm(x[a] - x[b], axis=1)


def choose(system):
    """Return the standard alternate and a geometrically complementary one."""
    primary, info = folio.choose(system)
    base = system.ligand[:, :3]
    first = primary.ligand[:, :3]
    initial, ok = polished(system)
    pool, kind = folio.embed(system, count=10, seed=9127)
    xyz = {"input": base, "polish": initial, "folio": first}
    report = dict(first=info, polished=ok, extra=kind, count=len(pool))
    if not pool:
        xyz["spare"] = initial
        return xyz, report
    proximity = locked(system)
    refs = [initial, first]
    locked_refs = [fixed_distances(v, proximity) for v in refs]
    floor = min(r[0] for r in pool)

    def priority(row):
        energy, _, q = row
        rigid = fixed_distances(q, proximity)
        novelty = min(float(np.sqrt(np.mean((a - rigid) ** 2))) for a in locked_refs)
        rms = min(folio.deviation(v, q, system.symmetry) for v in refs)
        return np.log1p(6 * novelty) + 0.4 * np.log1p(rms) - 0.08 * (energy - floor)

    selected = max((r for r in pool if r[0] <= floor + 4.0), key=priority)
    xyz["spare"] = selected[2] - selected[2].mean(0)
    return xyz, report


def with_positions(system, xyz):
    if xyz.shape != system.ligand[:, :3].shape or not np.isfinite(xyz).all():
        raise ValueError("Wrong conformer geometry")
    return replace(system, ligand=np.column_stack([xyz, system.ligand[:, 3]]))
