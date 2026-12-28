"""Folio. An alternate ring and ligand shape for a matched search.

The input graph, stereochemistry and atom order are fixed. Generate shapes from
the graph alone and choose a low-energy shape that differs from the supplied
conformer. No ligand from the pocket is consulted.
"""

from dataclasses import replace
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers as ff


def stereo(mol, index=-1):
    check = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(check, confId=index, replaceExistingTags=True)
    return (
        tuple(int(a.GetChiralTag()) for a in check.GetAtoms()),
        tuple(int(b.GetStereo()) for b in check.GetBonds()),
    )


def compatible(ref, current):
    return all(
        x == 0 or x == y
        for a, b in zip(ref, current, strict=True)
        for x, y in zip(a, b, strict=True)
    )


def deviation(a, b, maps):
    """Symmetry-minimum proper rigid fit, in the original atom order."""
    u = a - a.mean(axis=0)
    v = b - b.mean(axis=0)
    best = np.inf
    for perm in maps:
        q = v[perm]
        left, _, right = np.linalg.svd(u.T @ q)
        left[:, 2] *= np.linalg.det(left @ right)
        best = min(best, np.sum((u @ left @ right - q) ** 2))
    return float(np.sqrt(best / len(a)))


def embed(system, count=8, seed=2107):
    if not 1 <= count <= 64 or not 0 <= seed < 2**31:
        raise ValueError("Invalid embedding configuration")
    ref = stereo(system.mol)
    mol = Chem.AddHs(system.mol)
    mol.RemoveAllConformers()
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    params.maxIterations = 60
    params.enforceChirality = True
    params.useSmallRingTorsions = True
    params.pruneRmsThresh = 0.30
    params.onlyHeavyAtomsForRMS = True
    params.useSymmetryForPruning = True
    try:
        ids = list(rdDistGeom.EmbedMultipleConfs(mol, numConfs=count, params=params))
        if not ids:
            return [], "embedding"
        if ff.MMFFHasAllMoleculeParams(mol):
            method = "MMFF94s"
            opt = ff.MMFFOptimizeMoleculeConfs(
                mol, numThreads=1, maxIters=300, mmffVariant=method
            )
        elif ff.UFFHasAllMoleculeParams(mol):
            method = "UFF"
            opt = ff.UFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=300)
        else:
            return [], "unsupported"
        unbound = Chem.RemoveAllHs(mol)
    except (RuntimeError, ValueError, OverflowError):
        return [], "failure"

    if unbound.GetNumAtoms() != len(system.ligand) or [
        a.GetAtomicNum() for a in unbound.GetAtoms()
    ] != [a.GetAtomicNum() for a in system.mol.GetAtoms()]:
        raise ValueError("Wrong heavy-atom order")
    shapes = []
    for i, (status, energy) in zip(ids, opt, strict=True):
        if status != 0 or not np.isfinite(energy):
            continue
        pts = unbound.GetConformer(i).GetPositions()
        if not np.isfinite(pts).all() or not compatible(ref, stereo(unbound, i)):
            continue
        rms = deviation(system.ligand[:, :3], pts, system.symmetry)
        shapes.append((float(energy), rms, pts))
    return shapes, method if shapes else "rejected"


def choose(system, count=8):
    shapes, method = embed(system, count)
    if not shapes:
        return system, dict(
            method=method, generated=0, effective=False, deviation=0.0, energy_gap=0.0
        )
    best = min(e for e, _, _ in shapes)
    # Prefer diverse ring puckers and orientations within a low-energy band.
    energy, rms, pts = max(
        (v for v in shapes if v[0] <= best + 3.0),
        key=lambda v: v[1] - 0.12 * (v[0] - best),
    )
    info = dict(
        method=method,
        generated=len(shapes),
        effective=True,
        deviation=rms,
        energy_gap=energy - best,
    )
    ligand = np.array(system.ligand, copy=True)
    ligand[:, :3] = pts - pts.mean(axis=0)
    return replace(system, ligand=ligand), info
