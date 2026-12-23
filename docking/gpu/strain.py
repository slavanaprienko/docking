"""Estimate the internal energy cost of a flexible docking pose."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


def internal_energy(mol, xyz):
    """MMFF94s energy in kcal/mol after hydrogen-only minimization."""
    x = np.asarray(xyz, float)
    n = mol.GetNumAtoms()
    if (
        n == 0
        or x.shape != (n, 3)
        or not np.isfinite(x).all()
        or mol.GetNumHeavyAtoms() != n
    ):
        raise ValueError("Expected a finite heavy-atom conformation")
    core = Chem.Mol(mol)
    core.RemoveAllConformers()
    conf = Chem.Conformer(n)
    for i, point in enumerate(x - x.mean(0)):
        conf.SetAtomPosition(i, point)
    core.AddConformer(conf)
    full = Chem.AddHs(core, addCoords=True)
    props = AllChem.MMFFGetMoleculeProperties(full, mmffVariant="MMFF94s")
    if props is None:
        raise ValueError("Missing MMFF94s parameters")
    force = AllChem.MMFFGetMoleculeForceField(full, props, nonBondedThresh=100.0)
    if force is None:
        raise ValueError("Cannot construct MMFF94s")
    if full.GetNumAtoms() > n:
        for i in range(n):
            force.AddFixedPoint(i)
        force.Initialize()
        if force.Minimize(maxIts=500) != 0:
            raise ValueError("Hydrogen relaxation did not converge")
    energy = force.CalcEnergy()
    if not np.isfinite(energy):
        raise ValueError("Nonfinite MMFF94s energy")
    return energy


def strain_delta(mol, reference, pose):
    """Compare poses in the same atom order, excluding receptor interactions."""
    a, b = np.asarray(reference, float), np.asarray(pose, float)
    if (
        a.shape != (mol.GetNumAtoms(), 3)
        or not a.size
        or b.shape != a.shape
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Expected matching conformers in heavy-atom order")
    # Remove external pose rotation before hydrogens are built. Otherwise
    # initial placement at terminal atoms can change between rigid poses.
    x = a - a.mean(0)
    y = b - b.mean(0)
    u, _, vt = np.linalg.svd(y.T @ x)
    u[:, -1] *= np.linalg.det(u @ vt)
    return internal_energy(mol, y @ u @ vt) - internal_energy(mol, x)


def flexible_weight(delta):
    """Heuristic interpolation weight, with equal mixing for missing estimates."""
    delta = np.asarray(delta, float)
    return np.where(np.isfinite(delta), np.exp(-np.maximum(delta, 0) / 5), 0.5)
