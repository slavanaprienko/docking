"""Additional starting geometries from stereochemistry-preserving embedding."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


def conformers(mol, count, *, seed=17, threads=1):
    """Return the input and up to count new shapes in original heavy atom order."""
    if count < 0 or threads < 1 or any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
        raise ValueError(
            "Expected heavy atoms, nonnegative count and positive thread count"
        )
    shapes = [mol.GetConformer().GetPositions()]
    if not count:
        return np.stack(shapes)
    h = Chem.AddHs(mol)
    p = AllChem.ETKDGv3()
    p.randomSeed = seed
    p.numThreads = threads
    ids = AllChem.EmbedMultipleConfs(h, count, p)
    if not ids:
        return np.stack(shapes)
    if AllChem.MMFFHasAllMoleculeParams(h):
        AllChem.MMFFOptimizeMoleculeConfs(h, numThreads=threads)
    # AddHs appends hydrogens. Reject any embedded stereochemistry change.
    for i in ids:
        trial = Chem.Mol(h)
        Chem.AssignStereochemistryFrom3D(trial, confId=int(i), replaceExistingTags=True)
        if any(
            a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
            and a.GetChiralTag() != trial.GetAtomWithIdx(a.GetIdx()).GetChiralTag()
            for a in h.GetAtoms()
        ):
            continue
        xyz = h.GetConformer(int(i)).GetPositions()[: mol.GetNumAtoms()]
        if np.isfinite(xyz).all():
            shapes.append(xyz)
    return np.stack(shapes)
