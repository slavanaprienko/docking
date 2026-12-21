"""Pack rotatable bonds and intramolecular contact limits for a screening batch."""

import numpy as np
from rdkit import Chem
from fixed_dock.gpu.torsions import _fragment_tree


def topology(molecules, xyz, mask, radii):
    n, width = mask.shape
    if len(molecules) != n or xyz.shape != (n, width, 3) or radii.shape != (n, width):
        raise ValueError("Inconsistent ligand inputs")
    trees = [_fragment_tree(m)[1] for m in molecules]
    count = max(map(len, trees))
    bonds = np.zeros((n, count, 2), np.int64)
    moving = np.zeros((n, count, width), bool)
    local = np.zeros((n, width, width), bool)
    limits = np.zeros((n, width, width), np.float32)
    for i, (mol, tree) in enumerate(zip(molecules, trees)):
        a = mol.GetNumAtoms()
        if not np.array_equal(mask[i], np.arange(width) < a) or any(
            atom.GetAtomicNum() == 1 for atom in mol.GetAtoms()
        ):
            raise ValueError("Expected matching heavy atom order")
        for b in mol.GetBonds():
            length = np.linalg.norm(
                xyz[i, b.GetBeginAtomIdx()] - xyz[i, b.GetEndAtomIdx()]
            )
            if not 0.7 < length < 2.4:
                raise ValueError("Unexpected bond length")
        for j, (u, v, ids) in enumerate(tree):
            bonds[i, j] = [u, v]
            moving[i, j, ids] = True
        d = Chem.GetDistanceMatrix(mol)
        local[i, :a, :a] = (d > 0) & (d <= 2)
        r = radii[i, :a]
        limits[i, :a, :a] = np.triu(0.8 * (r[:, None] + r[None, :]) * (d > 3), 1)
    return dict(bonds=bonds, moving=moving, local=local, limits=limits)
