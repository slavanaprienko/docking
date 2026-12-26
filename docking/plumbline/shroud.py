"""Shroud keeps severe internal strain out of proposed ligand geometries.

The baseline is the input conformer of the query, in isolation. Reuse the
engine's fixed force-field safeguards, including the chirality and movement
checks. This step can neither choose a new pose nor move receptor atoms.
"""

import numpy as np
from rdkit import Chem

from benchmarks.run import place
from docking.refine import fender


def protect(pose, starting, protein):
    """Use a restrained ligand-only update if the starting conformer warrants it."""
    try:
        candidate, adjusted = fender.strain_repair(pose, starting, protein)
        if not adjusted:
            return pose, False
        coords, _ = fender.rigid_repair(candidate, protein)
    except (ValueError, RuntimeError):
        # Unsupported UFF atom type or force-field initialization failure.
        return pose, False
    # Retain the exact bond orders, conformer metadata and atom order of the query.
    if (
        coords.shape != (pose.GetNumAtoms(), 3)
        or not np.isfinite(coords).all()
        or any(
            a.GetAtomicNum() != b.GetAtomicNum()
            for a, b in zip(pose.GetAtoms(), candidate.GetAtoms(), strict=True)
        )
    ):
        return pose, False
    result = place(pose, coords)
    check = Chem.Mol(result)
    Chem.AssignStereochemistryFrom3D(check, replaceExistingTags=True)
    if Chem.MolToSmiles(check) != Chem.MolToSmiles(starting):
        return pose, False
    return result, True
