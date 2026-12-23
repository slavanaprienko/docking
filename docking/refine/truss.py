"""Calculate intramolecular MMFF strain while retaining all heavy-atom coordinates."""
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


def strain(poses, max_iterations=80):
    """Return relative ligand energy in kcal/mol for a set of heavy-atom poses."""
    if not poses:
        raise ValueError('At least one pose is required')
    first=Chem.AddHs(poses[0],addCoords=True)
    if not AllChem.MMFFHasAllMoleculeParams(first):
        return np.zeros(len(poses)),False
    properties=AllChem.MMFFGetMoleculeProperties(first,mmffVariant='MMFF94s')
    energy=[]
    for pose in poses:
        molecule=Chem.AddHs(pose,addCoords=True)
        field=AllChem.MMFFGetMoleculeForceField(molecule,properties)
        if field is None:
            return np.zeros(len(poses)),False
        for atom in molecule.GetAtoms():
            if atom.GetAtomicNum()>1:field.AddFixedPoint(atom.GetIdx())
        field.Initialize()
        field.Minimize(maxIts=max_iterations)
        energy.append(float(field.CalcEnergy()))
    values=np.asarray(energy)
    if not np.isfinite(values).all():
        return np.zeros(len(poses)),False
    return values-values.min(),True
