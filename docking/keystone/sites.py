"""Compute Keystone terms using only the atoms of a single input."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdPartialCharges

from . import _key
from docking.tributary.chemistry import K, amide


def types(system):
    """Estimate heavy-atom charges including the charge of attached hydrogens."""
    molecule = Chem.Mol(system.mol)
    formal = np.asarray([a.GetFormalCharge() for a in molecule.GetAtoms()], float)
    try:
        rdPartialCharges.ComputeGasteigerCharges(molecule, 12, True)
        q = np.array(
            [
                a.GetDoubleProp("_GasteigerCharge")
                + a.GetDoubleProp("_GasteigerHCharge")
                for a in molecule.GetAtoms()
            ]
        )
        if not np.isfinite(q).all() or abs(q.sum() - formal.sum()) > 1e-3:
            q = formal
    except (ValueError, RuntimeError, KeyError):
        q = formal
    rows = []
    for a in molecule.GetAtoms():
        i = a.GetIdx()
        k = int(system.ligand[i, 3])
        h = a.GetTotalNumHs()
        z = a.GetAtomicNum()
        c = a.GetFormalCharge()
        donor = z in (7, 8, 16) and h > 0 and c >= 0
        acc = k in (K["O"], K["OH"], K["O-"], K["Na"], K["NHx"], K["S"]) and c <= 0
        if z == 7 and (a.GetIsAromatic() and h or any(amide(b) for b in a.GetBonds())):
            acc = False
        if (
            z == 8
            and c == 0
            and h
            and any(
                p.GetAtomicNum() == 6
                and any(
                    b.GetBondTypeAsDouble() == 2
                    and b.GetOtherAtom(p).GetAtomicNum() == 8
                    for b in p.GetBonds()
                )
                for p in a.GetNeighbors()
            )
        ):
            acc = False
        rows.append([k, h, donor, acc, q[i]])
    return np.array(rows, float)


def measure(system, positions):
    names = _key.names()
    x = _key.measure(system.protein, types(system), system.edges, positions)
    if x.shape != (len(positions), len(names)) or not np.isfinite(x).all():
        raise ValueError("Invalid Keystone measurements")
    return names, x.astype(np.float32)
