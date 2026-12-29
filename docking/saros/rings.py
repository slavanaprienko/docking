"""Relative orientation of ligand and receptor rings and carbonyl planes."""

import numpy as np
from rdkit import Chem
from docking.tributary.chemistry import K, RES
from . import _sundog, require

WIDTH = 384
AROMATIC = {RES[k] for k in ("HIS", "PHE", "TRP", "TYR")}
KEEP = np.r_[np.arange(144).reshape(3, 3, 16)[:2, :2].ravel(), 144:204, 264:324]


def cycles(ids, edges):
    """Enumerate the small aromatic cycles inside one protein residue."""
    found = set()

    def visit(path):
        if len(path) >= 5 and path[0] in edges[path[-1]]:
            found.add(tuple(sorted(path)))
            return
        if len(path) == 6:
            return
        for j in edges[path[-1]]:
            if j > path[0] and j not in path:
                visit((*path, j))

    for j in ids:
        visit((j,))
    return sorted(found)


def protein(data):
    out = []
    groups = {}
    kind = data[:, 3].astype(int)
    xyz = data[:, :3]
    for j, (group, het) in enumerate(data[:, 6:8].astype(int)):
        if not het:
            groups.setdefault(group, []).append(j)
    for members in groups.values():
        res = int(data[members[0], 4])
        if res in AROMATIC:
            ids = [
                j
                for j in members
                if not data[j, 5] and kind[j] in (K["ar"], K["NH"], K["NHx"])
            ]
            edges = {
                j: [
                    k
                    for k in ids
                    if j != k and 1.02 < np.linalg.norm(xyz[j] - xyz[k]) < 1.82
                ]
                for j in ids
            }
            for ring in cycles(ids, edges):
                out.append([int(any(kind[j] != K["ar"] for j in ring)), *ring])
        for a in members:
            if kind[a] != K["Cp"]:
                continue
            oxygen = [
                j
                for j in members
                if kind[j] in (K["O"], K["O-"])
                and np.linalg.norm(xyz[a] - xyz[j]) < 1.5
            ]
            neighbors = [
                j
                for j in members
                if kind[j] == K["C"] and 1.15 < np.linalg.norm(xyz[a] - xyz[j]) < 1.85
            ]
            # Avoid picking one of two equivalent carboxylate oxygens.
            if len(oxygen) == 1 and len(neighbors) == 1:
                out.append([2, a, oxygen[0], neighbors[0]])
    return out


def query(mol):
    result = []
    for ring in Chem.GetSymmSSSR(mol):
        ids = list(ring)
        atoms = [mol.GetAtomWithIdx(j) for j in ids]
        if 5 <= len(ids) <= 8 and all(a.GetIsAromatic() for a in atoms):
            result.append([int(any(a.GetAtomicNum() != 6 for a in atoms)), *ids])
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 6 or a.GetIsAromatic():
            continue
        oxy = []
        others = []
        for bond in a.GetBonds():
            other = bond.GetOtherAtom(a)
            if other.GetAtomicNum() == 8 and bond.GetBondType() == Chem.BondType.DOUBLE:
                oxy.append(other.GetIdx())
            elif other.GetAtomicNum() == 8 and other.GetFormalCharge() < 0:
                oxy.append(other.GetIdx())
            else:
                others.append(other.GetIdx())
        if len(oxy) == 1 and 1 <= len(others) <= 2:
            if (
                mol.GetBondBetweenAtoms(a.GetIdx(), oxy[0]).GetBondType()
                == Chem.BondType.DOUBLE
            ):
                result.append([2, a.GetIdx(), oxy[0], *others])
    return result


def measure(system, xyz):
    p = protein(system.protein)
    q = query(system.mol)
    a = _sundog.measure(system.protein, system.ligand, p, q, xyz)
    require(
        a.shape == (len(xyz), WIDTH) and np.isfinite(a).all(), "Invalid group geometry"
    )
    return a, [len(p), len(q), sum(r[0] != 2 for r in p), sum(r[0] != 2 for r in q)]
