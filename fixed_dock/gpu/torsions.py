"""Differentiable ligand torsion rotations using a precomputed fragment tree."""

import torch
from rdkit import Chem
from rdkit.Chem import Lipinski


def _locked_bond(mol, a, b):
    """Keep amides and related resonance-stabilized nitrogen bonds rigid."""
    for n, center in ((a, b), (b, a)):
        if mol.GetAtomWithIdx(n).GetAtomicNum() != 7:
            continue
        atom = mol.GetAtomWithIdx(center)
        if atom.GetAtomicNum() not in (6, 15, 16):
            continue
        if any(
            bond.GetBondType() == Chem.BondType.DOUBLE
            and bond.GetOtherAtom(atom).GetAtomicNum() in (7, 8, 16)
            for bond in atom.GetBonds()
        ):
            return True
    return False


def _fragment_tree(mol):
    """Partition atoms into rigid fragments, with rotors connecting fragments."""
    candidates = {
        tuple(sorted((a, b)))
        for a, b in mol.GetSubstructMatches(Lipinski.RotatableBondSmarts)
        if not _locked_bond(mol, a, b)
    }
    adjacency = [[] for _ in range(mol.GetNumAtoms())]
    for bond in mol.GetBonds():
        a, b = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        if (a, b) not in candidates:
            adjacency[a].append(b)
            adjacency[b].append(a)

    membership = {}
    groups = []
    for start in range(len(adjacency)):
        if start in membership:
            continue
        idx = len(groups)
        atoms = [start]
        membership[start] = idx
        for a in atoms:
            for b in adjacency[a]:
                if b not in membership:
                    membership[b] = idx
                    atoms.append(b)
        groups.append(tuple(sorted(atoms)))

    edges = [[] for _ in groups]
    for a, b in sorted(candidates):
        i, j = membership[a], membership[b]
        edges[i].append((j, a, b))
        edges[j].append((i, b, a))

    # Start at the largest rigid fragment of each connected component.
    # Descendant atom sets then move together without altering internal geometry.
    visited = set()
    rotors = []
    for root in sorted(range(len(groups)), key=lambda i: (-len(groups[i]), i)):
        if root in visited:
            continue
        visited.add(root)
        order = [root]
        parents = {}
        for i in order:
            for j, a, b in edges[i]:
                if j in visited:
                    continue
                visited.add(j)
                order.append(j)
                parents[j] = (i, a, b)
        subtrees = {i: list(groups[i]) for i in order}
        for j in reversed(order[1:]):
            i, a, b = parents[j]
            subtrees[i].extend(subtrees[j])
        for j in order[1:]:
            _, a, b = parents[j]
            rotors.append((a, b, sorted(set(subtrees[j]) - {b})))
    return tuple(groups), rotors


class Torsions:
    """Apply batched relative torsions in radians to heavy-atom coordinates.

    Angles follow the order of `bonds`, oriented from the fixed side to the
    moving side. Topology is computed once, preserving the RDKit atom order.
    """

    def __init__(self, mol, *, device="cuda"):
        if any(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms()):
            raise ValueError("Expected a heavy-only molecule")
        self.atom_count = mol.GetNumAtoms()
        self.groups, rotors = _fragment_tree(mol)
        self.bonds = tuple((a, b) for a, b, _ in rotors)
        masks = torch.zeros((len(rotors), self.atom_count), dtype=torch.bool)
        for i, (_, _, moving) in enumerate(rotors):
            masks[i, moving] = True
        self._masks = masks.to(device)
        self.count = len(rotors)

    def apply(self, xyz, angles):
        """Rotate descendants about their current bond axes in root-to-leaf order."""
        if xyz.ndim != 3 or xyz.shape[1:] != (self.atom_count, 3):
            raise ValueError("Expected coordinates shaped (poses, atoms, 3)")
        if angles.shape != (xyz.shape[0], self.count):
            raise ValueError("Expected angles shaped (poses, rotors)")
        if xyz.device != self._masks.device or angles.device != xyz.device:
            raise ValueError("Torsions, coordinates and angles must share a device")
        if not xyz.is_floating_point() or angles.dtype != xyz.dtype:
            raise ValueError("Use the same floating dtype for coordinates and angles")

        for i, (a, b) in enumerate(self.bonds):
            origin = xyz[:, a:a + 1]
            axis = xyz[:, b:b + 1] - origin
            axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(
                torch.finfo(xyz.dtype).eps
            )
            offset = xyz - origin
            angle = angles[:, i, None, None]
            cosine, sine = angle.cos(), angle.sin()
            # Rodrigues rotation around the current bond axis.
            projection = (offset * axis).sum(-1, keepdim=True) * axis
            cross = torch.linalg.cross(axis.expand_as(offset), offset)
            moved = origin + cosine * offset + sine * cross + (1 - cosine) * projection
            xyz = torch.where(self._masks[i, None, :, None], moved, xyz)
        return xyz
