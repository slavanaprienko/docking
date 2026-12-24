"""Read positioned heavy atoms defining a known binding site."""

from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem

from docking.inputs import open_input, suffix
from docking.receptor import nonpolymer_heavy_sites, position, selected_sites


def site_coordinates(path, *, heavy_only=True, with_elements=False):
    """Load a single SDF/MOL molecule or PDB model in receptor coordinates."""
    path = Path(path)
    kind = suffix(path)
    if kind in (".sdf", ".sd"):
        with open_input(path, "rb") as stream:
            molecules = iter(Chem.ForwardSDMolSupplier(stream, sanitize=False, removeHs=False))
            mol = next(molecules, None)
            end = object()
            if next(molecules, end) is not end:
                raise ValueError("The site SDF must contain a single molecule")
    elif kind == ".mol":
        with open_input(path, "rt") as stream:
            mol = Chem.MolFromMolBlock(stream.read(), sanitize=False, removeHs=False)
    elif kind in (".pdb", ".ent"):
        structure = gemmi.read_structure(str(path), format=gemmi.CoorFormat.Pdb)
        if len(structure) != 1:
            raise ValueError("The site PDB must contain a single model")
        structure.remove_alternative_conformations()
        atoms = [atom
                       for chain in structure[0] for residue in chain for atom in residue
                       if atom.element.atomic_number > 1 and atom.occ > 0]
        points = _points([(a.pos.x, a.pos.y, a.pos.z) for a in atoms])
        return (points, [a.element.atomic_number for a in atoms]) if with_elements else points
    else:
        raise ValueError("Use a positioned SDF, MOL or PDB file for --site")
    if mol is None or mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
        raise ValueError("The site file must contain a readable molecule with 3D coordinates")
    positions = mol.GetConformer().GetPositions()
    if with_elements:
        atoms = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        return _points([positions[a.GetIdx()] for a in atoms]), [a.GetAtomicNum() for a in atoms]
    if not heavy_only:
        return _points(positions)
    return _points([positions[atom.GetIdx()] for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1])


def _points(coordinates):
    points = np.asarray(coordinates, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("The site needs nonempty finite 3D coordinates")
    return points


def cocrystal_coordinates(receptor, instance, *, with_elements=False):
    """Select a deposited ligand's occupied heavy-atom sites."""
    block = gemmi.cif.read_file(str(receptor)).sole_block()
    label, separator, number = instance.partition(":")
    if not label or (separator and not number):
        raise ValueError("Use a ligand label chain or an author chain:residue pair")
    if separator:
        sites = [s for s in nonpolymer_heavy_sites(block)
                 if s[13] == label and s[14] + s[15] == number]
    else:
        sites = [s for s in nonpolymer_heavy_sites(block) if s[4] == label]
    if len({(s[3], s[4], s[6], s[14], s[15]) for s in sites}) != 1:
        raise ValueError("The co-crystal selection must identify exactly one ligand residue")
    selected = list(selected_sites(sites))
    points = _points([position(s) for s in selected])
    if with_elements:
        return points, [gemmi.Element(s[1]).atomic_number for s in selected]
    return points


def site_box(path):
    """Return the Precision box used for the independent site benchmark."""
    return point_box(site_coordinates(path))


def point_box(points):
    """Enclose heavy atoms in at least 20 Å on each axis, with 4 Å padding."""
    low, high = points.min(axis=0), points.max(axis=0)
    return ((low + high) / 2).tolist(), np.maximum(20, high - low + 8).tolist()
