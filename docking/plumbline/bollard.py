"""Bollard treats structural cofactors as excluded volume in the receptor.

The numerical box is the only site definition. Only common cofactors and
metals in the supplied receptor can contribute, and their effect is purely
repulsive. Do not use waters, buffers, unrecognized ligands or a template.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import gemmi
import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from docking.refine.fender import ligand_radii


COFACTORS = frozenset(
    "HEM HEC HEA HEB HEO FAD FMN NAD NAP NAI NDP PLP PMP TPP COA SAM SAH "
    "THF B12 CBL FES SF4 F3S PQQ UQ1 MGD MPT".split()
)
BOX_POLICY = "exclude-centred-cofactor-v1"


def defines_box(points, center):
    """Recognize a residual box ligand using only the supplied receptor and box.

    Some receptor files retain a cofactor whose bounding-box midpoint or
    centroid was used to set the search center. Ignore it in the steric wall.
    Allow one unit of PDB coordinate precision when comparing CIF/SDF and PDB
    coordinates. A single ion is a receptor site, not an organic box ligand.
    """
    if center is None or len(points) < 2:
        return False
    x = np.asarray(points, dtype=float)
    midpoint = 0.5 * (x.min(0) + x.max(0))
    return any(
        np.allclose(candidate, center, rtol=0, atol=0.001)
        for candidate in (midpoint, x.mean(0))
    )


@dataclass(frozen=True)
class Wall:
    # Same fractional contact distance and stiffness as the existing rigid guard.
    contact: float = 0.75
    stiffness: float = 20.0


@dataclass
class Obstacles:
    xyz: np.ndarray
    radius: np.ndarray

    @classmethod
    def read(cls, path, chain=None, *, center=None):
        model = gemmi.read_structure(str(path))[0]
        table = Chem.GetPeriodicTable()
        points, radii = [], []
        for protein in model:
            if chain is not None and not any(r.subchain == chain for r in protein):
                continue
            for residue in protein:
                if residue.het_flag != "H" or residue.is_water():
                    continue
                known = residue.name.upper() in COFACTORS
                sites = {}
                for atom in residue:
                    element = atom.element
                    if (
                        element.atomic_number < 2
                        or atom.occ <= 0.0
                        or not (known or element.is_metal)
                    ):
                        continue
                    best = sites.get(atom.name)
                    if best is None or atom.occ > best.occ:
                        sites[atom.name] = atom
                if known and defines_box([list(a.pos) for a in sites.values()], center):
                    continue
                for atom in sites.values():
                    number = atom.element.atomic_number
                    # A coordination bond can be shorter than a van der Waals
                    # contact. Use the covalent radius on the metal side only.
                    radius = (
                        table.GetRcovalent(number)
                        if atom.element.is_metal
                        else table.GetRvdw(number)
                    )
                    if radius > 0:
                        points.append(list(atom.pos))
                        radii.append(radius)
        return cls(np.array(points, dtype=float).reshape(-1, 3), np.array(radii))

    def penalty(self, graph, xyz, rule=Wall()):
        poses, n, _ = xyz.shape
        if not len(self.radius):
            return np.zeros(poses)
        radii = ligand_radii(graph)
        if len(radii) != n or not np.isfinite(xyz).all():
            raise ValueError("Incorrect ligand positions for cofactor contacts")
        pairs = cKDTree(xyz.reshape(-1, 3)).sparse_distance_matrix(
            cKDTree(self.xyz),
            rule.contact * (radii.max() + self.radius.max()),
            output_type="ndarray",
        )
        i, j = pairs["i"], pairs["j"]
        limit = rule.contact * (radii[i % n] + self.radius[j])
        gap = np.maximum(0.0, limit - pairs["v"])
        return rule.stiffness * np.bincount(i // n, weights=gap * gap, minlength=poses)

    def merged(self, protein):
        """Append each obstacle once. The rigid guard ignores existing metal rows."""
        if not len(self.radius):
            return protein
        xyz = np.concatenate((protein.xyz, self.xyz))
        return SimpleNamespace(
            xyz=xyz,
            radius=np.r_[protein.radius, self.radius],
            metal=np.r_[protein.metal, np.zeros(len(self.radius), dtype=bool)],
            tree=cKDTree(xyz),
        )
