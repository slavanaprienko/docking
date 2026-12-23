"""Adapt prepared receptor, CCD and pose coordinates to the geometry basis."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import gemmi
import numpy as np

from fixed_dock.receptor import METALS, position, receptor_records

from ..rigid import _native
from .._prepared import prepared
from .basis import _library, compute


_HYDROGEN = frozenset(("H", "D", "T"))
_HALOGEN = frozenset(("F", "CL", "BR", "I"))
_PHENYL = frozenset(("CG", "CD1", "CD2", "CE1", "CE2", "CZ"))
_INDOLE = frozenset(("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"))
_IMIDAZOLE = frozenset(("CG", "ND1", "CD2", "CE1", "NE2"))
_PROTEIN_AROMATIC = {
    **dict.fromkeys(("PHE", "TYR", "PTR", "TYS"), _PHENYL),
    "TRP": _INDOLE,
    **dict.fromkeys(("HIS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP"), _IMIDAZOLE),
}


def _hard_role(element: str, aromatic: bool, row: np.ndarray) -> int:
    if element in METALS:
        return 7
    if row[10] > 0:
        return 5
    if row[10] < 0:
        return 6
    if element in _HALOGEN:
        return 8
    if row[8] and row[9]:
        return 4
    if row[8]:
        return 2
    if row[9]:
        return 3
    if aromatic:
        return 1
    if element == "C" and row[7]:
        return 0
    return 9


def _pose_atom_names(names) -> tuple[str, ...]:
    if isinstance(names, (str, bytes)):
        raise TypeError("names must be a sequence of CCD atom IDs")
    decoded = tuple(name.decode("utf-8") if isinstance(name, bytes) else name for name in names)
    if any(not isinstance(name, str) or not name or "\x00" in name for name in decoded):
        raise ValueError("names must contain nonempty CCD atom IDs")
    if len(set(decoded)) != len(decoded):
        raise ValueError("duplicate pose atom names")
    return decoded


def _unit(values):
    # The physics model was fitted with this cutoff for degenerate bond vectors.
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(values, norm, out=np.zeros_like(values), where=norm > 1.e-7)


@lru_cache(maxsize=4)
def _typing(library):
    # A raw ctypes handle is accepted as well as the configured rigid loader.
    if library.fixed_dock_rigid_receptor_props.argtypes is None:
        strings = ctypes.POINTER(ctypes.c_char_p)
        double = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
        library.fixed_dock_rigid_receptor_props.argtypes = [ctypes.c_size_t, strings, strings, strings, double]
        library.fixed_dock_rigid_receptor_props.restype = ctypes.c_int
        library.fixed_dock_rigid_ligand_props.argtypes = [ctypes.c_char_p, ctypes.c_size_t, strings, double]
        library.fixed_dock_rigid_ligand_props.restype = ctypes.c_int
        library.fixed_dock_rigid_error.argtypes = []
        library.fixed_dock_rigid_error.restype = ctypes.c_char_p
    return library


@dataclass(frozen=True)
class _LigandSpec:
    template: np.ndarray
    roles: np.ndarray
    bonds: tuple[tuple[int, int], ...]

    def rows(self, poses_A) -> np.ndarray:
        xyz = np.asarray(poses_A)
        if xyz.ndim == 2:
            xyz = xyz[None]
        if xyz.ndim != 3 or xyz.shape[1:] != (len(self.template), 3) or np.iscomplexobj(xyz):
            raise ValueError("poses_A must have shape (K, M, 3) or (M, 3) in the supplied atom order")
        xyz = np.asarray(xyz, dtype=np.float64)
        if not np.isfinite(xyz).all():
            raise ValueError("poses_A must contain finite coordinates")

        ligand = np.empty((*xyz.shape[:2], 11), dtype=np.float64)
        ligand[..., :3] = xyz
        ligand[..., 6:] = self.template[:, 6:]
        axes = ligand[..., 3:6]
        axes.fill(0.)
        for i, j in self.bonds:
            direction = _unit(xyz[:, i] - xyz[:, j])
            axes[:, i] += direction
            axes[:, j] -= direction
        axes[...] = _unit(axes)
        if not np.isfinite(axes).all():
            raise ValueError("poses_A produced nonfinite ligand axes")
        return ligand


def _ligand_spec(path: str | Path, names: tuple[str, ...], *, native) -> _LigandSpec:
    names = _pose_atom_names(names)
    block = gemmi.cif.read_file(str(path)).sole_block()
    atom_rows = block.find("_chem_comp_atom.", ("atom_id", "type_symbol", "?pdbx_aromatic_flag"))
    elements = {}
    aromatic = set()
    for atom in atom_rows:
        name, element = atom.str(0), atom.str(1).upper()
        if not name or not element or name in elements:
            raise ValueError(f"invalid or repeated CCD atom ID {name!r}")
        elements[name] = element
        if atom.has(2) and atom.str(2).upper() == "Y":
            aromatic.add(name)
    native_names = tuple(name for name, element in elements.items() if element not in _HYDROGEN)
    if not native_names:
        raise ValueError("CCD has no heavy atoms")
    native_order = {name: i for i, name in enumerate(native_names)}
    pose_order = {name: i for i, name in enumerate(names)}
    if native_order.keys() != pose_order.keys():
        missing = sorted(native_order.keys() - pose_order.keys())
        extra = sorted(pose_order.keys() - native_order.keys())
        raise ValueError(f"pose atom names disagree with CCD (missing={missing}, extra={extra})")

    bonds = []
    bond_rows = block.find("_chem_comp_bond.", ("atom_id_1", "atom_id_2", "value_order",
                                                "?pdbx_aromatic_flag"))
    for bond in bond_rows:
        left, right = bond.str(0), bond.str(1)
        if left not in elements or right not in elements or left == right:
            raise ValueError(f"invalid CCD bond {left!r}, {right!r}")
        if bond.str(2).upper() == "AROM" or (bond.has(3) and bond.str(3).upper() == "Y"):
            aromatic.update((left, right))
        if left in pose_order and right in pose_order:
            bonds.append((pose_order[left], pose_order[right]))

    native_rows = _native.ligand_properties(_typing(_library(native)), path, native_names)
    if not np.isfinite(native_rows).all() or np.any(native_rows[:, 6] <= 0):
        raise ValueError("native CCD properties require finite rows and positive radii")
    template = native_rows[[native_order[name] for name in names]]
    roles = np.fromiter((_hard_role(elements[name], name in aromatic, row)
                         for name, row in zip(names, template, strict=True)),
                        dtype=np.uint8, count=len(names))
    return _LigandSpec(template, roles, tuple(bonds))


@lru_cache(maxsize=4)
def _protein_reader(library):
    def read(path, chain):
        return _protein_rows(path, native=library, chain=chain)
    return read


def _protein_rows(path: str | Path, *, native, chain=None):
    records, _ = receptor_records(path, chain)
    records = [(residue, site) for residue, site in records if site[1].upper() not in _HYDROGEN]
    if not records:
        raise ValueError("receptor has no heavy atoms")
    names = tuple(site[2] for _, site in records)
    elements = tuple(site[1].upper() for _, site in records)
    identities = tuple(residue.residue for residue, _ in records)
    xyz = np.array([position(site) for _, site in records], dtype=np.float64)
    protein = _native.receptor_properties(_typing(_library(native)), names, elements, identities, xyz)
    if not np.isfinite(protein).all() or np.any(protein[:, 6] <= 0):
        raise ValueError("native receptor properties require finite rows and positive radii")
    p_types = np.empty(len(records), dtype=np.uint8)
    residues = np.empty(len(records), dtype=np.int32)
    atom_info = []
    ids = {}
    for i, (residue, site) in enumerate(records):
        name, element = site[2], elements[i]
        aromatic = name in _PROTEIN_AROMATIC.get(residue.residue.upper(), ())
        p_types[i] = _hard_role(element, aromatic, protein[i])
        residue_id = ids.setdefault((residue.kind, residue.site_id), len(ids))
        residues[i] = residue_id
        atom_info.append(dict(author_chain=residue.auth_chain, sequence=residue.auth_seq or residue.label_seq,
                              insertion=residue.insertion, residue=residue.residue, name=name,
                              label_chain=residue.label_chain, label_sequence=residue.label_seq,
                              element=element, kind=residue.kind, residue_id=residue_id))
    return protein, p_types, residues, tuple(atom_info)


@dataclass(frozen=True)
class Encoded:
    protein: np.ndarray
    ligand: np.ndarray
    p_types: np.ndarray
    l_types: np.ndarray
    residues: np.ndarray
    atom_info: tuple[dict[str, str | int], ...]
    names: tuple[str, ...]
    _spec: _LigandSpec = field(repr=False)
    _native: object = field(repr=False, compare=False)

    def matrix(self) -> np.ndarray:
        return compute(self.protein, self.ligand, self.p_types, self.l_types, self.residues, native=self._native)

    def with_poses(self, poses_A) -> Encoded:
        """Reuse receptor rows and ligand typing with coordinates in ``names`` order."""
        return replace(self, ligand=self._spec.rows(poses_A))


def encode(receptor_path: str | Path, ligand_ccd_path: str | Path, names, xyz, *, native, chain=None) -> Encoded:
    """Type a prepared receptor and a batch of poses for one CCD component.

    ``names`` is a permutation of the CCD's heavy atom names and specifies the
    order of the pose coordinates. Coordinates stay in the supplied frame.
    Protein ``atom_info`` preserves original author and label identifiers.
    Set ``chain`` to select one receptor label chain.
    """
    names = _pose_atom_names(names)
    library = _library(native)
    spec = _ligand_spec(ligand_ccd_path, names, native=library)
    ligand = spec.rows(xyz)
    protein, p_types, residues, atom_info = prepared(_protein_reader(library), receptor_path, chain)
    return Encoded(protein, ligand, p_types, spec.roles, residues, atom_info, names, spec, library)
