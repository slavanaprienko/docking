"""Fast per-heavy-atom receptor context for packed and live poses."""

from collections import defaultdict
from ctypes import c_int, c_size_t, c_void_p
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..refine.rigid import _native
from ..refine.choice import (
    _environment as _choice,
    _site_geometry as _geometry,
    _site_inputs as _inputs,
)

NAMES = _choice.FEATURE_NAMES
EXTENSION_NAMES = (
    "distinct_residue_3p5A",
    "distinct_residue_5A",
    "second_residue_nearest_A",
    "largest_residue_shell_mass",
    "effective_residue_shell_count",
    "sidechain_donor_pair_mass_unique_residue",
    "sidechain_acceptor_pair_mass_unique_residue",
    "polar_pair_mass_unique_residue",
    "metal_coord_mass_unique_residue",
    "largest_residue_hydrophobic_mass",
    "largest_residue_atom_overlap_A",
    "largest_residue_backbone_shell_mass",
    "largest_residue_sidechain_shell_mass",
)
_CONTACT_START = len(_inputs.CHEMISTRY_NAMES) + len(_choice.LIGAND_CONTEXT_NAMES)
_CONTACT_END = len(NAMES) - len(_choice.AROMATIC_NAMES)
assert _CONTACT_END - _CONTACT_START == 117


def _numeric(x, label):
    array = np.asarray(x)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{label} must contain real numeric values")
    array = np.require(array, dtype=np.float64, requirements=("C", "A"))
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must contain finite values")
    return array


def _coordinates(x, label):
    array = _numeric(x, label)
    if array.size and np.max(np.abs(array)) > 1e12:
        raise ValueError(f"{label} exceeds the supported coordinate range in Å")
    return array


def _reorder_ligand(ligand, names):
    if tuple(names) == ligand.atom_names:
        return ligand
    original = {name: i for i, name in enumerate(ligand.atom_names)}
    if len(original) != len(names) or set(original) != set(names):
        raise ValueError("Ligand CIF and pose heavy atom names do not match")
    order = np.array([original[name] for name in names], dtype=np.intp)
    inverse = np.argsort(order)
    return replace(
        ligand,
        atom_names=tuple(names),
        edges=inverse[ligand.edges],
        rings=tuple(inverse[r] for r in ligand.rings),
        description=ligand.description[order],
        classes=tuple(ligand.classes[j] for j in order),
        donor=ligand.donor[order],
        acceptor=ligand.acceptor[order],
        hydrophobic=ligand.hydrophobic[order],
        lone_pair=ligand.lone_pair[order],
        exclude_local=ligand.exclude_local[np.ix_(order, order)],
        hydrogen_owner=inverse[ligand.hydrogen_owner],
    )


def _receptor_from_packed(env):
    xyz = _coordinates(env["p"], "receptor positions")
    ids = np.asarray(env["ids"])
    kinds = np.asarray(env["kinds"]).astype(str)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
        raise ValueError("Packed receptor positions must have shape [protein atoms, 3]")
    if (
        ids.shape != (len(xyz),)
        or ids.dtype.kind not in "iu"
        or kinds.shape != ids.shape
    ):
        raise ValueError("Missing or malformed packed residue IDs and kinds")
    grouped = defaultdict(list)
    for res, kind, position in zip(ids, kinds, xyz, strict=True):
        names = kind.split("|")
        if len(names) != 3 or not all(names):
            raise ValueError("Packed kind values must use RES|ATOM|ELEMENT")
        code, name, element = (x.upper() for x in names)
        grouped[int(res)].append((code, name, element, position))
    groups = {}
    previous = None
    segment = 0
    for res, atoms in sorted(grouped.items()):
        if previous is None or res != previous + 1:
            segment += 1
        previous = res
        code = atoms[0][0]
        if any(record[0] != code for record in atoms):
            raise ValueError("Packed residue ID has multiple residue codes")
        if len({record[1] for record in atoms}) != len(atoms):
            raise ValueError("Packed residue has duplicate atom names")
        groups[str(segment), str(res), "", code] = [
            ("", 1.0, name, element, position) for _, name, element, position in atoms
        ]
    return _inputs.Receptor.from_groups(groups)


@lru_cache(maxsize=1)
def _library():
    call = _native.library().fixed_dock_contest_contacts
    call.argtypes = [
        c_size_t,
        c_void_p,
        c_void_p,
        c_size_t,
        c_size_t,
        c_void_p,
        c_size_t,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
    ]
    call.restype = c_int
    return call


def _native_receptor(rec):
    _, ids = np.unique(rec.residue_index, return_inverse=True)
    bits = rec.types.astype(np.uint16) @ (2 ** np.arange(12, dtype=np.uint16))
    packed = np.column_stack(
        (
            rec.axes,
            rec.normal,
            rec.hydrogen.reshape(len(rec.xyz), 9),
            rec.degree,
            rec.lone_pair,
            rec.radius,
            rec.charge,
            rec.donor,
            rec.acceptor,
            rec.backbone,
            rec.metal,
            rec.hydrophobic,
            rec.h_donor,
            rec.h_acceptor,
            rec.burial,
            rec.residue,
            ids,
            bits,
        )
    )
    if packed.shape != (len(rec.xyz), 30) or not np.isfinite(packed).all():
        raise ValueError("Receptor preparation produced an invalid contact table")
    return np.ascontiguousarray(packed, dtype=np.float64), len(np.unique(ids))


@dataclass
class Prepared:
    receptor: object
    ligand: object
    receptor_source: str
    ligand_source: str

    def __post_init__(self):
        self._rxyz = _coordinates(self.receptor.xyz, "prepared receptor positions")
        self._rmeta, self._nres = _native_receptor(self.receptor)
        lig = self.ligand
        desc = lig.description
        lookup = _choice.FEATURE_INDEX
        self._lmeta = np.ascontiguousarray(
            np.column_stack(
                (
                    desc[:, lookup["heavy_degree"]],
                    lig.lone_pair,
                    desc[:, lookup["vdw_radius_A"]],
                    desc[:, lookup["formal_charge"]],
                    lig.donor,
                    lig.acceptor,
                    lig.hydrophobic,
                )
            ),
            dtype=np.float64,
        )

    def _positions(self, xyz):
        x = _coordinates(xyz, "pose positions")
        if x.ndim != 3 or x.shape[1:] != (len(self.ligand.atom_names), 3):
            raise ValueError(
                "Pose positions must have shape [poses, ligand heavy atoms, 3]"
            )
        return x

    def oracle(self, xyz, *, quantize=True):
        """Frozen vectorized reference for this prepared receptor and ligand."""
        x = _choice.AtomEnvironment(self.receptor, self.ligand).transform(
            self._positions(xyz)
        )
        return x.astype(np.float16).astype(np.float32) if quantize else x

    def transform(self, xyz, *, extensions=False, quantize=True, batch_size=24):
        """Score heavy-only poses and optionally produce a separate residue tensor."""
        x = self._positions(xyz)
        if not isinstance(batch_size, int) or not 1 <= batch_size <= 128:
            raise ValueError("batch_size must be an integer from 1 to 128")
        out = np.empty((*x.shape[:2], len(NAMES)), dtype=np.float32)
        detail = (
            np.empty((*x.shape[:2], len(EXTENSION_NAMES)), dtype=np.float32)
            if extensions
            else None
        )
        if len(x) == 0:
            return (out, detail) if extensions else out
        ligand = self.ligand
        contacts = _library()
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            pos = x[start:stop]
            center, normal, by_atom = _geometry.ring_geometry(pos, ligand.rings)
            axis, _, confidence = _geometry.bond_axes(pos, ligand.edges)
            hydrogen = ligand.h_axes(pos, None)
            internal = _choice.internal_context(
                ligand, pos, confidence, by_atom, hydrogen
            )
            geom = np.ascontiguousarray(np.concatenate((axis, by_atom), axis=-1))
            middle = np.empty(
                (*pos.shape[:2], _CONTACT_END - _CONTACT_START), dtype=np.float32
            )
            ext = detail[start:stop].ctypes.data if extensions else None
            if contacts(
                len(self._rxyz),
                self._rxyz.ctypes.data,
                self._rmeta.ctypes.data,
                self._nres,
                len(ligand.atom_names),
                self._lmeta.ctypes.data,
                len(pos),
                pos.ctypes.data,
                geom.ctypes.data,
                middle.ctypes.data,
                ext,
            ):
                raise RuntimeError("C++ contact accumulator failed")
            out[start:stop, :, : len(_inputs.CHEMISTRY_NAMES)] = ligand.description
            out[start:stop, :, len(_inputs.CHEMISTRY_NAMES) : _CONTACT_START] = internal
            out[start:stop, :, _CONTACT_START:_CONTACT_END] = middle
            out[start:stop, :, _CONTACT_END:] = _choice.aromatic_environment(
                ligand, self.receptor, pos, center, normal
            )
        if quantize:
            out = out.astype(np.float16).astype(np.float32)
        return (out, detail) if extensions else out


def encode_extended(mol, env, xyz):
    ligand = _reorder_ligand(
        _inputs.Ligand.from_ccd(Path(env["ligand_cif"])), tuple(mol.names)
    )
    receptor = _receptor_from_packed(env)
    return Prepared(receptor, ligand, "reconstructed", "ligand_cif").transform(
        xyz, extensions=True
    )
