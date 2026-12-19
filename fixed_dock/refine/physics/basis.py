"""Continuous receptor–ligand features on fixed typed atom rows."""

from __future__ import annotations

import ctypes
from functools import lru_cache

import numpy as np

from ..rigid import _native


ROLES = ("aliphatic", "aromatic", "donor", "acceptor", "dual", "plus", "minus", "metal", "halogen", "other")
_RADIAL = ("soft_overlap", "gaussian_m0_75", "gaussian_m0_20", "gaussian_p0_40",
           "gaussian_p1_10", "gaussian_p2_00")
_POLAR = ("donor_compatible", "acceptor_compatible", "donor_aligned", "acceptor_aligned",
          "donor_conflict", "acceptor_conflict", "donor_saturated", "acceptor_saturated",
          "donor_cross_residue_competition", "acceptor_cross_residue_competition")
_BURIAL = ("density", "polar_density", "hydrophobic_density", "uncompensated_donor",
           "uncompensated_acceptor", "uncompensated_charge")
_ANGULAR = ("packing_dipole", "packing_quadrupole", "packing_cancellation",
            "packing_cross_residue_mass", "packing_cross_residue_opposition",
            "packing_cross_residue_alignment", "polar_dipole", "polar_cancellation",
            "polar_cross_residue_opposition", "hydrophobic_dipole",
            "hydrophobic_cross_residue_opposition", "polar_hydrophobic_cross_residue_opposition",
            "polar_hydrophobic_cross_residue_alignment")

_RADIAL_NAMES = tuple(f"radial.{ligand}.{protein}.{term}" for ligand in ROLES
                      for protein in ROLES for term in _RADIAL)
_LIGAND_FAMILIES = (("polar", _POLAR), ("burial", _BURIAL), ("angular", _ANGULAR))
NAMES = _RADIAL_NAMES + tuple(f"{family}.{ligand}.{term}" for family, terms in _LIGAND_FAMILIES
                              for ligand in ROLES for term in terms)
FAMILIES = ("radial",) * len(_RADIAL_NAMES) + tuple(
    family for family, terms in _LIGAND_FAMILIES for _ in range(len(ROLES) * len(terms))
)


def _library(native) -> ctypes.CDLL:
    return native if isinstance(native, ctypes.CDLL) else _native.library(native)


@lru_cache(maxsize=4)
def _configure(library):
    try:
        count = library.fixed_dock_physics_feature_count
        compute = library.fixed_dock_physics_compute
    except AttributeError as error:
        raise ValueError("The Fixed Dock rigid library does not provide the physics basis") from error
    pointer = ctypes.c_void_p
    size = ctypes.c_size_t
    count.argtypes = []
    count.restype = size
    compute.argtypes = [pointer, size, pointer, size, size, pointer, pointer, pointer, size, pointer]
    compute.restype = ctypes.c_int
    if count() != len(NAMES):
        raise ValueError("The Fixed Dock physics basis has a different feature count")
    return compute


def _rows(values, ndim, name):
    rows = np.asarray(values)
    if rows.ndim != ndim or rows.shape[-1] != 11 or np.iscomplexobj(rows):
        raise ValueError(f"{name} must have {ndim} dimensions and 11 real-valued columns")
    rows = np.require(rows, dtype=np.float64, requirements=("A", "C"))
    if not np.isfinite(rows).all():
        raise ValueError(f"{name} rows must be finite")
    return rows


def _integer_vector(values, length, name):
    vector = np.asarray(values)
    if vector.shape != (length,) or (vector.size and vector.dtype.kind not in "iu"):
        raise ValueError(f"{name} must contain {length} integer labels")
    return vector


def _roles(values, length, name):
    labels = _integer_vector(values, length, name)
    if np.any(labels < 0) or np.any(labels >= len(ROLES)):
        raise ValueError(f"{name} role labels must be in [0, 9]")
    return np.require(labels, dtype=np.uint8, requirements=("A", "C"))


def compute(protein, ligand, p_types, l_types, residues, *, native):
    """Return finite float64 features in the order of ``NAMES``.

    Each atom row contains xyz, polar axis xyz, van der Waals radius,
    hydrophobic, donor, acceptor and formal charge. Protein shape is (N, 11)
    and ligand shape is (K, M, 11). Hard roles have shape (N,) and (M,).
    The output has shape (K, 890). Equal residue IDs identify protein atoms
    from the same residue. Pass the loaded rigid library or its path as ``native``.
    """
    protein = _rows(protein, 2, "protein")
    ligand = _rows(ligand, 3, "ligand")
    n = len(protein)
    k, m, _ = ligand.shape
    p_types = _roles(p_types, n, "p_types")
    l_types = _roles(l_types, m, "l_types")
    ids = _integer_vector(residues, n, "residues")
    features = np.zeros((k, len(NAMES)), dtype=np.float64)
    if n and k and m:
        unique, inverse = np.unique(ids, return_inverse=True)
        if len(unique) > np.iinfo(np.uint32).max:
            raise ValueError("too many distinct residue IDs")
        indices = np.require(inverse, dtype=np.uint32, requirements=("A", "C"))
        kernel = _configure(_library(native))
        code = kernel(protein.ctypes.data, n, ligand.ctypes.data, k, m, p_types.ctypes.data,
                      l_types.ctypes.data, indices.ctypes.data, len(unique), features.ctypes.data)
        if code == 1:
            raise MemoryError("failed to allocate geometry basis workspace")
        if code:
            raise RuntimeError("native geometry basis failed")
        if not np.isfinite(features).all():
            raise ValueError("geometry basis produced nonfinite features")
    return features
