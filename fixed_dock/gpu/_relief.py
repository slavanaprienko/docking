"""Fixed-frame atomwise scalar and vector features for rigid refinement."""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..refine.rigid import _native as _legacy

LEGACY_SCALAR_NAMES = _legacy.SCALAR_NAMES
LEGACY_VECTOR_NAMES = _legacy.VECTOR_NAMES
_RELIEF_NAMES = (
    "backbone_pressure",
    "sidechain_pressure",
    "packing_pull",
    "donor_seek",
    "acceptor_seek",
    "charge_relax",
    "buried_polar_escape",
)
SCALAR_NAMES = (
    *LEGACY_SCALAR_NAMES,
    *_RELIEF_NAMES,
    "donor_satisfaction",
    "acceptor_satisfaction",
    "ligand_polar_burial",
    "bond_anisotropy",
)
VECTOR_NAMES = (
    *LEGACY_VECTOR_NAMES,
    *_RELIEF_NAMES,
    "bond_axis_relief",
    "bond_lateral_relief",
    "bond_moment_relief",
)

__all__ = (
    "encode",
    "prepare",
    "Features",
    "Prepared",
    "SCALAR_NAMES",
    "VECTOR_NAMES",
    "LEGACY_SCALAR_NAMES",
    "LEGACY_VECTOR_NAMES",
)

_BACKBONE = frozenset({("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("OXT", "O")})
_METALS = frozenset(
    "LI NA K RB CS MG CA SR BA V CR MN FE CO NI CU ZN MO CD W HG".split()
)
_MAX_COORDINATE = 1.0e9
_MAX_FLOAT32 = np.finfo(np.float32).max
_GAP = LEGACY_SCALAR_NAMES.index("closest_gap")


@dataclass(frozen=True, slots=True)
class Features:
    scalar: np.ndarray
    vector: np.ndarray

    @property
    def closest_gap(self):
        return self.scalar[..., _GAP]

    @property
    def legacy_scalar(self):
        return self.scalar[..., : len(LEGACY_SCALAR_NAMES)]

    @property
    def legacy_vector(self):
        return self.vector[..., : len(LEGACY_VECTOR_NAMES), :]


def _real(value, shape, name):
    array = np.asarray(value)
    if (
        array.dtype.kind not in "biuf"
        or array.ndim != len(shape)
        or any(
            size is not None and length != size
            for length, size in zip(array.shape, shape)
        )
    ):
        raise ValueError(f"{name} requires a real array of shape {shape}")
    array = np.ascontiguousarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _coordinates(value, shape, name):
    array = _real(value, shape, name)
    if np.any(np.abs(array) > _MAX_COORDINATE):
        raise ValueError(f"{name} exceeds the supported Cartesian coordinate range")
    return array


def _properties(value, count, receptor):
    name = "properties" if receptor else "l_props"
    array = _real(value, (count, 8 if receptor else 5), name)
    settings = array[:, -5:]
    if (
        np.any((settings[:, 0] <= 0.0) | (settings[:, 0] > 3.0))
        or np.any((settings[:, 1:4] < 0.0) | (settings[:, 1:4] > 1.0))
        or np.any(np.abs(array) > _MAX_FLOAT32)
    ):
        raise ValueError(f"{name} has out-of-range radius, chemistry or axis values")
    return array


def _role(value, count, name):
    array = np.asarray(value)
    if (
        array.shape != (count,)
        or array.dtype.kind not in "iu"
        or np.any((array < 0) | (array > 9))
    ):
        raise ValueError(f"{name} requires {count} integer roles in [0,9]")
    return array


def _flags(env, count):
    flags = np.zeros(count, dtype=np.uint8)
    if "kinds" in env:
        kinds = np.asarray(env["kinds"])
        if kinds.shape != (count,) or kinds.dtype.kind not in "USO":
            raise ValueError("kinds requires a receptor-length string array")
        for i, item in enumerate(kinds):
            if isinstance(item, bytes):
                item = item.decode("ascii")
            if not isinstance(item, str):
                raise ValueError("kinds requires RES|ATOM|ELEMENT strings")
            fields = item.upper().split("|")
            if len(fields) != 3 or not all(fields):
                raise ValueError("kinds requires RES|ATOM|ELEMENT strings")
            _, name, element = fields
            if (name, element) in _BACKBONE:
                flags[i] |= 1
            if element in _METALS:
                flags[i] |= 2
    if "roles" in env:
        flags[_role(env["roles"], count, "roles") == 7] |= 2
    return flags


def _bonds(value, count):
    array = np.asarray(value)
    if (
        array.ndim != 2
        or array.shape[1] != 2
        or array.dtype.kind not in "iu"
        or np.any(array < 0)
        or np.any(array >= count)
        or np.any(array[:, 0] == array[:, 1])
    ):
        raise ValueError("mol.bonds requires valid heavy-atom undirected edges")
    edges = np.sort(np.ascontiguousarray(array, dtype=np.int32), axis=1)
    if len(edges) != len(np.unique(edges, axis=0)):
        raise ValueError("mol.bonds contains duplicate undirected edges")
    return edges


def _unit(xyz):
    norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    return np.divide(xyz, norm, out=np.zeros_like(xyz), where=norm > 1.0e-8)


def _ligand_rows(xyz, props, edges):
    # Match the public rigid encoder's double-precision distinct-bond directions.
    rows = np.empty((*xyz.shape[:-1], 11), dtype=np.float64)
    rows[..., :3] = xyz
    if len(edges):
        outward = np.zeros_like(xyz)
        i, j = edges.T
        vectors = _unit(xyz[:, i] - xyz[:, j])
        axes, vectors = np.moveaxis(outward, 1, 0), np.moveaxis(vectors, 1, 0)
        np.add.at(axes, i, vectors)
        np.add.at(axes, j, -vectors)
        rows[..., 3:6] = _unit(outward)
    else:
        rows[..., 3:6] = 0.0
    rows[..., 6:] = props
    return rows


@lru_cache(maxsize=1)
def _library():
    lib = _legacy.library()

    def array(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")

    lib.fixed_dock_contest_relief.argtypes = [
        array(np.float64),
        array(np.uint8),
        ct.c_size_t,
        array(np.float64),
        ct.c_size_t,
        ct.c_size_t,
        array(np.int32),
        ct.c_size_t,
        array(np.float32),
        array(np.float32),
    ]
    lib.fixed_dock_contest_relief.restype = ct.c_int
    return lib


@dataclass(frozen=True, slots=True)
class Prepared:
    names: tuple[str, ...]
    _protein: np.ndarray
    _flags: np.ndarray
    _props: np.ndarray
    _bonds: np.ndarray

    def encode(self, xyz, *, basis="full"):
        """Encode poses whose final two axes follow this ligand's heavy-name order."""
        if basis not in ("full", "legacy"):
            raise ValueError("basis must be 'full' or 'legacy'")
        xyz = _coordinates(xyz, (None, len(self.names), 3), "xyz")
        count, atoms = xyz.shape[:2]
        full = basis == "full"
        scalar_names = SCALAR_NAMES if full else LEGACY_SCALAR_NAMES
        vector_names = VECTOR_NAMES if full else LEGACY_VECTOR_NAMES
        out = Features(
            np.empty((count, atoms, len(scalar_names)), dtype=np.float32),
            np.empty((count, atoms, len(vector_names), 3), dtype=np.float32),
        )
        # Bound scratch space from the legacy prefix and ligand row construction.
        batch = max(1, 16384 // atoms)
        for start in range(0, count, batch):
            part = slice(start, start + batch)
            rows = _ligand_rows(xyz[part], self._props, self._bonds)
            scalars, vectors = _legacy.features(_legacy.library(), self._protein, rows)
            out.legacy_scalar[part] = scalars
            out.legacy_vector[part] = vectors
            if full:
                scalar, vector = out.scalar[part], out.vector[part]
                status = _library().fixed_dock_contest_relief(
                    self._protein,
                    self._flags,
                    len(self._protein),
                    rows,
                    len(rows),
                    atoms,
                    self._bonds,
                    len(self._bonds),
                    scalar,
                    vector,
                )
                if status != 0:
                    raise RuntimeError(
                        f"Native rigid vector encoding failed with status {status}"
                    )
                if not np.isfinite(scalar).all() or not np.isfinite(vector).all():
                    raise ValueError("Rigid vector feature overflow")
        return out


def prepare(mol, env):
    """Validate a heavy-ligand encoding and receptor table for repeated use."""
    names = tuple(mol.names)
    if (
        not names
        or len(names) > np.iinfo(np.int32).max
        or not all(isinstance(name, str) and name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("mol.names requires unique nonempty heavy CCD atom names")
    if "l_names" in env and tuple(env["l_names"]) != names:
        raise ValueError("env ligand name order does not match mol.names")
    edges = _bonds(mol.bonds, len(names))
    p = _coordinates(env["p"], (None, 3), "p")
    protein = np.concatenate((p, _properties(env["properties"], len(p), True)), axis=1)
    flags = _flags(env, len(p))
    if "l_roles" in env:
        _role(env["l_roles"], len(names), "l_roles")
    if "l_props" in env:
        props = _properties(env["l_props"], len(names), False).copy()
    else:
        from ._ligand import NAMES

        columns = (
            "native_radius_over_2",
            "native_hydrophobic",
            "native_donor",
            "native_acceptor",
            "native_charge",
        )
        packed = _real(mol.features, (len(names), len(NAMES)), "mol.features")
        props = packed[:, [NAMES.index(column) for column in columns]].copy(order="C")
        props[:, 0] *= 2.0
        props = _properties(props, len(names), False)
    for array in (protein, flags, props, edges):
        array.setflags(write=False)
    return Prepared(names, protein, flags, props, edges)


def encode(mol, env, xyz, *, basis="full"):
    """Return Features whose axes are pose, ligand heavy atom, channel[, Cartesian]."""
    return prepare(mol, env).encode(xyz, basis=basis)
