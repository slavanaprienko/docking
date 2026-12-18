"""Interface to native Fixed Dock atom typing and directional features."""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import sys

import numpy as np

CHANNELS = ("all", "carbon_like_pair", "polar_pair", "hbond", "polar_apolar_mismatch",
            "opposite_charge", "like_charge", "buried_unsatisfied_partner")
GAP_CENTERS = (-.55, .10, .95, 2.20)
CONTACT_NAMES = tuple(f"{channel}_gap_{gap:+.2f}" for channel in CHANNELS for gap in GAP_CENTERS)
SCALAR_NAMES = (*CONTACT_NAMES, "radius", "hydrophobic", "donor", "acceptor", "charge", "closest_gap")
VECTOR_NAMES = (*CONTACT_NAMES, "axis", "nearest", "away_from_clash")


def native_path(explicit=None, binary=None):
    """Find the library for both the CLI and the Python API."""
    override = explicit if explicit is not None else os.environ.get("FIXED_DOCK_RIGID_LIBRARY")
    if override:
        path = Path(override).resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"Expected a library file at {path}")
        return path
    name = {"darwin": "libfixed-dock-rigid.dylib",
            "win32": "fixed-dock-rigid.dll"}.get(sys.platform, "libfixed-dock-rigid.so")
    module = Path(__file__).resolve()
    directories = []
    if binary is not None:
        parent = Path(binary).resolve().parent
        directories.extend((parent, parent.parent / "lib"))
    directories.extend((module.parents[3] / "build", module.parent))
    for directory in directories:
        path = directory / name
        if path.is_file():
            return path.resolve()
    raise ValueError("Build with -DFIXED_DOCK_BUILD_POSE_REFINER=ON or set FIXED_DOCK_RIGID_LIBRARY")


def library(path=None):
    """Open the configured library, checkout build, or module-local copy."""
    return _library(native_path(path))


@lru_cache(maxsize=4)
def _library(path):
    lib = ct.CDLL(str(path))
    lib.fixed_dock_rigid_abi.argtypes = []
    lib.fixed_dock_rigid_abi.restype = ct.c_int
    if lib.fixed_dock_rigid_abi() != 1:
        raise ValueError("Unsupported Fixed Dock rigid library ABI")
    double = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    single = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
    strings = ct.POINTER(ct.c_char_p)
    lib.fixed_dock_rigid_directions.argtypes = [double, ct.c_size_t, double, ct.c_size_t,
                                               single, single]
    lib.fixed_dock_rigid_directions.restype = ct.c_int
    lib.fixed_dock_rigid_receptor_props.argtypes = [ct.c_size_t, strings, strings, strings, double]
    lib.fixed_dock_rigid_receptor_props.restype = ct.c_int
    lib.fixed_dock_rigid_ligand_props.argtypes = [ct.c_char_p, ct.c_size_t, strings, double]
    lib.fixed_dock_rigid_ligand_props.restype = ct.c_int
    lib.fixed_dock_rigid_error.argtypes = []
    lib.fixed_dock_rigid_error.restype = ct.c_char_p
    return lib


def _strings(values):
    encoded = [value.encode("utf-8") for value in values]
    if not all(value and b"\0" not in value for value in encoded):
        raise ValueError("Expected nonempty atom identities without embedded NULs")
    return (ct.c_char_p * len(encoded))(*encoded)


def _check(lib, status):
    if status:
        raise ValueError(lib.fixed_dock_rigid_error().decode("utf-8", errors="replace"))


def receptor_properties(lib, names, elements, residues, xyz):
    rows = np.zeros((len(names), 11), dtype=np.float64)
    rows[:, :3] = xyz
    if len(names) != len(elements) or len(names) != len(residues):
        raise ValueError("Receptor atom columns must have the same length")
    _check(lib, lib.fixed_dock_rigid_receptor_props(len(rows), _strings(names),
                                                  _strings(elements), _strings(residues), rows))
    return rows


def ligand_properties(lib, path, names):
    rows = np.zeros((len(names), 11), dtype=np.float64)
    filename = os.fsencode(path)
    if b"\0" in filename:
        raise ValueError("Invalid CCD path")
    _check(lib, lib.fixed_dock_rigid_ligand_props(filename, len(rows), _strings(names), rows))
    return rows


def _rows(value, axes, label):
    obj = np.asarray(value)
    if obj.dtype.kind not in "biuf" or obj.ndim != axes or obj.shape[-1] != 11:
        raise ValueError(f"{label} requires real atom rows of width 11")
    array = np.require(obj, dtype=np.float64, requirements=("C", "A"))
    limit = np.finfo(np.float32).max
    if (not np.isfinite(array).all() or np.any(array[..., 6] <= 0)
            or np.any(array[..., 6] > 3) or np.any(array[..., 7:10] < 0)
            or np.any(array[..., 7:10] > 1)
            or np.any(np.abs(array[..., 3:6]) > limit)
            or np.any(np.abs(array[..., 10]) > limit)):
        raise ValueError(f"{label} has nonfinite or out-of-range atom properties")
    return array


def features(lib, receptor, poses):
    """Return float32 scalars and equivariant vectors in ligand atom order."""
    receptor = _rows(receptor, 2, "Receptor")
    poses = _rows(poses, 3, "Poses")
    count, atoms, _ = poses.shape
    scalar = np.empty((count, atoms, len(SCALAR_NAMES)), dtype=np.float32)
    vector = np.empty((count, atoms, len(VECTOR_NAMES), 3), dtype=np.float32)
    if not len(receptor) or not count or not atoms:
        raise ValueError("Expected nonempty receptor and poses for rigid features")
    if lib.fixed_dock_rigid_directions(receptor, len(receptor), poses, count * atoms, scalar, vector):
        raise RuntimeError("Native rigid feature calculation failed")
    if not np.isfinite(scalar).all() or not np.isfinite(vector).all():
        raise ValueError("Direction feature overflow")
    return scalar, vector
