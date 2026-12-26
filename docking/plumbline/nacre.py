"""Nacre estimates changes in solvent-accessible area on both binding partners.

Each patch is one of 64 samples on a sphere inflated by a solvent probe. A
bit mask holds the union of patches shadowed by neighbors on the same molecule.
Only patches exposed in the isolated partner can be buried on binding. The
last two terms count exposed sites near the opposite surface. They measure
where water could fit, without assuming that a water molecule is present.
"""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from .basis import Terms
from docking.refine.rigid._native import library


@dataclass(frozen=True)
class Solvent:
    radius: float = 1.40
    margin: float = 0.50


GROUPS = ("alkyl", "aryl", "donor", "acceptor", "both", "cation", "anion", "other")
COLUMNS = ("buried", "enclosed", "compatible", "shared", "gap", "wet")
NAMES = tuple(
    f"nacre.{partner}.{atom}.{measure}"
    for partner in ("ligand", "receptor")
    for atom in GROUPS
    for measure in COLUMNS
)


def retained(name):
    return not (name.startswith("caravel.") and name.endswith(".6.30"))


@lru_cache(maxsize=4)
def _kernel(lib, direct, paired):
    if paired:
        f = lib.docking_meniscus
    else:
        f = lib.docking_cove if direct else lib.docking_nacre
    floats = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    flags = np.ctypeslib.ndpointer(dtype=np.uint8, flags=("C_CONTIGUOUS", "ALIGNED"))
    f.argtypes = [ct.c_size_t] * 3 + [floats, flags, floats, flags, ct.c_double, floats]
    f.restype = ct.c_int
    return f


def _frame(xyz):
    # Use a common receptor-defined frame so a rotation of the whole complex
    # cannot silently rotate the integration grid relative to the pocket.
    z = xyz - xyz[0]
    first = np.flatnonzero(np.linalg.norm(z, axis=1) > 0.5)
    if not len(first):
        return np.eye(3)
    a = z[first[0]] / np.linalg.norm(z[first[0]])
    crossed = np.cross(a, z)
    second = np.flatnonzero(np.linalg.norm(crossed, axis=1) > 0.5)
    if not len(second):
        return np.eye(3)
    c = crossed[second[0]] / np.linalg.norm(crossed[second[0]])
    return np.stack([a, np.cross(c, a), c], axis=1)


def _attributes(rows, roles):
    if roles.shape != (len(rows),) or np.any((roles < 0) | (roles > 9)):
        raise ValueError("Invalid atom roles")
    types = np.array([0, 1, 2, 3, 4, 5, 6, 7, 7, 7], dtype=np.uint8)[roles]
    flags = np.zeros_like(types)
    for k, bit in enumerate(
        (
            rows[:, 7] > 0,
            rows[:, 8] > 0,
            rows[:, 9] > 0,
            rows[:, 10] > 0,
            rows[:, 10] < 0,
        )
    ):
        flags += bit.astype(np.uint8) << k
    return np.column_stack((types, flags))


def areas(encoded, *, native=None, rule=Solvent()):
    """Approximate areas in square Ångströms before ligand size normalization."""
    return surface(encoded, native=native, radius=rule.radius, margin=rule.margin)


def surface(encoded, *, native, radius, margin, direct=False, paired=False):
    """Evaluate all surface kernels in the same receptor frame."""
    rec, ligand = encoded.protein, encoded.ligand
    if (
        rec.ndim != 2
        or rec.shape[-1] != 11
        or ligand.ndim != 3
        or ligand.shape[-1] != 11
        or min(*rec.shape, *ligand.shape) < 1
        or not np.isfinite(rec).all()
        or not np.isfinite(ligand).all()
        or np.any(rec[:, 6] <= 0.0)
        or np.any(ligand[..., 6] <= 0.0)
        or not (radius == 0 if direct else 0 < radius < 10)
        or not 0 <= margin < 10
        or (direct and margin == 0)
        or (paired and not direct)
    ):
        raise ValueError("Invalid surface geometry")
    count, atoms = ligand.shape[:2]
    axes = _frame(rec[:, :3])
    origin = rec[0, :3]
    x = np.empty((count, atoms, 4))
    x[..., :3] = (ligand[..., :3] - origin) @ axes
    x[..., 3] = ligand[..., 6] + radius
    r = np.empty((len(rec), 4))
    r[:, :3] = (rec[:, :3] - origin) @ axes
    r[:, 3] = rec[:, 6] + radius
    # Keep all potentially contacted receptor atoms and their own occluders.
    reach = 3.0 * r[:, 3].max() + x[..., 3].max() + margin
    low, high = x[..., :3].min((0, 1)) - reach, x[..., :3].max((0, 1)) + reach
    keep = ((r[:, :3] >= low) & (r[:, :3] <= high)).all(1)
    raw = np.zeros((count, len(NAMES) + (len(GROUPS) ** 2 if paired else 0)))
    if not keep.any():
        return raw
    ri = _attributes(rec, encoded.p_types)
    li = _attributes(ligand[0], encoded.l_types)
    kernel = _kernel(library() if native is None else native, direct, paired)
    if kernel(int(keep.sum()), count, atoms, r[keep], ri[keep], x, li, margin, raw):
        raise ValueError("Could not compute interfacial surface")
    if not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("Invalid exposed area")
    return raw


def measure(encoded, *, native=None):
    # An area factor keeps numerical scales comparable to contact counts.
    matrix = areas(encoded, native=native) / (100.0 * np.sqrt(encoded.ligand.shape[1]))
    return Terms(NAMES, matrix.astype(np.float32))


def attach(terms, exposure):
    keep = [j for j, k in enumerate(terms.names) if retained(k)]
    if len(keep) != len(terms.names) - 108 or exposure.names != NAMES:
        raise ValueError("Nacre replaces the outer Caravel shell")
    return Terms(
        tuple(terms.names[j] for j in keep) + NAMES,
        np.column_stack([terms.matrix[:, keep], exposure.matrix]),
    )
