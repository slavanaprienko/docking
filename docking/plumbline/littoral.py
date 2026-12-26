"""Littoral measures opportunities for a single water to bridge two polar sites.

The oxygen may occupy twelve positions on the circle of intersection of two
spheres. Score the directions of the polar groups, the angle at the oxygen
and steric clearance from every other heavy atom. No observed waters enter
the calculation. These are geometric features, not occupancy probabilities.
"""

import ctypes as ct
from dataclasses import astuple, dataclass
from functools import lru_cache

import numpy as np
from docking.refine.rigid._native import library
from .basis import Terms
from .nacre import _frame


@dataclass(frozen=True)
class Bridge:
    radius: float = 2.85
    probe: float = 1.20
    tolerance: float = 0.30
    cosine: float = -1.0 / 3.0
    width: float = 0.28


NAMES = tuple(
    f"littoral.{partner}.{site}.{term}"
    for partner in ("ligand", "receptor")
    for site in ("donor", "acceptor", "dual", "ion")
    for term in (
        "best",
        "aperture",
        "saturation",
        "same_role",
        "blocked",
        "third_polar",
    )
)


@lru_cache(maxsize=4)
def _kernel(lib):
    f = lib.docking_littoral
    buf = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    f.argtypes = [ct.c_size_t] * 3 + [buf] * 4
    f.restype = ct.c_int
    return f


def bridges(encoded, *, native=None, rule=Bridge()):
    r, x = encoded.protein, encoded.ligand
    params = np.asarray(astuple(rule), dtype=float)
    if (
        type(rule) is not Bridge
        or not np.isfinite(params).all()
        or not 0 < rule.tolerance < rule.probe < 10
        or not 0 < rule.radius < 10
        or not -1 <= rule.cosine <= 1
        or not 0 < rule.width < 10
        or r.ndim != 2
        or x.ndim != 3
        or r.shape[1] != 11
        or x.shape[2] != 11
        or min(*x.shape, *r.shape) < 1
        or np.any(r[:, 6] <= 0)
        or np.any(x[..., 6] <= 0)
        or not np.isfinite(r).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid bridge geometry")
    # Use receptor coordinates to orient the fallback quadrature for sites
    # with no known axis. Rotate approach directions with their atoms.
    axes = _frame(r[:, :3])
    origin = r[0, :3]

    def transform(a):
        b = np.array(a, dtype=float, order="C", copy=True)
        b[..., :3] = (a[..., :3] - origin) @ axes
        b[..., 3:6] = a[..., 3:6] @ axes
        return b

    reach = rule.radius + max(
        r[:, 6].max() + rule.probe + rule.tolerance, rule.radius + 3 * rule.tolerance
    )
    low, high = x[..., :3].min((0, 1)) - reach, x[..., :3].max((0, 1)) + reach
    keep = ((r[:, :3] >= low) & (r[:, :3] <= high)).all(1)
    y = np.zeros((len(x), len(NAMES)), dtype=float)
    if not keep.any():
        return y
    fn = _kernel(library() if native is None else native)
    if fn(
        int(keep.sum()), len(x), x.shape[1], transform(r[keep]), transform(x), params, y
    ):
        raise ValueError("Could not measure bridging opportunities")
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Invalid water bridge measures")
    return y


def measure(encoded, *, native=None):
    result = bridges(encoded, native=native) / np.sqrt(encoded.ligand.shape[1])
    return Terms(NAMES, result.astype(np.float32))
