"""Leeway applies one bounded rigid update from sums of radial contact forces.

The field is fitted to displacements in a receptor-fixed frame. It uses no
benchmark coordinates. Positions, chemical radii and donor and acceptor
directions are the same as in the contact energy. Force directions covary
with the receptor frame. Project them onto translations and rotations to
preserve every internal distance and stereocenter.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from docking.refine.rigid import _twist
from .model import _unique

# Distances are offsets in Å from the sum of van der Waals radii.
RADII = ((-0.8, 0.32), (-0.35, 0.30), (0.12, 0.35), (0.65, 0.44), (1.35, 0.58), (2.30, 0.67))
CHANNELS = (
    "all",
    "hydrophobic",
    "aromatic",
    "donor",
    "acceptor",
    "polar_conflict",
    "charge_product",
    "metal",
    "aligned_hbond",
    "cation_pi",
    "polar_nonpolar",
)
NAMES = tuple(f"force.{group}.{center:+.2f}" for group in CHANNELS for center, _ in RADII) + (
    "force.box.center",
    "force.box.peripheral",
)
VERSION = "leeway-1"


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def field(encoded, center):
    """Return a 3-vector per atom and force coefficient."""
    x = encoded.ligand
    p, n, width = x.shape
    r = encoded.protein
    a = x.reshape(-1, width)
    out = np.zeros((len(a), 3, len(NAMES)), dtype=float)
    pairs = cKDTree(a[:, :3]).sparse_distance_matrix(cKDTree(r[:, :3]), 7.0, output_type="ndarray")
    i, j, d = pairs["i"], pairs["j"], pairs["v"]
    left, right = a[i], r[j]
    u = (right[:, :3] - left[:, :3]) / np.maximum(d[:, None], 0.01)
    donor = (left[:, 8] > 0) & (right[:, 9] > 0)
    acceptor = (left[:, 9] > 0) & (right[:, 8] > 0)
    polar_l = (left[:, 8:10] > 0).any(1)
    polar_r = (right[:, 8:10] > 0).any(1)
    ring_l, ring_r = encoded.l_types[i % n] == 1, encoded.p_types[j] == 1
    align = (1.0 + _dot(u, left[:, 3:6])) * (1.0 - _dot(u, right[:, 3:6])) * 0.25
    flags = (
        np.ones_like(d),
        (left[:, 7] > 0) & (right[:, 7] > 0),
        ring_l & ring_r,
        donor,
        acceptor,
        polar_l & polar_r & ~(donor | acceptor),
        left[:, 10] * right[:, 10],
        (encoded.p_types[j] == 7) & polar_l,
        (donor | acceptor) * align,
        ((left[:, 10] > 0) & ring_r) | (ring_l & (right[:, 10] > 0)),
        polar_l ^ polar_r,
    )
    z = d - left[:, 6] - right[:, 6]
    knots, widths = np.array(RADII).T
    taper = np.clip(7.0 - d, 0.0, 1.0)
    curves = (
        np.exp(-0.5 * ((z[:, None] - knots) / widths) ** 2)
        * (taper * taper * (3.0 - 2.0 * taper))[:, None]
    )
    for group, (channel, strength) in enumerate(zip(CHANNELS, flags, strict=True)):
        active = strength != 0.0
        if not active.any():
            continue
        ids = i[active]
        values = strength[active, None] * curves[active]
        first = group * len(knots)
        direction = u[active]
        for axis in range(3):
            for k in range(len(knots)):
                out[:, axis, first + k] = np.bincount(
                    ids, weights=direction[:, axis] * values[:, k], minlength=len(a)
                )
    tensor = out.reshape(p, n, 3, -1)
    offset = np.asarray(center, dtype=float) - x[:, :, :3]
    tensor[..., -2] = offset.mean(1, keepdims=True)
    tensor[..., -1] = offset * np.minimum(np.linalg.norm(offset, axis=2, keepdims=True) / 6.0, 2.0)
    if not np.isfinite(tensor).all():
        raise ValueError("Nonfinite contact forces")
    return tensor


def rigid_features(xyz, forces):
    """Project all columns at once onto the six infinitesimal rigid motions."""
    p, n = xyz.shape[:2]
    b = _twist.basis(xyz)
    q = b["q"]
    moment = np.cross(q[:, :, None, :], forces.swapaxes(-1, -2)).mean(1)
    rotation = np.einsum("pij,pkj->pik", b["inverse"], moment)
    return np.concatenate([forces.mean(1), rotation], axis=1)


@dataclass(frozen=True)
class Leeway:
    weights: dict[str, float]

    def __post_init__(self):
        if (
            not isinstance(self.weights, dict)
            or set(self.weights) != set(NAMES)
            or any(
                type(v) not in (int, float) or not np.isfinite(v) or abs(v) > 1.0e5
                for v in self.weights.values()
            )
        ):
            raise ValueError("Invalid Leeway force coefficients")

    def shift(self, encoded, center, *, factor=1.0):
        xyz = encoded.ligand[..., :3]
        jacobian = rigid_features(xyz, field(encoded, center))
        twist = jacobian @ np.array([self.weights[k] for k in NAMES])
        return _twist.move(xyz, twist, max_rms=0.85, max_angle_deg=18.0, factor=factor)

    def save(self, path):
        Path(path).write_text(
            json.dumps(dict(version=VERSION, weights=self.weights), indent=2, allow_nan=False) + "\n"
        )

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as stream:
            raw = stream.read(16385)
        if len(raw) > 16384:
            raise ValueError("Oversized Leeway force file")
        data = json.loads(raw, object_pairs_hook=_unique)
        if (
            not isinstance(data, dict)
            or set(data) != {"version", "weights"}
            or data["version"] != VERSION
        ):
            raise ValueError("Invalid Leeway force file")
        return cls(data["weights"])
