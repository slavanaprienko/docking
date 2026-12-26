"""Pose-dependent terms for Plumbline. Larger fitted sums rank first.

All arrays are in the original receptor frame. No per-protein constants, pose
labels, external scores, or trained models are used to construct these terms.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

import numpy as np

from docking.refine import physics
from docking.refine.choice import _native as contacts
from docking.refine.choice._environment import AtomEnvironment, FEATURE_NAMES
from docking.refine.rigid._native import library

VERSION = "plumbline-1"


@dataclass(frozen=True)
class Terms:
    names: tuple[str, ...]
    matrix: np.ndarray

    @property
    def signature(self):
        return sha256("\n".join((VERSION, *self.names)).encode()).hexdigest()


def deviation(a, floor):
    """Bounded contrasts within one molecule. No population statistics."""
    return np.clip((a - a.mean(0)) / np.maximum(a.std(0), floor), -5.0, 5.0)


@lru_cache(maxsize=1)
def groupings():
    """Tie equal radial potentials across chemically related atom types.

    The ligand and protein are ordered. Their polar sites differ in exposure
    and the certainty with which their orientations can be assigned.
    """
    buckets = {}
    classes = ("alkyl", "aryl", "polar", "polar", "polar", "ion", "ion", "metal", "halogen", "other")
    roles = dict(zip(physics.ROLES, classes, strict=True))
    for j, name in enumerate(physics.NAMES):
        kind, *types, what = name.split(".")
        a = roles[types[0]]
        if a == "metal":
            continue
        if kind == "radial":
            b = roles[types[1]]
            # Rare ligand halogens share the nonpolar contact curve. Protein
            # metal sites retain their own curve. No rare atom-pair lookups.
            left = "alkyl" if a == "halogen" else a
            right = "other" if b == "halogen" else b
            key = f"pair.{left}.{right}.{what}"
        else:
            if a == "halogen":
                a = "alkyl"
            if kind == "polar":
                a = "ion" if a == "ion" else "neutral"
            if kind == "burial" and what.startswith("uncompensated"):
                a = "all"
            if kind == "angular":
                a = a if a in ("alkyl", "aryl") else "other"
            key = f"{kind}.{a}.{what}"
        buckets.setdefault(key, []).append(j)
    return tuple((key, np.asarray(ids)) for key, ids in buckets.items())


def shape(xyz, center, size):
    """Size and displacement inside the box, preserving translation invariance."""
    c, s = np.asarray(center, float), np.asarray(size, float)
    if c.shape != (3,) or s.shape != (3,) or not np.isfinite([c, s]).all() or np.any(s <= 0):
        raise ValueError("Expected a finite box center and positive edge lengths")
    z = xyz - c
    mid = z.mean(1)
    radius = np.linalg.norm(z, axis=2)
    offset = np.linalg.norm(mid, axis=1)
    far = np.max(np.abs(z) / (0.5 * s), axis=2)
    return {
        "shape.gyration": np.sqrt(np.maximum(0.0, (radius**2).mean(1) - offset**2)),
        "shape.extent": np.linalg.norm(z.max(1) - z.min(1), axis=1),
        "box.centroid": offset,
        "box.central": 1.0 / (1.0 + (offset / 2.0) ** 2),
        "box.mean_radius": radius.mean(1),
        "box.max_radius": radius.max(1),
        "box.relative_centroid": np.linalg.norm(mid / (0.5 * s), axis=1),
        "box.edge": np.maximum(far - 0.65, 0.0).mean(1),
        "box.outside": np.maximum(far - 1.0, 0.0).max(1),
    }


def packing(features):
    """Packing, competition for available partners, and ligand strain proxies."""
    a = features
    mean = a.mean(1, dtype=np.float64)
    indices = (*range(28, 33), *range(104, 160))
    result = {"local." + FEATURE_NAMES[j]: mean[:, j] for j in indices}
    for j in (104, 109, 116, 117, 119, 120, 121, 134, 138, 148, 152, 153):
        result["peak." + FEATURE_NAMES[j]] = a[:, :, j].max(1)
    for j in (28, 104, 109, 121):
        result["min." + FEATURE_NAMES[j]] = a[:, :, j].min(1)

    # Use one maximum per ligand polar site before summing, so adding a second
    # partner to a satisfied site cannot collect another full reward.
    cap_d = np.maximum(a[..., 124], a[..., 127])
    cap_a = np.maximum(a[..., 130], a[..., 133])
    h = np.maximum(cap_d, cap_a)
    polar = np.maximum(a[..., 11], a[..., 12])
    buried = a[..., 109]
    charged = np.minimum(np.abs(a[..., 1]), 1.0)
    sat = np.maximum.reduce((h, a[..., 119], a[..., 148]))
    h_mass = a[..., 123] + a[..., 126] + a[..., 129] + a[..., 132]
    for name, z in (
        ("unique_hbond", h),
        ("excess_hbond", np.maximum(h_mass - h, 0.0)),
        ("dual_hbond", np.minimum(cap_d, cap_a)),
        ("buried_hbond", h * buried),
        ("buried_unsatisfied", polar * buried**2 * (1.0 - sat)),
        ("buried_charge", charged * buried * (1.0 - sat)),
        ("prebound_polar", polar * a[..., 32] * h),
        ("hydrophobic_enclosure", a[..., 13] * buried),
        ("aromatic_enclosure", a[..., 6] * buried),
        ("buried_nonpolar", a[..., 13] * buried**2),
        ("screened_pairs", a[..., 1] * a[..., 146]),
        ("screened_dipoles", (a[..., 11] - a[..., 12]) * a[..., 147]),
        ("polar_local_field", (a[..., 11] - a[..., 12]) * a[..., 146]),
        ("metal_unique", np.minimum(1.0, a[..., 119] + a[..., 148])),
        ("solvent_exposure", 1.0 / (1.0 + a[..., 106])),
        ("exposed_ring", a[..., 7] / (1.0 + a[..., 106])),
        ("loose_packing", np.maximum(a[..., 104] - 4.0, 0.0)),
        ("backbone_enclosure", buried / (1.0 + (a[..., 121] / 4.0) ** 4)),
        ("polar_overlap", a[..., 117] * h),
        ("buried_overlap", a[..., 117] * buried),
        ("internal_overlap", np.clip(2.9 - a[..., 28], 0.0, 2.0) ** 2),
    ):
        result["site." + name] = z.mean(1)
    return result


def interactions(encoded, *, fathom=False):
    raw = encoded.matrix()
    n = len(encoded.names)
    terms = {}
    for key, ids in groupings():
        terms[key] = raw[:, ids].sum(1) / n
    if fathom:
        from .fathom import chemistry

        extra = chemistry(raw, n)
        terms.update(zip(extra.names, extra.matrix.T, strict=True))
    return terms


def preliminary(receptor, ligand, pool, center, size, *, native=None, chain=None, fathom=False):
    """First-pass energy terms and contact pairs, prior to fine shell geometry."""
    x = np.asarray(pool["poses_A"])
    energy = np.asarray(pool["native_energy"], float)
    names = tuple(pool["ccd_names"])
    if (
        not len(x)
        or x.shape != (len(energy), len(names), 3)
        or not len(names)
        or not np.isfinite(energy).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected a finite, nonempty native pose archive")
    if native is None:
        native = library()
    typed = physics.encode(receptor, ligand, names, x, native=native, chain=chain)
    base = {
        "native.energy": energy / np.sqrt(len(names)),
        "native.log_gap": np.log1p(np.maximum(0.0, energy - energy.min())),
        "native.relative": deviation(energy, 0.5),
    }
    base.update(shape(x, center, size))
    return base, interactions(typed, fathom=fathom)


def complete(receptor, ligand, pool, components, *, native=None, chain=None, caravel=False, ids=None):
    """Calculate directional and saturation terms only for requested rows."""
    base, interactions0 = components
    x = np.asarray(pool["poses_A"])
    names = tuple(pool["ccd_names"])
    if ids is not None:
        x = x[ids]
        base = {k: v[ids] for k, v in base.items()}
        interactions0 = {k: v[ids] for k, v in interactions0.items()}
    else:
        base = base.copy()
    if native is None:
        native = library()
    env = AtomEnvironment.from_files(receptor, ligand, chain=chain)
    local = contacts.transform(contacts.kernels(native), env, x, names, 1)
    base.update(packing(local))
    base.update(interactions0)
    matrix = np.column_stack(tuple(base.values())).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Invalid physical score terms")
    if caravel:
        from .caravel import describe as shells

        fine = shells(local)
        return Terms((*base, *fine.names), np.column_stack((matrix, fine.matrix)))
    return Terms(tuple(base), matrix)


def describe(
    receptor, ligand, pool, center, size, *, native=None, chain=None, fathom=False, caravel=False
):
    """Calculate a single score basis for every pose returned by native search."""
    data = preliminary(receptor, ligand, pool, center, size, native=native, chain=chain, fathom=fathom)
    return complete(receptor, ligand, pool, data, native=native, chain=chain, caravel=caravel)
