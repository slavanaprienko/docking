"""Score a complete pose archive using the receptor, query and box alone.

Sounder compares a pose's local chemistry to other placements of the same
molecule. Spatial support is estimated both for whole poses and for individual
atoms, so a flexible tail may move without erasing agreement about the core.
"""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from . import precision as P

VERSION = "sounder-1"


def _relative(matrix, floor=0.08):
    return np.clip((matrix - matrix.mean(0)) / np.maximum(matrix.std(0), floor), -8.0, 8.0)


def _log_rank(matrix):
    return np.log1p(np.argsort(np.argsort(-matrix, axis=0, kind="stable"), axis=0, kind="stable"))


def region(poses, center, size):
    """Soft spatial context. An occupied site may be offset from the box center."""
    center = np.asarray(center, dtype=np.float64)
    size = np.asarray(size, dtype=np.float64)
    if (
        center.shape != (3,)
        or size.shape != (3,)
        or not np.isfinite(center).all()
        or not np.isfinite(size).all()
        or np.any(size <= 0)
    ):
        raise ValueError("Expected a finite center and three positive box widths")
    delta = np.asarray(poses, dtype=np.float64) - center
    centroid = delta.mean(1)
    hi, lo = delta.max(1), delta.min(1)
    mid = 0.5 * (hi + lo)
    scale = np.maximum(0.5 * size, 1.0)
    radius = np.linalg.norm(delta, axis=-1)
    fraction = np.abs(delta) / scale
    far = fraction.max(2)
    edges = np.maximum(hi, -lo)
    extent = (hi - lo) / (2 * scale)
    return np.column_stack(
        (
            np.linalg.norm(centroid, axis=1),
            np.linalg.norm(mid, axis=1),
            np.linalg.norm(centroid / scale, axis=1),
            np.linalg.norm(mid / scale, axis=1),
            radius.min(1),
            radius.mean(1),
            radius.max(1),
            radius.std(1),
            far.mean(1),
            far.max(1),
            np.minimum(scale - edges, 10.0).min(1),
            extent.max(1),
            extent.min(1),
            extent.sum(1),
            np.sqrt(np.maximum(0.0, np.square(radius).mean(1) - np.square(centroid).sum(1))),
            np.broadcast_to(np.log(size).mean(), (len(delta),)),
            np.broadcast_to(np.log(size.max() / size.min()), (len(delta),)),
        )
    )


def support(poses, anchors, elements):
    """Estimate agreement across strong search basins, excluding self-votes."""
    x = np.asarray(poses, np.float32)
    anchor = np.asarray(anchors, np.intp)
    polar = np.isin(elements, [7, 8, 16])
    weight = 1.0 / np.sqrt(1.0 + np.arange(len(anchor)))

    # A direct atom correspondence is sufficient for a feature. It is never
    # used to label poses, which requires graph symmetry and external references.
    def block(points, start):
        d2 = np.zeros((len(points), len(anchor), points.shape[1]), dtype=np.float32)
        for axis in range(3):
            d2 += (points[:, None, :, axis] - x[anchor, :, axis][None]) ** 2
        other = np.arange(start, start + len(points))[:, None] != anchor
        weights = other * weight
        weights /= np.maximum(weights.sum(1, keepdims=True), 1.0e-6)
        mean = d2.mean(2)
        spatial = cdist(points.mean(1), x[anchor].mean(1), "sqeuclidean")
        features = [np.sqrt(np.where(other, mean, 0.0 if len(anchor) < 2 else 1.0e6).min(1))]
        for distance in (mean, spatial):
            for scale in (2.0, 8.0, 32.0):
                features.append(np.einsum("ij,ij->i", np.exp(-distance / scale), weights))
        for scale in (2.0, 8.0):
            agreement = np.exp(-d2 / scale)
            atom = np.einsum("ijk,ij->ik", agreement, weights)
            features.extend(
                (
                    atom.mean(1),
                    atom.max(1),
                    atom.min(1),
                    atom.std(1),
                    atom[:, polar].mean(1) if polar.any() else atom.mean(1),
                    (agreement.mean(2) * other).max(1),
                )
            )
        return np.column_stack(features)

    chunk = max(1, 2**20 // max(len(anchor) * x.shape[1], 1))
    return np.concatenate([block(x[i : i + chunk], i) for i in range(0, len(x), chunk)])


@lru_cache(maxsize=1)
def groups():
    # Preserve directionality. A ligand donor and a receptor donor play
    # different roles even for the same element.
    roles = (
        "carbon",
        "aromatic",
        "polar",
        "polar",
        "polar",
        "charged",
        "charged",
        "charged",
        "carbon",
        "carbon",
    )
    coarse = dict(zip(P.physics.ROLES, roles, strict=True))
    names = {}
    for i, name in enumerate(P.physics.NAMES):
        family, *types, term = name.split(".")
        key = ".".join((family, *(coarse[t] for t in types), term))
        names.setdefault(key, []).append(i)
    return tuple((name, np.array(cols, np.intp)) for name, cols in names.items())


def chemical(matrix, atoms):
    """Keep coarse atom-type chemistry alongside per-term interaction totals."""
    radial, polar, burial, angular = np.split(matrix, [600, 700, 760], axis=1)
    pooled = (
        np.column_stack(
            [
                a.reshape(len(a), -1, width).sum(1)
                for a, width in zip((radial, polar, burial, angular), (6, 10, 6, 13))
            ]
        )
        / atoms
    )
    coarse = np.column_stack([matrix[:, ids].sum(1) for _, ids in groups()]) / atoms
    return np.column_stack((pooled, _relative(pooled, 0.025), coarse))


def schema():
    return sha256(
        json.dumps(
            [VERSION, P.physics.NAMES, P.choice.SUMMARY_FEATURES, [name for name, _ in groups()]]
        ).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Archive:
    matrix: np.ndarray
    atom: np.ndarray
    adjustment: np.ndarray
    ordinary: np.ndarray
    anchors: np.ndarray


def cover(native, xyz, evidence, preference, correction):
    a, b = evidence + correction, preference + correction
    ids = P.candidates(a, b)
    return ids[P.cover(native, xyz[ids], a[ids][None], b[ids][None])[0]]


def describe(receptor, ligand, pool, elements, center, size, model_dir, native, *, chain=None, threads=1):
    """No marker, prior, panel identifier, or experimental pose is accepted."""
    x, energy, ev, pr, names, base, ranked = P.validate(pool)
    if pool.get("site_extra") or pool.get("shape_extra"):
        raise ValueError("Sounder requires an unassisted archive")
    if min(len(base), len(ranked)) < 24:
        raise ValueError("Sounder requires the complete native shortlist")
    if len(elements) != len(names):
        raise ValueError("Archive and ligand have different atom counts")
    ids = np.arange(len(x))
    cold = P.candidates(ev, pr)
    physical = P.physics.encode(receptor, ligand, tuple(names), x, native=native, chain=chain).matrix()
    if not np.isfinite(physical).all() or np.max(np.abs(physical)) > 65504:
        raise ValueError("Invalid physical descriptors")
    physical = physical.astype(np.float16).astype(np.float64)
    atom, summary = P.choice.shift(
        receptor,
        ligand,
        pool,
        ids,
        Path(model_dir) / "choice",
        chain,
        native=native,
        threads=threads,
        return_summary=True,
    )
    linear = (physical * np.sqrt(25.0 / len(names))) @ P.coefficients(model_dir)
    ref = linear[cold]
    adjustment = atom + 0.45 * np.clip((linear - ref.mean()) / max(ref.std(), 0.08), -2.5, 2.5)
    ordinary = cover(native, x, ev, pr, adjustment)
    anchors = np.asarray(list(dict.fromkeys(np.column_stack((ordinary, ranked)).ravel().tolist())))
    evidence = np.column_stack(
        (-energy / len(names), ev, pr, atom, linear, adjustment, ev + adjustment, pr + adjustment)
    )
    box = region(x, center, size)
    agreement = support(x, anchors, elements)
    atom_types = np.column_stack([np.asarray(elements) == z for z in (6, 7, 8, 9, 16, 17, 35)])
    context = np.broadcast_to(np.r_[np.log(len(x)), np.log(len(names)), atom_types.mean(0)], (len(x), 9))
    features = np.column_stack(
        (
            evidence,
            _relative(evidence),
            _log_rank(evidence),
            box,
            _relative(box),
            agreement,
            _relative(agreement, 0.02),
            context,
            chemical(physical, len(names)),
            summary,
        )
    )
    if not np.isfinite(features).all() or np.abs(features).max() > 65504:
        raise ValueError("Invalid Sounder descriptors")
    return Archive(features.astype(np.float16).astype(np.float32), atom, adjustment, ordinary, anchors)
