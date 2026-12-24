"""Crosswind. Compare independent searches without aligning away placement error.

The same query and atom order are required on both sides. Only chemically
equivalent atom permutations are allowed. No fit to a reference is involved.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from . import box, precision as P, sounder


@dataclass(frozen=True)
class Pool:
    pool: dict
    archive: sounder.Archive
    scores: np.ndarray
    source: np.ndarray
    original: np.ndarray


def unite(native, searches, models):
    """Let both searches nominate candidates, then select 24 distinct basins."""
    if len(searches) != 2:
        raise ValueError("Two independent searches are required")
    data, descriptors, offsets, origin, membership = [], [], [], [], []
    names = None
    for group, (pool, arch) in enumerate(searches):
        x, energy, evidence, prior, order, _, ranked = P.validate(pool)
        if names is not None and not np.array_equal(names, order):
            raise ValueError("The searches have different heavy-atom correspondences")
        names = order
        if arch is None or len(x) != len(arch.matrix):
            raise ValueError("Incomplete search archive")
        score = models.scores(arch)
        nomination = box.propose(native, pool, arch, score)
        ids = np.unique(
            np.r_[nomination, arch.ordinary, ranked, np.argsort(-score, kind="stable")[:48]]
        ).astype(np.intp)
        data.append((x[ids], energy[ids], evidence[ids], prior[ids]))
        descriptors.append((arch.matrix[ids], arch.atom[ids], arch.adjustment[ids]))
        offsets.append(score[ids])
        origin.append(ids)
        membership.append(np.full(len(ids), group))
    x, energy, evidence, prior = (np.concatenate(v) for v in zip(*data, strict=True))
    matrix, atom, adjustment = (np.concatenate(v) for v in zip(*descriptors, strict=True))
    score = np.concatenate(offsets)
    ids = sounder.cover(native, x, 0.45 * evidence, 0.45 * prior, 0.45 * adjustment + 1.265 * score)
    base = np.argsort(energy, kind="stable")[:24]
    joint = dict(
        poses_A=x,
        native_energy=energy,
        evidence=evidence,
        preference=prior,
        ccd_names=names,
        baseline_indices=base,
        ranked_indices=ids,
    )
    arch = sounder.Archive(matrix, atom, adjustment, ids, ids)
    return Pool(joint, arch, score, np.concatenate(membership), np.concatenate(origin))


def distances(poses, graph, *, max_symmetries=64):
    """Pairwise squared heavy-atom RMSDs, with a bounded symmetry search."""
    xyz = np.asarray(poses, float)
    n = graph.GetNumAtoms()
    if (
        xyz.ndim != 3
        or not len(xyz)
        or not n
        or xyz.shape[1:] != (n, 3)
        or not np.isfinite(xyz).all()
        or max_symmetries < 1
    ):
        raise ValueError("Invalid pose coordinates or query graph")
    flat = xyz.reshape(len(xyz), -1)
    d2 = cdist(flat, flat, metric="sqeuclidean")
    for match in graph.GetSubstructMatches(
        graph, uniquify=False, useChirality=True, maxMatches=max_symmetries
    ):
        if match == tuple(range(n)):
            continue
        test = cdist(flat, xyz[:, match].reshape(flat.shape), metric="sqeuclidean")
        np.minimum(d2, test, out=d2)
    return np.minimum(d2, d2.T) / n


def agreement(d2, logits, *, source=None, temperature=0.60, width=1.55):
    """Estimate expected recovery under the posterior over candidate basins.

    Divide duplicate votes by the occupancy of the immediate neighbourhood.
    When both searches are available, give extra weight to poses independently
    supported by the other search. Retain an individual accuracy term so that
    a cluster of approximate poses cannot overwhelm a strong isolated mode.
    """
    d2, logits = np.asarray(d2, float), np.asarray(logits, float)
    if (
        logits.ndim != 1
        or d2.shape != (len(logits), len(logits))
        or not len(logits)
        or not np.isfinite(logits).all()
        or not np.isfinite(d2).all()
        or np.any(d2 < 0.0)
        or not np.isfinite([temperature, width]).all()
        or min(temperature, width) <= 0
    ):
        raise ValueError("Invalid pose distances or log weights")
    scores = box.standard(logits)
    repeated = np.exp(-0.5 * d2 / 0.7**2)
    mass = np.exp((scores - scores.max()) / temperature) / np.maximum(1.0, repeated.sum(0))
    kernel = np.exp(-0.5 * d2 / width**2)
    if source is not None:
        source = np.asarray(source)
        if source.shape != scores.shape:
            raise ValueError("Invalid search identifiers")
        kernel *= 1.0 + 0.35 * (source[:, None] != source)
    support = np.log(np.maximum(1.0e-12, kernel @ mass))
    return 0.4 * scores + 0.6 * temperature * support
