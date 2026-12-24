"""Osprey. An atom can agree across poses even when the ligand's tail moves.

The two kernels compare placements of the same atom across candidate poses.
Positions are absolute in the common receptor frame. All learned parameters
are numerical arrays, and inference uses the same CPU dependencies as Trim.
"""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from .context import adjacency
from .gannet import linear, norm, silu, standard

VERSION = "osprey-1"


def overlap(xyz):
    x = (xyz - xyz.mean(0, keepdims=True)).transpose(1, 0, 2)
    sq = np.square(x).sum(-1, keepdims=True)
    d2 = np.maximum(sq + sq.transpose(0, 2, 1) - 2.0 * (x @ x.transpose(0, 2, 1)), 0.0)
    remote = 1.0 - np.eye(len(xyz), dtype=np.float32)
    return np.exp(-0.50 * d2) * remote, np.exp(-0.10 * d2) * remote


def predict(weights, environment, edges, features, xyz, *, explain=False):
    local = np.asarray(environment, np.float32)
    points = np.asarray(xyz, np.float32)
    pose = np.asarray(features, np.float32)
    if (
        local.ndim != 3
        or not 1 <= len(local) <= 40
        or local.shape[2] != 160
        or not local.shape[1]
        or pose.ndim != 2
        or len(pose) != len(local)
        or points.shape != (*local.shape[:2], 3)
        or any(not np.isfinite(v).all() for v in (local, points, pose))
    ):
        raise ValueError("Invalid Osprey input")
    local = standard(local, weights, "atom")
    pose = standard(pose, weights, "pose")
    links = adjacency(np.asarray(edges, np.intp), local.shape[1])
    a = silu(norm(linear(local, weights, "environment"), weights, "env_norm"))
    chem = np.concatenate([a, a - a.mean(0, keepdims=True), links @ a], axis=-1)
    a = norm(a + silu(linear(chem, weights, "chemical")), weights, "chem_norm")
    p = silu(norm(linear(pose, weights, "pose"), weights, "pose_norm"))
    tight, broad = overlap(points)
    info = linear(a, weights, "reliable")
    density = (1.0 + tight.sum(-1)).T[..., None]
    logits = info[..., :2] + linear(p, weights, "prior")[:, None] - 0.5 * np.log(density)
    attention = softmax(logits, axis=0).transpose(1, 0, 2)
    values = info[..., 2:].transpose(1, 0, 2)
    shared = []
    for k, kernel in enumerate((tight, broad)):
        factor = kernel * attention[:, None, :, k]
        mass = factor.sum(-1, keepdims=True)
        mean = (factor @ values) / (mass + 0.04)
        normal = kernel.mean(-1, keepdims=True)
        shared.append(np.concatenate([mean, mass, normal, mass - normal], axis=-1).transpose(1, 0, 2))
    exchange = np.concatenate([a, links @ a, *shared], axis=-1)
    a = norm(a + silu(linear(exchange, weights, "exchange")), weights, "exchange_norm")
    quality = linear(a, weights, "quality")
    focus = softmax(quality[..., 2:], axis=1)
    pooled = (focus.transpose(0, 2, 1) @ a).reshape(len(a), -1)
    per_pose = np.concatenate(
        [a.mean(1), a.max(1), pooled, quality.mean(1), p, p - p.mean(0, keepdims=True)], axis=-1
    )
    h = silu(norm(linear(per_pose, weights, "fuse"), weights, "fuse_norm"))
    score = softmax(linear(h, weights, "weight"), axis=0)
    mean = score.T @ h
    agreement = broad.mean(0)
    mass = agreement * score.T
    signal = mass.sum(-1, keepdims=True)
    other = (mass @ h) / (signal + 0.04)
    rivals = np.concatenate(
        [h, h - mean, h - h.mean(0, keepdims=True), h - other, signal, agreement.mean(-1, keepdims=True)],
        axis=-1,
    )
    final = norm(h + silu(linear(rivals, weights, "rivals")), weights, "rivals_norm")
    value = linear(final, weights, "logit")[:, 0]
    if not np.isfinite(value).all():
        raise ValueError("Osprey returned a nonfinite vote")
    if explain:
        return value, expit(quality[:, :, :2])
    return value


@lru_cache(maxsize=4)
def load(path, expected):
    from .sounder import schema

    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected Osprey checkpoint")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        if str(archive["version"]) != VERSION or str(archive["schema"]) != schema():
            raise ValueError("Incompatible Osprey feature layout")
        return {k: archive[k] for k in archive if k not in ("schema", "version")}
