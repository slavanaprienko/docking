"""Tern. Atom-specific support for the direction and strength of a pose adjustment."""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from .context import adjacency
from .gannet import norm, linear, standard, silu


VERSION = "tern-1"


def consensus(xyz, logits, dose):
    x = (xyz - xyz.mean(0, keepdims=True)).transpose(1, 0, 2)
    r = np.square(x).sum(-1, keepdims=True)
    d2 = np.maximum(0.0, r + r.transpose(0, 2, 1) - 2.0 * (x @ x.transpose(0, 2, 1)))
    tight, broad = (np.exp(-0.5 * d2 / width**2) for width in (1.1, 2.6))
    population = np.maximum(tight.sum(-1).T[..., None], 1.0)
    votes = softmax(logits - 0.6 * np.log(population), axis=0).transpose(1, 0, 2)
    out, evidence = [], []
    for i, radial in enumerate((tight, broad)):
        support = radial * votes[:, None, :, i]
        total = support.sum(-1, keepdims=True)
        delta = (support @ x - total * x) / (0.10 + total)
        out.append(delta.transpose(1, 0, 2))
        ev = np.concatenate([total, total - votes[..., i : i + 1], radial.mean(-1, keepdims=True)], -1)
        evidence.append(ev.transpose(1, 0, 2))
    return out[0] * dose[..., 0:1] + out[1] * dose[..., 1:2], np.concatenate(evidence, -1)


def predict(weights, environment, edges, features, xyz, *, explain=False):
    local = standard(environment, weights, "atom")
    pose = standard(features, weights, "pose")
    points = np.asarray(xyz, np.float32)
    if (
        local.ndim != 3
        or not 1 <= len(local) <= 40
        or local.shape[2] != 160
        or not local.shape[1]
        or pose.ndim != 2
        or len(pose) != len(local)
        or points.shape != (*local.shape[:2], 3)
        or any(not np.isfinite(v).all() for v in (local, pose, points))
    ):
        raise ValueError("Invalid Tern input")
    links = adjacency(np.asarray(edges, np.intp), local.shape[1])

    def hidden(x, name):
        return silu(norm(linear(x, weights, name), weights, name + "_norm"))

    def update(a, message, name):
        return norm(a + silu(linear(message, weights, name)), weights, name + "_norm")

    p = hidden(pose, "pose")
    a = hidden(local, "env")
    a = update(a, np.concatenate([a, links @ a, a - a.mean(0, keepdims=True)], -1), "message")
    quality = linear(a, weights, "quality")
    controls = quality[..., 2:] + linear(p, weights, "prior")[:, None]
    field, mass = consensus(points, controls[..., :2], 0.95 * expit(controls[..., 2:]))
    bond = links @ field
    axis = points - points.mean(1, keepdims=True)
    axis /= np.maximum(0.1, np.linalg.norm(axis, axis=-1, keepdims=True))
    motion = np.stack(
        [
            np.square(field).sum(-1),
            (field * bond).sum(-1),
            np.square(field - bond).sum(-1),
            (field * axis).sum(-1),
        ],
        -1,
    )
    a = update(a, np.concatenate([a, a - links @ a, mass, motion], -1), "evidence")
    focus = softmax(linear(a, weights, "vote"), axis=1)
    pooling = (focus.transpose(0, 2, 1) @ a).reshape(len(a), -1)
    summary = np.concatenate(
        [
            a.mean(1),
            a.max(1),
            pooling,
            quality[..., :2].mean(1),
            motion[..., :2].mean(1),
            p,
            p - p.mean(0, keepdims=True),
        ],
        -1,
    )
    h = hidden(summary, "pool")
    center = softmax(linear(h, weights, "gate"), axis=0).T @ h
    h = update(h, np.concatenate([h, h - center, h - h.mean(0, keepdims=True)], -1), "compare")
    value = linear(h, weights, "rank")[:, 0]
    if not np.isfinite(value).all() or not np.isfinite(field).all():
        raise ValueError("Tern returned a nonfinite vote or correction")
    if explain:
        return value, expit(quality[..., :2]), field
    return value


@lru_cache(maxsize=3)
def load(path, expected):
    from .sounder import schema

    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected Tern checkpoint")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        if str(archive["version"]) != VERSION or str(archive["schema"]) != schema():
            raise ValueError("Incompatible Tern feature layout")
        return {k: archive[k] for k in archive if k not in ("schema", "version")}
