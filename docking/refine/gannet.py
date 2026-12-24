"""A small CPU graph network for comparing poses in a rectangular search region.

The network predicts the reliability of each atom's placement. That auxiliary
prediction lets it distinguish a dubious tail from a completely reversed core.
The portable path consumes arrays only. No training runtime is needed.
"""

from functools import lru_cache
from pathlib import Path
from hashlib import sha256

import numpy as np
from scipy.special import expit, softmax

from .context import adjacency

VERSION = "gannet-1"


def linear(x, weights, name):
    return x @ weights[name + ".weight"].T + weights[name + ".bias"]


def norm(x, weights, name):
    centered = x - x.mean(-1, keepdims=True)
    var = (centered * centered).mean(-1, keepdims=True)
    return centered / np.sqrt(var + 1e-5) * weights[name + ".weight"] + weights[name + ".bias"]


def silu(x):
    return x * expit(x)


def standard(x, weights, name):
    return np.clip((np.asarray(x, np.float32) - weights[name + "_mean"]) * weights[name + "_inverse"], -7, 7)


def predict(weights, environment, edges, features, *, explain=False):
    """Return raw vote logits in the input order, independent of pose ordering."""
    atom = standard(environment, weights, "atom")
    pose = standard(features, weights, "pose")
    if (
        atom.ndim != 3
        or len(atom) != len(pose)
        or not len(atom)
        or not atom.shape[1]
        or pose.ndim != 2
        or not np.isfinite(atom).all()
        or not np.isfinite(pose).all()
    ):
        raise ValueError("Invalid Gannet pose descriptors")
    links = adjacency(np.asarray(edges, np.intp), atom.shape[1])
    a = silu(norm(linear(atom, weights, "local"), weights, "local_norm"))
    message = np.concatenate((a, a - a.mean(0, keepdims=True), links @ a), axis=-1)
    a = norm(a + silu(linear(message, weights, "message")), weights, "atom_norm")
    quality = linear(a, weights, "quality")
    focus = softmax(quality[:, :, 2], axis=1)
    pooled = np.concatenate(
        (a.mean(1), a.max(1), np.einsum("ij,ijk->ik", focus, a), quality[:, :, :2].mean(1)), axis=-1
    )
    p = silu(norm(linear(pose, weights, "input"), weights, "input_norm"))
    summary = np.concatenate((p, p - p.mean(0, keepdims=True), pooled), axis=-1)
    hidden = silu(norm(linear(summary, weights, "pool"), weights, "pool_norm"))
    center = softmax(linear(hidden, weights, "gate"), axis=0).T @ hidden
    comparison = np.concatenate((hidden, hidden - center, hidden - hidden.mean(0)), axis=-1)
    hidden = norm(hidden + silu(linear(comparison, weights, "compare")), weights, "final_norm")
    value = linear(hidden, weights, "out")[:, 0]
    if not np.isfinite(value).all():
        raise ValueError("Gannet returned a nonfinite vote")
    if explain:
        return value, expit(quality[:, :, :2])
    return value


@lru_cache(maxsize=4)
def load(path, expected):
    """Load a frozen set of numerical arrays, after verifying the artifact."""
    from io import BytesIO
    from .sounder import schema

    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected Gannet checkpoint")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        if str(archive["version"]) != VERSION or str(archive["schema"]) != schema():
            raise ValueError("Incompatible Gannet feature layout")
        return {k: archive[k] for k in archive if k not in ("schema", "version")}
