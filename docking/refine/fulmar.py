"""Fulmar. A contact score for individual poses, independent of search order."""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from .context import adjacency
from .gannet import linear, norm, silu, standard

VERSION = "fulmar-1"


def predict(weights, environment, edges, features=None, *, explain=False):
    del features
    x = np.asarray(environment, np.float32)
    if x.ndim != 3 or x.shape[2] != 160 or not x.size or not np.isfinite(x).all():
        raise ValueError("Invalid Fulmar environment")
    x = standard(x, weights, "atom")
    link = adjacency(np.asarray(edges, np.intp), x.shape[1])
    u = x[:1, :, :25]
    v = link @ u
    conditioning = linear(np.concatenate([u, v, link @ v], axis=-1), weights, "chem")
    scale, shift = np.split(conditioning, 2, axis=-1)
    a = norm(linear(x, weights, "local"), weights, "local_norm")
    a = silu(a * (1.0 + 0.6 * np.tanh(scale)) + shift)
    m = linear(np.concatenate([a, link @ a], axis=-1), weights, "bonds")
    b = norm(a + silu(m), weights, "bond_norm")
    h = linear(np.concatenate([a, b, link @ b], axis=-1), weights, "context")
    c = norm(b + silu(h), weights, "context_norm")
    quality = linear(c, weights, "quality")
    focus = softmax(quality[..., 2:], axis=1)
    pooled = (focus.transpose(0, 2, 1) @ c).reshape(len(c), -1)
    combined = np.concatenate([c.mean(1), c.max(1), pooled, quality.mean(1)], axis=-1)
    hidden = silu(norm(linear(combined, weights, "pack"), weights, "pack_norm"))
    value = linear(hidden, weights, "energy")[:, 0]
    if not np.isfinite(value).all():
        raise ValueError("Fulmar returned a nonfinite vote")
    if explain:
        return value, expit(quality[..., :2])
    return value


@lru_cache(maxsize=4)
def load(path, expected):
    from .sounder import schema

    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected Fulmar checkpoint")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        if str(archive["version"]) != VERSION or str(archive["schema"]) != schema():
            raise ValueError("Incompatible Fulmar feature layout")
        return {k: archive[k] for k in archive if k not in ("schema", "version")}
