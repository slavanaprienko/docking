"""Helm. Learn an equivariant correction field for local rigid and torsion moves."""

from hashlib import sha256
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np

from . import gannet
from .rigid._models import FEATURE_SHA256

VERSION = "helm-1"


def features(x, field, local, vectors, environment, center):
    """Include agreement across generated placements, without a winning pose."""
    xyz = np.asarray(x, dtype=np.float32)
    n, atoms, _ = xyz.shape
    if not 1 <= n <= 24 or field.shape != xyz.shape or environment.shape != (n, atoms, 160):
        raise ValueError("Incompatible Helm inputs")
    origin = xyz.mean(1, keepdims=True)
    delta = xyz[None] - xyz[:, None]
    d2 = np.square(delta).sum(-1)
    neighbors = (1.0 - np.eye(n, dtype=np.float32))[:, :, None]
    q = xyz - origin
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1.0e-3)
    axis = vectors[..., 32, :]
    extra = [field]
    quality = []
    for radius in (1.0, 2.25, 3.5):
        kernel = np.exp(-0.5 * d2 / radius**2) * neighbors
        mass = kernel.sum(1)
        quality.append(mass / max(1, n - 1))
        extra.append(np.einsum("pqac,pqa->pac", delta, kernel) / (mass[..., None] + 1.0))
    to_box = np.asarray(center, dtype=np.float32).reshape(1, 1, 3) - origin
    extra.extend([q, np.broadcast_to(to_box, xyz.shape)])
    directions = np.stack(extra, axis=-2)
    size = np.linalg.norm(directions, axis=-1)
    v = np.concatenate([vectors, directions], axis=-2)
    v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0)
    s = np.concatenate(
        [
            local,
            environment,
            np.stack(quality, axis=-1),
            size,
            (directions * q[..., None, :]).sum(-1),
            (directions * axis[..., None, :]).sum(-1),
        ],
        axis=-1,
    )
    if not np.isfinite(s).all() or not np.isfinite(v).all():
        raise ValueError("Nonfinite correction features")
    return s.astype(np.float16).astype(np.float32), v.astype(np.float16).astype(np.float32)


def predict(weights, scalar, vector, field, *, strength=1.0):
    """Predict vector coefficients from scalars. No absolute xyz enters the model."""
    normalized = np.clip((scalar - weights["mean"]) * weights["inverse"], -6.0, 6.0)

    def hidden(x, prefix):
        a = gannet.linear(x, weights, prefix)
        return gannet.silu(gannet.norm(a, weights, prefix + "_norm"))

    a = hidden(normalized, "atom")
    context = a.mean(1, keepdims=True)
    b = hidden(np.concatenate([a, a - context], axis=-1), "message")
    coefficients = gannet.linear(b, weights, "out")
    shift = np.einsum("...i,...ij->...j", coefficients, vector)
    result = field + strength * shift
    if not np.isfinite(result).all():
        raise ValueError("Invalid Helm displacement")
    return result


@lru_cache(maxsize=3)
def load(path, digest):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Unexpected Helm model")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        if str(data["version"]) != VERSION or str(data["rigid"]) != FEATURE_SHA256:
            raise ValueError("Incompatible displacement model")
        return {k: data[k] for k in data if k not in {"version", "rigid"}}
