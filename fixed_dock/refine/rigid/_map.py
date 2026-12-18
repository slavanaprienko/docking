"""Equivariant full-map ensemble and steric guard."""

import numpy as np

from ._native import features
from ._twist import basis, move, project


def _numeric(scalar, vector, q):
    # Reproduce the float16 feature checkpoint used in the original fit.
    s = scalar.astype(np.float16).astype(np.float32)
    v = vector.astype(np.float16).astype(np.float32)
    axis = v[..., 32:33, :]
    norm = np.linalg.norm(v, axis=-1)
    axis_dot = (v * axis).sum(-1)
    q_dot = (v * q[..., None, :]).sum(-1)
    radius = np.linalg.norm(q, axis=-1, keepdims=True)
    scalars = np.concatenate((s, norm, axis_dot, q_dot, radius), axis=-1)
    return np.clip(scalars, -4., 4.).astype(np.float32, copy=False), v


def _forward(inputs, vectors, layers):
    z = inputs
    for index, (weight, bias) in enumerate(layers):
        z = z @ weight.T + bias
        if index < len(layers) - 1:
            z = z / (1. + np.exp(np.clip(-z, -70., 70.)))
    return np.sum(vectors * z[..., None], axis=-2)


def _controlled(lib, receptor, poses, xyz, twist, initial):
    adjusted = xyz.copy()
    pending = np.arange(len(xyz))
    factors = np.zeros(len(xyz))
    floor = np.minimum(initial, -.74) - .02
    for amount in (1., .5, .25):
        if not pending.size:
            break
        proposed = move(xyz[pending], twist[pending], factor=amount)
        updated_rows = poses[pending].copy()
        updated_rows[..., :3] += proposed - xyz[pending]
        # Bond axes do not affect minimum gap, which depends on distance only.
        updated, _ = features(lib, receptor, updated_rows)
        accepted = (updated[..., -1] >= floor[pending]).all(1)
        passed = pending[accepted]
        adjusted[passed] = proposed[accepted]
        factors[passed] = amount
        pending = pending[~accepted]
    displacement = np.sqrt(np.mean(np.sum((adjusted - xyz) ** 2, axis=-1), axis=1))
    if not np.isfinite(displacement).all() or np.any(displacement > .8500001):
        raise ValueError("Excess rigid movement")
    return adjusted, {"factors": factors.tolist(), "rmsd": displacement.tolist()}


def apply(lib, receptor, poses, xyz, models):
    scalar, vector = features(lib, receptor, poses)
    q = basis(xyz)["q"].astype(np.float32)
    inputs, vectors = _numeric(scalar, vector, q)
    field = np.mean([_forward(inputs, vectors, model) for model in models], axis=0)
    twist = project(xyz, field)
    return _controlled(lib, receptor, poses, xyz, twist, scalar[..., -1])
