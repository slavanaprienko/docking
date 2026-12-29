"""Support for each orientation from the 48 leading placements."""

import numpy as np
from scipy.special import logsumexp
from . import libration, require

VOTERS = 48
BANDS = (0, 3, 10, 69, 112, 244, 265, 373, 465, 609, 641, 657, 693)
WIDTH = 27
GAIN = 2.0


def breakdown(values, beta):
    require(
        values.shape[1] == libration.WIDTH and beta.shape == (libration.WIDTH,),
        "Wrong potential",
    )
    w = (values * beta).reshape(len(values), -1, 12)
    total = w.sum(1)
    return np.column_stack(
        (
            w[:, :6].sum(2),
            w[:, 6:].sum((1, 2)),
            total[:, :3].sum(1),
            total[:, 3:6].sum(1),
            total[:, 6:8].sum(1),
            total[:, 8:].sum(1),
        )
    )


def support(d2, streams):
    """Separate repetition within one search from support by another start."""
    require(
        d2.shape == (len(streams), len(streams))
        and np.isfinite(d2).all()
        and np.all((streams >= 0) & (streams < 6)),
        "Wrong spatial votes",
    )
    proximity = np.exp(-0.5 * d2 / 1.05**2)
    same = streams[:, None] == streams[None, :]
    near = np.log(proximity.sum(1))
    internal = np.log((proximity * same).sum(1))
    independent = sum(
        proximity[:, streams == i].max(axis=1, initial=0.0) for i in range(6)
    )
    return np.column_stack((near, internal, independent))


def observe(modes, design, rank, streams, contact, beta):
    raw = design[modes.indices]
    cols = np.column_stack([raw[:, a:b] @ rank[a:b] for a, b in zip(BANDS, BANDS[1:])])
    vote = support(modes.d2, streams[modes.indices])
    vector = np.column_stack((modes.preference, vote, cols, breakdown(contact, beta)))
    require(
        vector.shape == (VOTERS, WIDTH)
        and np.isfinite(vector).all()
        and np.allclose(cols.sum(1), raw @ rank, rtol=1e-7, atol=1e-8),
        "Inconsistent contribution scores",
    )
    return vector


def diagnostics(modes, take, raw, ids, scores):
    def mass(scale, r):
        weights = modes.weights(scale)
        m = np.exp(-0.5 * modes.d2[take] / (r * r)) * weights
        return np.log(np.maximum(m.sum(1), 1.0e-14))

    return np.column_stack(
        (
            mass(2.5, 1.05),
            mass(0.0, 1.05),
            scores[ids],
            modes.preference[take],
            mass(2.5, 0.75),
            mass(2.5, 1.7),
            np.log1p(take),
            raw[ids, 2],
        )
    )


def factors(voters, d2, indices):
    """Base vote, support for a small change and the raw voter descriptors."""
    n, m, _ = voters.shape
    require(
        d2.shape == (n, indices.shape[1], m)
        and len(indices) == n
        and indices.min() >= -1
        and indices.max() < m
        and np.min(d2) >= 0
        and np.isfinite(d2).all()
        and np.isfinite(voters).all(),
        "Wrong spatial data",
    )
    original = 2.5 * voters[:, :, 0]
    z = original[:, None, :] - (0.5 / 1.05**2) * d2
    norm = logsumexp(z, axis=2)
    base = norm - logsumexp(original, axis=1)[:, None]
    weights = np.exp(z - norm[:, :, None])
    # The first descriptor is the original relative score. Its difference
    # across poses can still be useful if another vote temperature is needed.
    x = voters - voters.mean(1, keepdims=True)
    return base, weights, x


def perturb(x, q, eta):
    a = (x.reshape(-1, x.shape[-1]) @ eta).reshape(x.shape[:2])
    t = np.tanh(a / GAIN)
    v = np.exp(GAIN * t)
    z = (q @ v[:, :, None])[:, :, 0]
    return np.log(z)
