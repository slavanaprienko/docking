"""Input-local contact measurements and ligand symmetry-aware pose neighborhoods."""

import numpy as np
from . import _rill


def measure(pocket, pool):
    x, d = pocket.measurements(pool["xyz"], pool["energy"], pool["angles"])
    if not np.isfinite(x).all() or not np.isfinite(d).all():
        raise ValueError("Invalid contact measurements")
    return x.astype(np.float32), d.astype(np.float32)


def names():
    return _rill.feature_names()


def tree_features(x, distance):
    """Use local contrasts and the contact geometry of alternative predictions."""
    # Same observations per pose as Flint. Neither affinity nor a task/protein
    # identifier is a feature. Each comparison uses only this query's pool.
    center = x.mean(axis=0)
    scale = np.sqrt(0.04 + x.var(axis=0))
    standardized = (x - center) / scale
    energy = x[:, 0] - x[:, 0].min()
    context = [energy, distance[:, int(x[:, 0].argmin())]]
    for sigma in (1.0, 2.0, 4.0):
        nearby = np.exp(-0.5 * (distance / sigma) ** 2)
        np.fill_diagonal(nearby, 0.0)
        context.append(nearby.sum(axis=1))
        for temperature in (1.0, 4.0):
            weight = np.exp(-energy / temperature)
            context.append(nearby @ weight / weight.sum())
    return np.ascontiguousarray(
        np.column_stack([x, standardized, *context]), dtype=np.float32
    )


def vote(scores, distance, strength):
    """A local density adjustment in units of log odds. Do not count the pose twice."""
    if strength == 0:
        return scores.copy()
    similar = np.exp(-0.5 * (distance / 1.6) ** 2) - np.exp(
        -0.5 * (distance / 0.5) ** 2
    )
    likelihood = np.exp(np.clip(scores - scores.max(), -40.0, 0.0))
    return scores + strength * np.log1p(similar @ likelihood)
