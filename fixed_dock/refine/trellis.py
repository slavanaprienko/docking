"""Trellis rewards site matches supported by neighboring atom pairs."""
import numpy as np
from scipy.spatial.distance import cdist
from .rosette import neighborhoods


def adjacency(x):
    d = cdist(x, x)
    edges = ((d > .9) & (d < 1.96)).astype(float)
    return edges / np.maximum(1., edges.sum(axis=1, keepdims=True))


def score(poses, elements, points, site_elements):
    """Compare aligned atoms and the support from their first two bond shells."""
    z = np.asarray(elements)
    q = neighborhoods(poses[0], z)
    r = neighborhoods(points, site_elements)
    mismatch = cdist(q, r, "sqeuclidean")
    cost = 1.7 * np.log1p(.6 * mismatch) + 3.5 * (z[:, None] != site_elements)
    a, b = adjacency(poses[0]), adjacency(points)
    scores = np.empty(len(poses))
    n = max(1, 131072 // cost.size)
    for i in range(0, len(poses), n):
        part = poses[i:i+n]
        dist = cdist(part.reshape(-1, 3), points, "sqeuclidean").reshape(len(part), *cost.shape)
        sim = np.exp(-(dist + cost) / 3.)
        # Propagate agreement across the two graphs before reducing to nearest matches.
        support = a @ sim @ b.T
        refined = sim * (.6 + 2.4 * support)
        scores[i:i+n] = .5 * (refined.max(2).mean(1) + refined.max(1).mean(1))
    return scores
