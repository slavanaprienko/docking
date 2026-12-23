"""Rosette compares the chemical neighborhood of corresponding site atoms."""

import numpy as np
from scipy.spatial.distance import cdist

from .inlay import Inlay


def neighborhoods(points, z):
    """Encode nearby element counts in smooth radial shells around each atom."""
    r = cdist(points, points)
    np.fill_diagonal(r, np.inf)
    elements = np.column_stack([z == 6, z == 7, z == 8, np.isin(z, (9, 17, 35, 53)),
                                np.isin(z, (15, 16)), np.ones(len(z))])
    features = []
    for radius, width in ((1.45, .30), (2.45, .38), (3.6, .55), (5., .8)):
        shell = np.exp(-.5 * np.square((r - radius) / width))
        features.append(np.sqrt(shell @ elements))
    return np.column_stack(features)


def score(poses, elements, points, site_elements):
    """Bidirectional alignment with a penalty for mismatched environments."""
    z = np.asarray(elements)
    q = neighborhoods(poses[0], z)
    r = neighborhoods(points, site_elements)
    mismatch = cdist(q, r, "sqeuclidean")
    # Retain partial credit for substituted neighbors and dissimilar scaffolds.
    cost = 1.7 * np.log1p(.6 * mismatch) + 3.5 * (z[:, None] != site_elements)
    n = max(1, 131072 // cost.size)
    scores = np.empty(len(poses))
    for i in range(0, len(poses), n):
        part = poses[i:i+n]
        dist = cdist(part.reshape(-1, 3), points, "sqeuclidean").reshape(len(part), *cost.shape)
        dist += cost
        forward = np.exp(-dist.min(2) / 3.).mean(1)
        reverse = np.exp(-dist.min(1) / 3.).mean(1)
        scores[i:i+n] = .5 * (forward + reverse)
    return scores


class Rosette(Inlay):
    """Match local chemical environments using a fixed query conformer.

    The first retained pose supplies internal distances for all candidates.
    Atom coordinates for the spatial match come from each individual pose.
    """

    def score(self, poses, elements):
        return score(poses, elements, self.points, self.elements)

    def adjustment(self, poses, elements):
        scores = self.score(poses, elements)
        return 28.0 * (scores - scores.mean())
