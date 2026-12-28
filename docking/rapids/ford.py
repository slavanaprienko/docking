"""Use a distribution over nearby binding modes to score and refine a pose."""

from dataclasses import dataclass

import numpy as np

from docking.tributary import eddy
from .sluice import metric, cap


def closest(x, positions, maps):
    """Match alternatives to one atom ordering without fitting a rigid transform."""
    chosen = np.array(positions, copy=True)
    dif = ((positions - x) ** 2).sum(axis=(1, 2))
    identity = np.arange(len(x))
    for m in maps:
        if np.array_equal(m, identity):
            continue
        shifted = positions[:, m]
        d = ((shifted - x) ** 2).sum(axis=(1, 2))
        better = d < dif
        dif[better] = d[better]
        chosen[better] = shifted[better]
    return chosen, dif / len(x)


def pair_distances(positions, maps):
    n, m, _ = positions.shape
    x = positions - positions.mean(axis=(0, 1))
    vectors = x.reshape(n, -1)
    r2 = (vectors**2).sum(axis=1)
    similarities = vectors @ vectors.T
    for order in maps:
        if np.array_equal(order, np.arange(m)):
            continue
        other = x[:, order].reshape(n, -1)
        similarities = np.maximum(similarities, vectors @ other.T)
    result = np.maximum(0.0, r2[:, None] + r2 - 2 * similarities) / m
    np.fill_diagonal(result, 0.0)
    return result


@dataclass
class Modes:
    points: np.ndarray
    indices: np.ndarray
    preference: np.ndarray
    d2: np.ndarray

    @classmethod
    def select(cls, system, coords, scores, limit=48):
        if (
            len(scores) != len(coords)
            or limit < 1
            or not len(scores)
            or not np.isfinite(scores).all()
            or not np.isfinite(coords).all()
        ):
            raise ValueError("Invalid poses or scores")
        indices = np.argsort(-scores, kind="stable")[:limit]
        pts = coords[indices]
        z = (scores[indices] - scores[indices[0]]) / max(0.05, np.std(scores))
        return cls(pts, indices, z, pair_distances(pts, system.symmetry))

    def weights(self, confidence=2.5):
        w = np.exp(np.maximum(-80.0, confidence * self.preference))
        return w / w.sum()

    def expected(self, bandwidth=1.5, confidence=2.5, density_discount=0.0):
        """Expected probability of capturing the binding mode under a radial kernel."""
        p = self.weights(confidence)
        scale = 0.5 / bandwidth**2
        if density_discount:
            density = np.exp(-self.d2 * 0.5 / 0.85**2).sum(axis=1)
            p = p / density**density_discount
        return (np.exp(-scale * self.d2) @ p) / p.sum()

    def mean(self, system, index, bandwidth=1.6, confidence=2.5):
        """Fit a nearby mean pose in torsion space, keeping rings and bonds rigid."""
        x = self.points[index]
        w = self.weights(confidence) * np.exp(-0.5 * self.d2[index] / bandwidth**2)
        neighbors, dist = closest(x, self.points, system.symmetry)
        if not np.allclose(dist, self.d2[index], atol=1.0e-7):
            raise ValueError("Inconsistent symmetry matching")
        residual = (w / w.sum()) @ (neighbors - x).reshape(len(w), -1)
        jac = eddy.jacobian(x, system.hinges)
        delta = np.linalg.solve(metric(jac), jac.T @ residual)
        return eddy.move(x, system.hinges, cap(jac, delta, radius=0.9, turn=0.45))
