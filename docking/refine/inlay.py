"""Inlay scores how well a candidate fills a previously occupied site."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class Inlay:
    points: np.ndarray
    elements: np.ndarray

    def __post_init__(self):
        points = np.ascontiguousarray(self.points, dtype=float)
        elements = np.asarray(self.elements, dtype=int)
        if (not len(points) or points.shape != (len(elements), 3)
                or not np.isfinite(points).all() or np.any(elements < 2)):
            raise ValueError("Inlay requires positioned heavy atoms from a site ligand")
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "elements", elements)

    def score(self, poses, elements):
        """Measure both coverage and fit, with a bonus for matching atom types."""
        xyz = np.asarray(poses)
        types = np.asarray(elements)
        if xyz.ndim != 3 or xyz.shape[1:] != (len(types), 3) or not len(types):
            raise ValueError("Inlay pose dimensions and atom types disagree")
        # Polar heteroatoms and halogens can partly substitute for one another
        # within each family. A different element still contributes to shape.
        family = {7: 7, 8: 7, 16: 7, 9: 9, 17: 9, 35: 9, 53: 9}
        query = np.array([family.get(z, z) for z in types])
        site = np.array([family.get(z, z) for z in self.elements])
        cost = np.where(types[:, None] == self.elements, 0.,
                        np.where(query[:, None] == site, 1., 3.5))
        # Limit temporary storage when a library contains large molecules.
        batch = max(1, 131072 // cost.size)
        scores = np.empty(len(xyz))
        for i in range(0, len(xyz), batch):
            part = xyz[i:i + batch]
            d = cdist(part.reshape(-1, 3), self.points, "sqeuclidean")
            d = d.reshape(len(part), *cost.shape)
            d += cost
            fit = np.exp(-d.min(axis=2) / 4.5).mean(axis=1)
            coverage = np.exp(-d.min(axis=1) / 4.5).mean(axis=1)
            scores[i:i + batch] = (fit + coverage) * .5
        return scores

    def adjustment(self, poses, elements):
        scores = self.score(poses, elements)
        return 9.0 * (scores - scores.mean())
