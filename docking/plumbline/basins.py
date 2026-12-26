"""Estimate basin support across near-degenerate solutions in the receptor frame."""

from dataclasses import dataclass
from functools import cached_property
import math

import numpy as np
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class Rule:
    """Width and duplicate radius are in Å, temperature in fitted score units."""

    width: float = 1.4
    temperature: float = 1.0
    attenuation: float = 0.5
    fraction: float = 0.5
    duplicate: float = 0.6
    limit: int = 128

    def __post_init__(self):
        if (
            not all(math.isfinite(x) and x > 0 for x in (self.width, self.temperature, self.duplicate))
            or not 0 <= self.fraction <= 1
            or not 0 <= self.attenuation <= 1
            or type(self.limit) is not int
            or not 1 <= self.limit <= 1152
        ):
            raise ValueError("Invalid basin parameters")


class Basins:
    def __init__(self, xyz, scores, *, limit, graph=None):
        self.scores = np.asarray(scores, dtype=float)
        self.ids = np.argsort(-self.scores, kind="stable")[:limit]
        self.xyz = np.asarray(xyz[self.ids], dtype=float)
        self.graph = graph
        if (
            self.scores.shape != (len(xyz),)
            or self.xyz.ndim != 3
            or self.xyz.shape[-1] != 3
            or min(self.xyz.shape) < 1
            or not np.isfinite(self.scores).all()
            or not np.isfinite(self.xyz).all()
        ):
            raise ValueError("Invalid coordinates or scores")

    @cached_property
    def distance2(self):
        # Never fit or superimpose the poses: a translation should count.
        x = self.xyz.reshape(len(self.ids), -1)
        n = self.xyz.shape[1]
        d2 = cdist(x, x, "sqeuclidean")
        if self.graph is not None:
            if self.graph.GetNumAtoms() != n:
                raise ValueError("Atom order disagrees with the graph")
            for match in self.graph.GetSubstructMatches(
                self.graph, uniquify=False, useChirality=True, maxMatches=64
            ):
                if match != tuple(range(n)):
                    y = self.xyz[:, match].reshape(x.shape)
                    np.minimum(d2, cdist(x, y, "sqeuclidean"), out=d2)
        return np.minimum(d2, d2.T) / n

    def free_energy(self, rule):
        if not rule.fraction:
            return self.scores.copy()
        ids = self.ids[: rule.limit]
        d2 = self.distance2[: len(ids), : len(ids)]
        repeated = np.exp(-0.5 * d2 / rule.duplicate**2).sum(0)
        logit = (self.scores[ids] - self.scores[ids[0]]) / rule.temperature
        weights = np.exp(logit) / repeated**rule.attenuation
        support = np.exp(-0.5 * d2 / rule.width**2) @ weights
        z = (1.0 - rule.fraction) * logit + rule.fraction * np.log(np.maximum(support, 1.0e-100))
        # Retain the order of candidates outside the integrated energy window.
        values = self.scores.copy()
        values[ids] = values[ids[-1]] + rule.temperature * (z - z.min())
        return values
