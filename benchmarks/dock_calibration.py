"""Fixed bounded calibration of favorable native docking scores."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ResidualPercentile:
    center: float
    intercept: float
    slope: float
    residuals: np.ndarray

    @classmethod
    def fit(cls, heavy, favorable):
        heavy = np.asarray(heavy, dtype=float)
        favorable = np.asarray(favorable, dtype=float)
        if heavy.shape != favorable.shape or heavy.ndim != 1 or not np.isfinite(heavy).all():
            raise ValueError("invalid heavy-atom counts or docking scores")
        usable = np.isfinite(favorable)
        if np.count_nonzero(usable) < 3:
            raise ValueError("docking calibration needs at least three finite scores")
        h, y = heavy[usable], favorable[usable]
        center, intercept = float(h.mean()), float(y.mean())
        d = h - center
        variance = float(d @ d)
        slope = float(d @ (y - intercept)) / variance if variance else 0.
        return cls(center, intercept, slope, np.sort(y - intercept - slope * d))

    @property
    def denominator(self):
        return 2 * len(self.residuals)

    def evaluate(self, heavy, favorable):
        favorable = np.asarray(favorable, dtype=float)
        residual = favorable - self.intercept - self.slope * (np.asarray(heavy) - self.center)
        left = np.searchsorted(self.residuals, residual, side="left")
        right = np.searchsorted(self.residuals, residual, side="right")
        return np.where(np.isfinite(favorable), left + right, 0)


def midranks_twice(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    end = np.cumsum(counts)
    return (2 * end - counts + 1)[inverse]
