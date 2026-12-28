"""Adaptive linear pose scores using only alternative placements of this query."""

from functools import lru_cache
import numpy as np


@lru_cache(maxsize=1)
def columns():
    from docking.tributary.observables import names

    return tuple(i for i, v in enumerate(names()) if not v.startswith("residue."))


def relative(x, mode):
    """A Gaussian noise floor stabilizes rare channels. No saved scalers."""
    if mode == "raw":
        return x
    diff = x - x.mean(axis=0)
    sd2 = np.mean(diff**2, axis=0)
    if mode == "z":
        return diff / np.sqrt(0.04 + sd2)
    if mode == "mix":
        return diff / np.power(0.04 + sd2, 0.25)
    if mode == "limit":
        return np.arcsinh(diff / np.sqrt(0.04 + sd2))
    if mode == "rarity":
        return np.arcsinh(diff / np.sqrt(0.16 + np.abs(x.mean(axis=0))))
    raise ValueError(mode)


def measure(x, distance, mode, context=False):
    y = relative(x[:, columns()], mode)
    if not context:
        return y
    energy = x[:, 0] - x[0, 0]
    rank = np.arange(len(x), dtype=np.float32) / len(x)
    features = [
        rank,
        np.log1p(rank * 32),
        np.sqrt(energy),
        1.0 / (1.0 + energy),
        np.exp(-energy / 3.0),
    ]
    for bw in (1.0, 2.0, 4.0, 8.0):
        affinity = np.exp(-0.5 * (distance / bw) ** 2)
        np.fill_diagonal(affinity, 0.0)
        density = affinity.sum(axis=1)
        features.extend([np.log1p(density), 1.0 / (1.0 + density)])
        for mass in (np.exp(-energy / 2), np.exp(-8 * rank)):
            value = affinity @ mass
            features.extend(
                [value / (0.2 + density), value / mass.sum(), np.log1p(value)]
            )
    features.append(np.minimum(1.0, energy / np.maximum(0.1, energy.mean())))
    return np.column_stack([y, *features]).astype(np.float32)
