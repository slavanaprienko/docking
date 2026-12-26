"""Sounding measures how unusual each contact is for this ligand and pocket.

A ligand with one exposed donor has different opportunities from one with ten.
Compare the same physical term across the raw poses of this query, without
looking up a protein or fitting a per-pocket calibration. Smoothly bound rare
outliers and keep the original units in the absolute part of the score.
"""

import numpy as np
from .basis import Terms
from .laws import project


def contrast(terms):
    core = project(terms, "core")
    selected = [
        i
        for i, k in enumerate(core.names)
        if k.startswith(("local.", "site.", "angular.")) and "intramolecular" not in k
    ]
    # Means are over all distinct poses, before selecting any fitting subset.
    x = core.matrix[:, selected].astype(np.float64)
    if not len(x) or not len(selected) or not np.isfinite(x).all():
        raise ValueError("Expected finite physical contact terms")
    x -= x.mean(0)
    sd = np.sqrt(np.mean(x * x, axis=0) + 0.01**2)
    matrix = 2.0 * np.tanh(0.5 * x / sd)
    return Terms(tuple("sounding." + core.names[i] for i in selected), matrix.astype(np.float32))
