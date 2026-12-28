"""Lagoon. Estimate exposed receptor area and possible water displacement."""

import numpy as np
from . import _lagoon, sites


def measure(system, positions):
    names = _lagoon.names()
    x = _lagoon.measure(system.box, system.protein, sites.types(system), positions)
    if x.shape != (len(positions), len(names)) or not np.isfinite(x).all():
        raise ValueError("Invalid receptor surface features")
    return names, x.astype(np.float32)
