"""Pellicle. Integrate local atom surfaces in ligand-fixed frames."""

import numpy as np
from . import _skin, sites


def measure(system, positions):
    names = _skin.names()
    x = _skin.measure(system.protein, sites.types(system), system.edges, positions)
    if x.shape != (len(positions), len(names)) or not np.isfinite(x).all():
        raise ValueError("Invalid surface contributions")
    return names, x.astype(np.float32)
