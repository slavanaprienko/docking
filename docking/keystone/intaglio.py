"""Measure protein surface area, contact alignment and polar satisfaction."""

import numpy as np
from . import sites, _intaglio


def measure(system, poses):
    names = _intaglio.names()
    x = _intaglio.measure(system.protein, sites.types(system), poses)
    if x.shape != (len(poses), 84) or len(names) != 84 or not np.isfinite(x).all():
        raise ValueError("Invalid protein surface integration")
    return names, x.astype("f")
