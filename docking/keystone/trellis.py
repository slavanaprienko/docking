"""Trellis. Evaluate enclosure, polar competition and buried orientation."""

import numpy as np
from . import sites, _trellis


def measure(system, positions):
    names = _trellis.names()
    x = _trellis.measure(
        system.box,
        system.protein,
        sites.types(system),
        system.edges,
        system.hinges,
        positions,
    )
    if (
        len(set(names)) != 84
        or x.shape != (len(positions), 84)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Unexpected physical measurements")
    return names, x.astype("f")
