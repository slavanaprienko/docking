"""Serialize the radial part of Leeway for the native search grid.

The six knot locations and widths are the fixed basis of the force fit.
No new coefficients are learned. Global box forces do not belong in a pair
potential and apply only during the final motion.
"""

from dataclasses import dataclass
from pathlib import Path

from .leeway import CHANNELS, NAMES, RADII, Leeway


def write(path: Path, force: Leeway):
    if not isinstance(force, Leeway) or len(RADII) != 6 or len(CHANNELS) != 11:
        raise ValueError("Expected eleven force channels and six shells")
    with path.open("x") as stream:
        print("UNDERTOW1", file=stream)
        for i, shell in enumerate(RADII):
            values = [
                force.weights[NAMES[i + len(RADII) * j]] for j in range(len(CHANNELS))
            ]
            print(*shell, *values, file=stream)


# The third pass reuses the conformer set generated for pass two. The control
# changes the grid and random seed without perturbing the potential.


@dataclass(frozen=True)
class Current:
    seed_offset: int
    spacing: float
    strength: float


CURRENTS = {
    "same": Current(14, 0.60, 1.0),
    "shifted": Current(54, 0.45, 0.7),
    "unbiased": Current(54, 0.45, 0.0),
}
