"""Spindrift averages forces and pose displacements in the receptor frame.

First map symmetry-equivalent atoms onto the same sites. Then estimate a
displacement from nearby alternatives, restricting the output to translation,
rotation and the ligand's rotatable bonds. Averaging Cartesian coordinates
directly would distort bond lengths and rings.
"""

from dataclasses import dataclass

import numpy as np
from docking.refine import shearwater as joints


@dataclass(frozen=True)
class Drift:
    width: float = 1.5
    stiffness: float = 8.0
    max_turn: float = 0.2
    max_motion: float = 0.6
    clash_slack: float = 0.025


def reorder(graph, xyz, index):
    """Fix the spatial frame and minimize squared error over graph symmetries."""
    current = xyz[index]
    total = np.square(xyz - current).sum((1, 2))
    sites = xyz.copy()
    for perm in graph.GetSubstructMatches(graph, uniquify=False, useChirality=True, maxMatches=64):
        if perm == tuple(range(len(current))):
            continue
        other = xyz[:, perm]
        d2 = np.square(other - current).sum((1, 2))
        update = d2 < total
        total[update] = d2[update]
        sites[update] = other[update]
    return sites, total / len(current)


def move(graph, xyz, scores, index, rule=Drift(), *, robust=False):
    """Estimate a local mean by projecting onto a physically accessible step."""
    x = np.asarray(xyz, dtype=float)
    s = np.asarray(scores, dtype=float)
    if (
        x.shape != (len(s), graph.GetNumAtoms(), 3)
        or s.ndim != 1
        or not 0 <= index < len(x)
        or not np.isfinite(s).all()
        or not np.isfinite(x).all()
        or not all(np.isfinite(v) and v > 0 for v in vars(rule).values())
    ):
        raise ValueError("Invalid displacement inputs")
    start = x[index : index + 1]
    sites, d2 = reorder(graph, x, index)
    offset = sites - start
    log_mass = s - s.max() - 0.5 * d2 / rule.width**2
    mass = np.exp(log_mass - log_mass.max())[:, None]
    if robust:
        # Reduce the leverage of conformers whose terminal groups disagree.
        mass = mass / (1.0 + np.square(offset).sum(2) / rule.width**2)
    proposal = np.einsum("ij,ijk->jk", mass / mass.sum(0, keepdims=True), offset)
    axes = joints.joints(graph)
    delta = joints.solve(
        joints.frame(start, axes), proposal[None], stiffness=rule.stiffness, max_turn=rule.max_turn
    )
    floor = joints.contact_floor(start, axes) - rule.clash_slack
    for scale in (1.0, 0.5, 0.25):
        candidate = joints.apply(start, axes, delta * scale)
        if np.square(candidate - start).sum(2).mean() <= rule.max_motion**2 and np.all(
            joints.contact_floor(candidate, axes) >= floor
        ):
            return candidate[0]
    return start[0]
