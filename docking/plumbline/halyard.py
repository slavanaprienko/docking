"""Halyard projects the radial Leeway field onto rotations about flexible bonds.

Only geometric operations from Shearwater are used. The force field is
identical for rigid and flexible motion. Line search bounds the displacement
and rejects new intraligand clashes across each moving joint.
"""

import numpy as np
from docking.refine.shearwater import joints, frame, solve, apply, contact_floor
from .leeway import field, NAMES


def bend(graph, encoded, center, force, *, stiffness=10.0, limit=0.85):
    positions = encoded.ligand[..., :3]
    axes = joints(graph)
    if not len(axes.a):
        return force.shift(encoded, center)
    displacement = field(encoded, center) @ np.array([force.weights[k] for k in NAMES])
    step = solve(frame(positions, axes), displacement, stiffness=stiffness, max_turn=0.25)
    result = positions.copy()
    floor = contact_floor(positions, axes)
    active = np.ones(len(positions), bool)
    for fraction in (1.0, 0.5, 0.25):
        moved = apply(positions, axes, step * fraction)
        valid = active & (np.square(moved - positions).sum(2).mean(1) <= limit**2)
        valid &= (contact_floor(moved, axes) >= floor - 0.025).all(1)
        result[valid] = moved[valid]
        active &= ~valid
        if not active.any():
            break
    return result


def advance(graph, encoded, center, force, *, flexible=False, steps=1):
    if steps not in (1, 2, 3):
        raise ValueError("Expected one to three force updates")
    origin = encoded.ligand[..., :3]
    x = origin
    for iteration in range(steps):
        atoms = encoded.with_poses(x) if iteration else encoded
        shifted = bend(graph, atoms, center, force) if flexible else force.shift(atoms, center)
        ok = np.square(shifted - origin).sum(2).mean(1) <= 1.25**2
        x = np.where(ok[:, None, None], shifted, x)
    return x
