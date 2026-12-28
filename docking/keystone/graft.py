"""Graft. Recompute the empirical score after changing the ligand placement.

Measure the response to perturbations with the common 609 physical terms.
For placement and for the change in energy, include the additional channels.
The second-stage coefficients do not enter candidate generation.
"""

import numpy as np
from docking.rapids import ford, cairn
from . import dovetail, sites, skin, trellis, resonance


def table(system, pocket, field, guard, xyz, design, rank, force, limit=9):
    if (
        design.shape != (len(xyz), 693)
        or np.shape(rank) != (693,)
        or not np.isfinite(rank).all()
        or limit not in (5, 9)
    ):
        raise ValueError("Expected Trellis terms")
    scores = design @ rank
    modes = ford.Modes.select(system, xyz, scores)
    index = dovetail.regions(modes, limit)
    ids = modes.indices[index]
    original = design[ids]
    _, moved, safe, fixed = dovetail.placements(
        system, field, guard, modes, index, force
    )
    polar, xp = sites.measure(system, fixed)
    surface, xs = skin.measure(system, fixed)
    extra, xt = trellis.measure(system, fixed)
    raw, _ = pocket.measurements(
        fixed, np.zeros((len(fixed), 2)), np.zeros((len(fixed), len(system.hinges)))
    )
    measured = np.column_stack([cairn.reduce_pairs(raw.astype("f")), xp, xs, xt])
    keep = [*resonance.ACTIVE, *range(373, 693)]
    refined = scores[ids] + (measured - original)[:, keep] @ rank[keep]
    repeat = np.stack([field.step(x, force, 1.0) for x in fixed])

    def support(c, r):
        mass = np.exp(-0.5 * modes.d2[index] / r**2) * modes.weights(c)
        return np.log(np.maximum(mass.sum(1), 1.0e-14))

    base = np.column_stack(
        [
            support(2.5, 1.05),
            support(0.0, 1.05),
            scores[ids],
            modes.preference[index],
            support(2.5, 0.75),
            support(2.5, 1.7),
            np.log1p(index),
            original[:, 2],
            refined,
            np.linalg.norm(safe - moved, axis=2).max(1),
            [guard.gap(x) for x in fixed],
            dovetail.rms(repeat - fixed),
            dovetail.rms(fixed - xyz[ids]),
        ]
    )
    stability = resonance.measure(system, pocket, fixed, rank[:609])
    names = [*dovetail.SIMPLE, *polar, *surface, *extra, *resonance.NAMES]
    x = np.column_stack([base, xp, xs, xt, stability]).astype("f")
    if x.shape != (len(fixed), len(names)) or not np.isfinite(x).all():
        raise ValueError("Invalid re-evaluation")
    return fixed, x, names
