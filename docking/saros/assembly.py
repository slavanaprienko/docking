"""Choose among independently supported orientations and adjust the chosen pose."""

import numpy as np
from docking.rapids import ford, sluice, wick
from docking.tributary import eddy
from . import require


def decide(value, previous, margin):
    if (
        value.ndim != 1
        or not np.isfinite(value).all()
        or not 0 <= previous < len(value)
    ):
        raise ValueError("Incomplete choice")
    j = int(value.argmax())
    return j if value[j] > value[previous] + margin else previous


def adjust(system, moved, guard):
    return wick.ease(system, guard.retract(moved, 0.80), guard)


def offset(xyz, maps, chosen, probs):
    require(
        xyz.ndim == 3
        and xyz.shape[-1] == 3
        and 0 <= chosen < len(xyz)
        and probs.shape == (len(xyz),)
        and np.isfinite(xyz).all()
        and np.all(probs >= 0)
        and probs[chosen] > 0
        and abs(probs.sum() - 1) < 1e-8,
        "Invalid position distribution",
    )
    x = xyz[chosen]
    mapped, d = ford.closest(x, xyz, maps)
    shell = np.exp(-0.5 * ((np.sqrt(d) - 2.0) / 0.6) ** 2)
    shell[chosen] = 1.0
    w = probs * shell
    return (w / w.sum()) @ (mapped - x).reshape(len(w), -1)


def movement(system, guard, points, idx, p):
    """Fit a bounded rigid and torsional step toward alternatives near 2 Å."""
    x = points[idx]
    residual = offset(points[: len(p)], system.symmetry, idx, p)
    j = eddy.jacobian(x, system.hinges)
    delta = np.linalg.solve(sluice.metric(j), j.T @ residual)
    trial = sluice.cap(j, delta, radius=0.65, turn=0.32)
    y = (
        eddy.move(x, system.hinges, trial)
        if np.max(np.abs(trial)) >= 1.0e-10
        else x.copy()
    )
    return adjust(system, y, guard)
