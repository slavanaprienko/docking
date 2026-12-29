"""Measure local stability under rotation, translation and internal torque."""

import numpy as np
from scipy.linalg import solve_triangular
from docking.rapids import sluice
from docking.tributary import eddy
from . import libration, require

WIDTH = 62


def channels(v, n):
    require(v.shape == (libration.WIDTH,) and n > 0, "Wrong score terms")
    block = v.reshape(-1, 12)
    raw = block.sum(0)
    total = v.sum()
    return [
        total,
        total / n,
        *block[:6].sum(1),
        block[6:].sum(),
        raw[:8].sum(),
        raw[8:].sum(),
        raw[:3].sum(),
        raw[3:6].sum(),
        raw[6:8].sum(),
    ]


def masks(system):
    atoms = list(system.mol.GetAtoms())
    polar = np.array([a.GetAtomicNum() in {7, 8, 16} for a in atoms])
    return (
        ~polar,
        polar,
        np.array([a.IsInRing() for a in atoms]),
        np.array([len(v) == 1 for v in system.edges]),
    )


def summarize(v, groups):
    d = np.linalg.norm(v.reshape(-1, 3), axis=1)
    tail = np.sort(d)[-max(1, len(d) // 5) :]
    return [
        np.sqrt(np.mean(d * d)),
        d.mean(),
        d.max(),
        tail.mean(),
        *(d[mask].mean() if mask.any() else 0.0 for mask in groups),
    ]


def probes(x):
    """Six paired rigid displacements of similar heavy atom RMS length."""
    centered = x - x.mean(0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    for axis in axes.T:
        for sign in (-1, 1):
            yield x + sign * 0.40 * axis
    for axis in axes.T:
        r = np.sqrt(np.mean(np.sum(np.cross(centered, axis) ** 2, axis=1)))
        theta = min(0.28, 0.4 / max(r, 1e-4))
        for sign in (-1, 1):
            yield centered @ eddy.rotation(sign * theta * axis) + x.mean(0)


def stability(v):
    left, right = v.reshape(3, 2).T
    return [v.mean(), abs(left - right).mean(), max(0.0, -v.min()), v.max()]


def measure(potential, x, beta, guard, groups):
    require(
        beta.shape == (libration.WIDTH,) and np.isfinite(beta).all(),
        "Wrong contact weights",
    )
    system = potential.system
    hinges = system.hinges
    j, chol, map_ = libration.tangent(x, hinges)
    phi, raw = potential.batch(x[None], True)
    score = phi[0] * beta
    force = raw[0] @ beta
    projection = map_ @ force
    free = solve_triangular(chol.T, projection, lower=False)
    delta = sluice.cap(j, free, radius=0.65, turn=0.32)
    motion = j @ delta
    strain = force - j @ free
    magnitude = force @ force
    available = projection @ projection
    stress = [
        magnitude,
        available,
        strain @ strain,
        *(np.linalg.norm(delta[r]) for r in (slice(3), slice(3, 6), slice(6, None))),
        motion @ force,
        available / max(magnitude, 1.0e-12),
    ]
    moved = eddy.move(x, hinges, delta)
    final = guard.retract(moved, 0.8)
    values = (
        potential.batch(np.stack((moved, final, *probes(x))), False)[0] @ beta
        - score.sum()
    )
    a, b = values[:2]
    gain = (final - x).ravel() @ force
    basin = [
        a,
        b,
        gain,
        np.linalg.norm(final - moved),
        np.linalg.norm(moved - x),
        a - b,
        b / max(0.1, abs(gain)),
        guard.gap(final),
        *stability(-values[2:8]),
        *stability(-values[8:]),
    ]
    vec = np.array(
        [
            *channels(score, len(x)),
            *stress,
            *(q for value in (force, motion, strain) for q in summarize(value, groups)),
            *basin,
        ]
    )
    require(vec.shape == (WIDTH,) and np.isfinite(vec).all(), "Incomplete response")
    return vec
