"""An empirical contact potential with analytic coordinate derivatives.

The derivative is projected in the metric of permitted molecular motions.
Only reference-free coordinate operations are defined in this module.
"""

from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from docking.tributary import eddy
from docking.rapids import sluice, wick
from research.tributary.kit import sha
from . import _libration
from .samples import require

WIDTH = _libration.width
RADIAL = np.flatnonzero(np.arange(WIDTH) % _libration.group < _libration.radial)
SETS = dict(radial=RADIAL, oriented=np.arange(WIDTH))


def source():
    root = Path(eddy.__file__).parent / "native"
    return dict(
        code=sha(__file__),
        terms=sha(Path(__file__).with_suffix(".cpp")),
        geometry=sha(root / "geometry.hpp"),
        types=sha(root / "chemistry.hpp"),
        motion=sha(eddy.__file__),
        constraints=sha(sluice.__file__),
        internal=sha(wick.__file__),
        width=WIDTH,
    )


def tangent(x, hinges):
    j = eddy.jacobian(x, hinges)
    chol = np.linalg.cholesky(sluice.metric(j))
    # With H=L L^T, solve for the coefficient of the whitened tangent L^T dq.
    return j, chol, solve_triangular(chol, j.T, lower=True)


class Potential:
    def __init__(self, system):
        self.system = system
        self.terms = _libration.Contact(system.protein, system.ligand, system.edges)

    def batch(self, xyz, derivatives):
        values, jac = self.terms.evaluate(xyz, derivatives)
        require(
            values.shape == (len(xyz), WIDTH)
            and np.isfinite(values).all()
            and np.isfinite(jac).all(),
            "Incomplete energy or derivative",
        )
        return values, jac

    def example(self, x, target):
        _, _, a = tangent(x, self.system.hinges)
        grad = self.batch(x[None], True)[1][0]
        return a @ grad, a @ (target - x).ravel()

    def step(self, x, beta, scale=1.0):
        require(beta.shape == (WIDTH,) and np.isfinite(beta).all(), "Wrong energy")
        j, chol, a = tangent(x, self.system.hinges)
        grad = self.batch(x[None], True)[1][0]
        rhs = a @ (grad @ beta)
        delta = solve_triangular(chol.T, rhs, lower=False) * scale
        delta = sluice.cap(j, delta, radius=0.65, turn=0.32)
        return eddy.move(x, self.system.hinges, delta)

    def adjust(self, x, beta, guard, steps=3):
        require(steps >= 1, "No motion")
        for k in range(steps):
            # A single full correction and up to two damped corrections.
            moved = self.step(x, beta, 1.0 if k == 0 else 0.6)
            x = wick.ease(self.system, guard.retract(moved, 0.80), guard)
            yield x
