"""Resolve the gradient of the directional contact potential in ligand coordinates."""

import numpy as np
from scipy.linalg import solve_triangular
from docking.tributary import eddy
from docking.rapids import sluice, wick
from . import _libration, require

WIDTH = _libration.width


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

    def step(self, x, beta, scale=1.0):
        require(beta.shape == (WIDTH,) and np.isfinite(beta).all(), "Wrong energy")
        j, chol, a = tangent(x, self.system.hinges)
        grad = self.batch(x[None], True)[1][0]
        rhs = a @ (grad @ beta)
        delta = solve_triangular(chol.T, rhs, lower=False) * scale
        delta = sluice.cap(j, delta, radius=0.65, turn=0.32)
        return eddy.move(x, self.system.hinges, delta)

    def adjust(self, x, beta, guard):
        return wick.ease(self.system, guard.retract(self.step(x, beta), 0.80), guard)
