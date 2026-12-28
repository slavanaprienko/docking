"""Bellows. Estimate how the surrounding pocket restricts ligand motion.

This is a dimensionless harmonic-contact model. The Jacobian spans translations,
rotations and the engine's rotatable bonds. No force-field frequencies or
thermodynamic entropies are inferred. Compare poses of a single query.
"""

import numpy as np
from docking.tributary import eddy, chemistry
from . import sites

K = chemistry.K
BLOCKS = ("packing", "anchor", "oil", "squeeze")
MEASURES = (
    "rigid",
    "rotation",
    "hinges",
    "weak",
    "strong",
    "isotropy",
    "volume",
    "relief",
    "shift",
    "internal",
    "pressure",
    "worst",
)
NAMES = [f"bellows.{a}.{b}" for a in BLOCKS for b in MEASURES]


class Contacts:
    def __init__(self, system):
        ligand = sites.types(system)
        self.kind = ligand[:, 0].astype(int)
        self.rec = system.protein[:, 3].astype(int)
        self.atom = system.protein[:, :3]
        self.ld = ligand[:, 2].astype(bool)
        self.la = ligand[:, 3].astype(bool)
        self.rd = np.isin(self.rec, [K[x] for x in ("NH", "N+", "OH", "NHx")])
        self.ra = np.isin(self.rec, [K[x] for x in ("O", "O-", "OH", "NHx", "Na")])
        self.rmetal = self.rec == K["M"]
        oil = [K[x] for x in ("C", "ar", "S", "X", "F")]
        self.loil = np.isin(self.kind, oil)
        self.roil = np.isin(self.rec, oil)
        self.hinges = system.hinges

    def samples(self, g, x):
        i, j, u, d, _ = g.pairs(x, 1.9)
        hb = (self.la[i] & self.rd[j]) | (self.ld[i] & self.ra[j])
        metal = self.la[i] & self.rmetal[j]
        hydrophobic = self.loil[i] & self.roil[j]
        reference = np.where(metal, 2.23, np.where(hb, 2.87, g.scale[i, j] + 0.21))
        residual = d - reference
        broad = np.exp(-0.5 * ((residual - 0.15) / 0.70) ** 2)
        polarized = (hb | metal) * np.exp(-0.5 * (residual / 0.39) ** 2)
        dry = broad * hydrophobic
        tight = np.exp(-0.5 * (np.maximum(0.0, residual + 0.16) / 0.31) ** 2)
        weights = np.stack([broad, polarized, dry, tight])
        return i, u, residual, weights

    def evaluate(self, g, x):
        i, u, r, weights = self.samples(g, x)
        j = eddy.jacobian(x, self.hinges)
        v = j.reshape(len(x), 3, -1)
        projection = np.einsum("ij,ijk->ik", u, v[i])
        # The metric measures squared heavy-atom RMS displacement. Weak
        # diagonal stiffness regularizes nearly redundant rigid and rotor axes.
        metric = j.T @ j / len(x)
        metric.flat[:: len(metric) + 1] += np.r_[
            [0.02] * 3, [0.08] * 3, [0.12] * len(self.hinges)
        ]
        L = np.linalg.cholesky(metric)
        whitener = np.linalg.solve(L, np.eye(len(metric))).T
        return response(projection @ whitener, r, weights, j @ whitener)


def response(projection, gaps, weights, jac):
    # V = log(det(I + C))/2 is the log volume removed from a unit
    # Gaussian configuration by positive semidefinite contact springs.
    # Cholesky pivots telescope so we can inspect the extra cost of turns
    # and torsions conditional on the earlier degrees of freedom.
    if (
        np.min(weights, initial=0.0) < 0
        or projection.shape[0] != len(gaps)
        or weights.shape != (len(BLOCKS), len(gaps))
    ):
        raise ValueError("Unexpected spring matrix")
    k = projection.shape[1]
    c = (projection.T[None, :, :] * weights[:, None, :]) @ projection
    c += np.eye(k)
    pivots = np.log(np.diagonal(np.linalg.cholesky(c), axis1=1, axis2=2))
    eigen = np.linalg.eigvalsh(c[:, :6, :6])
    volume = pivots.sum(1)
    # Penalize only compression when measuring the residual stress.
    force = (weights * np.maximum(-gaps, 0.0)) @ projection
    delta = np.linalg.solve(c, force[:, :, None])[:, :, 0]
    move = (delta @ jac.T).reshape(len(BLOCKS), -1, 3)
    magnitude = np.einsum("ijk,ijk->ij", move, move)
    x = np.column_stack(
        [
            pivots[:, :6].sum(1),
            pivots[:, 3:6].sum(1),
            pivots[:, 6:].sum(1),
            np.log(eigen[:, 0]),
            np.log(eigen[:, -1]),
            np.log(eigen[:, -1] / eigen[:, 0]),
            volume / float(k),
            np.sum(force * delta, 1),
            np.sqrt(magnitude.mean(1)),
            np.linalg.norm(delta[:, 6:], axis=1),
            np.sum(weights * np.maximum(-gaps, 0.0) ** 2, 1),
            np.sqrt(magnitude.max(1)),
        ]
    )
    if not np.isfinite(x).all() or x.size != len(NAMES):
        raise ValueError("Invalid pocket response")
    return x.ravel()


def measure(system, guard, positions):
    contacts = Contacts(system)
    return np.stack([contacts.evaluate(guard, x) for x in positions]).astype("f")
