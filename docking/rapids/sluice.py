"""Project suggested rigid and torsional shifts away from steric overlaps.

Each offending pair supplies a half space in generalized coordinates. A
minimum-change update in the ligand's atomic displacement metric retracts
offending parts of the motion instead of shrinking every coordinate equally.
"""

import numpy as np
from rdkit import Chem

from docking.tributary import eddy

# Match the receptor element classes assigned during Rill input preparation.
# For unlabelled inorganic centres a small generic coordination sphere is used.
ELEMENTS = (
    "C",
    "C",
    "C",
    "N",
    "N",
    "N",
    "N",
    "O",
    "O",
    "O",
    "S",
    "P",
    "Cl",
    "F",
    "Zn",
    "N",
    "S",
)


def metric(j):
    h = j.T @ j
    h.flat[:: len(h) + 1] += np.r_[[0.4] * 3, [2.0] * 3, [2.5] * (len(h) - 6)]
    return h


def cap(j, delta, radius=0.65, turn=0.32):
    trial = (j @ delta).reshape(-1, 3)
    return delta / max(
        1.0,
        np.max(np.abs(delta[3:])) / turn,
        np.linalg.norm(trial, axis=1).max() / radius,
    )


def project(h, axes, gap, cycles=12):
    """Minimize 1/2 d' H d with axes @ d >= gap via dual coordinate ascent."""
    if len(gap) == 0:
        return np.zeros(len(h))
    inverse = np.linalg.solve(h, axes.T).T
    curvature = np.einsum("ij,ij->i", axes, inverse)
    lam = np.zeros(len(axes))
    d = np.zeros(len(h))
    for _ in range(cycles):
        step = 0.0
        for k in range(len(gap)):
            if curvature[k] < 1e-8:  # two atoms in the same rigid fragment
                continue
            update = max(-lam[k], (gap[k] - axes[k] @ d) / curvature[k])
            lam[k] += update
            d += update * inverse[k]
            step = max(step, abs(update) * np.sqrt(curvature[k]))
        if step < 1e-6:
            break
    return d


class Clearance:
    def __init__(self, system):
        self.hinges = system.hinges
        xyz = system.protein
        types = xyz[:, 3].astype(int)
        self.metal = types == 14
        self.rec = xyz[:, :3]
        self.center = system.box[0]
        self.relative = self.rec - self.center
        self.rec2 = np.einsum("ij,ij->i", self.relative, self.relative)
        tab = Chem.GetPeriodicTable()
        ligand = [a.GetAtomicNum() for a in system.mol.GetAtoms()]
        pro = np.array([tab.GetRvdw(e) for e in ELEMENTS])[types]
        lig = np.array([tab.GetRvdw(e) for e in ligand])
        self.scale = lig[:, None] + pro
        if self.metal.any():
            self.scale[:, self.metal] = np.array(
                [tab.GetRcovalent(e) + tab.GetRcovalent(30) for e in ligand]
            )[:, None]
        self.edges = np.triu_indices(len(lig), 1)
        internal = Chem.GetDistanceMatrix(system.mol)[self.edges] >= 4
        self.i, self.j = (a[internal] for a in self.edges)
        self.intra = lig[self.i] + lig[self.j]

    def near(self, x, tolerance=1.05):
        offset = x - self.center
        r2 = (
            (offset * offset).sum(axis=1)[:, None]
            + self.rec2
            - 2 * offset @ self.relative.T
        )
        i, k = np.nonzero(r2 < (tolerance * self.scale) ** 2)
        return i, k

    def pairs(self, x, tol):
        a, b = self.near(x, tol)
        v = x[a] - self.rec[b]
        d = np.linalg.norm(v, axis=1)
        ratios = d / self.scale[a, b]
        return a, b, v / np.maximum(d[:, None], 1e-12), d, ratios

    def gap(self, x):
        *_, ratios = self.pairs(x, 1.0)
        return ratios.min(initial=1.0)

    def retract(self, xyz, fraction=0.795, steps=4):
        """Resolve clashes by small internal-coordinate moves.

        Hard ring geometry is preserved. Return the best iterate if constraints
        are incompatible or if a motion could leave the local binding mode.
        """
        best = xyz
        violation = np.inf
        x = xyz
        for k in range(steps + 1):
            a, b, axis, d, _ = self.pairs(x, fraction + 0.025)
            gap = fraction * self.scale[a, b] - d
            vec = x[self.i] - x[self.j]
            sep = np.linalg.norm(vec, axis=1)
            free = 0.78 * self.intra - sep
            score = np.sum(np.maximum(gap, 0.0) ** 2) + np.sum(
                np.maximum(free, 0.0) ** 2
            )
            if score < violation:
                best = x
                violation = score
            if k == steps or score < 1.0e-8:
                break
            u = eddy.jacobian(x, self.hinges)
            j = u.reshape(len(x), 3, -1)
            m = free > -0.07
            extra = vec[m] / np.maximum(sep[m, None], 1e-12)

            def row(p, z):
                return np.einsum("ab,abc->ac", p, z)

            matrix = np.concatenate(
                [row(axis, j[a]), row(extra, j[self.i[m]] - j[self.j[m]])]
            )
            rhs = np.concatenate([gap, free[m]])
            delta = project(metric(u), matrix, rhs)
            x = eddy.move(x, self.hinges, cap(u, delta, 0.25, 0.12))
            if np.max(np.linalg.norm(x - xyz, axis=1)) > 0.75:
                break
        return best
