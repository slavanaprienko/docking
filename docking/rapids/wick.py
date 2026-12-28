"""Resolve severe intraligand contacts involving idealized hydrogen atoms.

The docking search uses heavy atoms. A change of torsions can leave enough
room for the heavy atoms but put their attached hydrogens on top of each
other. Treat a hydrogen as part of the rigid unit containing its parent.
"""

import numpy as np
from rdkit import Chem

from docking.tributary import eddy
from docking.tributary.output import positioned
from .sluice import Clearance, cap, metric, project


class Hydrogens:
    def __init__(self, system):
        self.mol = system.mol
        self.hinges = system.hinges
        self.n = self.mol.GetNumAtoms()
        all_atoms = Chem.AddHs(self.mol)
        # RDKit appends hydrogens after the original graph.
        self.parent = np.array(
            [
                all_atoms.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx()
                for i in range(self.n, all_atoms.GetNumAtoms())
            ],
            dtype=int,
        )
        i, j = np.triu_indices(all_atoms.GetNumAtoms(), 1)
        keep = (j >= self.n) & (Chem.GetDistanceMatrix(all_atoms)[i, j] >= 4)
        self.i, self.j = i[keep], j[keep]
        radii = Chem.GetPeriodicTable()
        r = np.array([radii.GetRvdw(a.GetAtomicNum()) for a in all_atoms.GetAtoms()])
        self.scale = r[self.i] + r[self.j]

    def positions(self, xyz):
        result = (
            Chem.AddHs(positioned(self.mol, xyz), addCoords=True)
            .GetConformer()
            .GetPositions()
        )
        if (
            result.shape != (self.n + len(self.parent), 3)
            or not np.isfinite(result).all()
        ):
            raise ValueError("Missing idealized hydrogen coordinates")
        return result

    def minimum(self, points):
        d = np.linalg.norm(points[self.i] - points[self.j], axis=1)
        return (d / self.scale).min(initial=1.0)

    def jacobian(self, points, jac):
        """Differentiate the motion of each attached atom, including bond-axis atoms."""
        y = points[self.n :]
        extra = np.zeros((len(y), 3, jac.shape[1]))
        extra[:, :, :3] = np.eye(3)
        r = y - points[: self.n].mean(axis=0)
        for i, b in enumerate(np.eye(3)):
            extra[:, :, 3 + i] = np.cross(b, r)
        for k, (u, v, _, _, _, *moving) in enumerate(self.hinges):
            take = np.isin(self.parent, moving)
            direction = eddy.unit(points[v] - points[u])
            extra[take, :, 6 + k] = np.cross(direction, y[take] - points[v])
        return np.concatenate((jac.reshape(self.n, 3, -1), extra))


def inequalities(points, jac, i, j, limit):
    vec = points[i] - points[j]
    dist = np.linalg.norm(vec, axis=1)
    mask = limit - dist > -0.07
    normals = vec[mask] / np.maximum(dist[mask, None], 1.0e-9)
    axes = np.einsum("ab,abc->ac", normals, jac[i[mask]] - jac[j[mask]])
    return axes, (limit - dist)[mask]


def ease(system, xyz, guard=None, *, threshold=0.55, clearance=0.65):
    if not 0 < threshold <= clearance <= 1.0:
        raise ValueError("Invalid distances")
    if not system.hinges:
        return xyz
    h = Hydrogens(system)
    y = h.positions(xyz)
    if h.minimum(y) >= threshold:
        return xyz
    if guard is None:
        guard = Clearance(system)
    best = xyz
    score = np.inf
    x = xyz
    for k in range(7):
        u = eddy.jacobian(x, system.hinges)
        jac = h.jacobian(y, u)
        ha, hb = inequalities(y, jac, h.i, h.j, clearance * h.scale)
        aa, ab = inequalities(x, jac, guard.i, guard.j, 0.78 * guard.intra)
        a, b, axis, dist, _ = guard.pairs(x, 0.825)
        pa = np.einsum("ab,abc->ac", axis, jac[a])
        pb = 0.80 * guard.scale[a, b] - dist
        cost = sum(
            float(np.maximum(gap, 0.0) @ np.maximum(gap, 0.0)) * w
            for gap, w in ((hb, 1.0), (ab, 3.0), (pb, 6.0))
        )
        if cost < score:
            best, score = x, cost
        if k == 6 or cost < 1.0e-7:
            break
        matrix = np.concatenate([ha, aa, pa])
        rhs = np.concatenate([hb, ab, pb])
        step = cap(u, project(metric(u), matrix, rhs), radius=0.23, turn=0.20)
        if np.max(np.abs(step)) < 1.0e-7:
            break
        x = eddy.move(x, system.hinges, step)
        if np.max(np.linalg.norm(x - xyz, axis=1)) > 0.65:
            break
        y = h.positions(x)
    return best if best is xyz else guard.retract(best, 0.80)
