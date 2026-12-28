"""Resolve severe intraligand contacts involving idealized hydrogen atoms.

The docking search uses heavy atoms. A change of torsions can leave enough
room for the heavy atoms but put their attached hydrogens on top of each
other. Keep hydrogens with two or more heavy neighbors at the parent in
their local valence geometry. For a terminal group use a sampled envelope
around the chemical bond. It avoids an arbitrary global azimuth for methyl
or hydroxyl hydrogens. The virtual sites are never written to the output.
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
        self.explicit = all_atoms.GetNumAtoms()
        self.terminal = []
        keep = list(range(self.n))
        seen = set()
        for h in range(self.n, self.explicit):
            a = all_atoms.GetAtomWithIdx(h).GetNeighbors()[0].GetIdx()
            atom = self.mol.GetAtomWithIdx(a)
            if atom.GetDegree() >= 2:
                keep.append(h)
                continue
            if a in seen or atom.GetDegree() != 1:
                continue
            seen.add(a)
            b = system.edges[a][0]
            if atom.GetHybridization() == Chem.HybridizationType.SP:
                # A terminal alkynyl H lies on the bond axis.
                self.terminal.append((len(keep), a, b, None, 1.0, 1.06))
                keep.append(h)
                continue
            if (
                self.mol.GetAtomWithIdx(b).GetHybridization()
                == Chem.HybridizationType.SP
            ):
                continue
            # Orient the quadrature by an adjacent heavy bond. Six sites
            # sample the two limiting orientations of a methyl group.
            other = [j for j in system.edges[b] if j != a]
            if not other:
                continue
            c = max(other, key=lambda j: len(system.edges[j]))
            cos = (
                0.5
                if atom.GetHybridization() == Chem.HybridizationType.SP2
                else 1.0 / 3.0
            )
            length = {6: 1.09, 7: 1.01, 8: 0.98, 16: 1.34}.get(
                atom.GetAtomicNum(), 1.05
            )
            self.terminal.append((len(keep), a, b, c, cos, length))
            keep.extend([h] * 6)
        self.keep = np.array(keep, dtype=int)
        self.parent = np.array(
            [
                all_atoms.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx()
                for i in keep[self.n :]
            ],
            dtype=int,
        )
        i, j = np.triu_indices(len(keep), 1)
        graph = Chem.GetDistanceMatrix(all_atoms)
        use = (j >= self.n) & (graph[self.keep[i], self.keep[j]] >= 4)
        self.i, self.j = i[use], j[use]
        table = Chem.GetPeriodicTable()
        r = np.array([table.GetRvdw(a.GetAtomicNum()) for a in all_atoms.GetAtoms()])[
            self.keep
        ]
        self.scale = r[self.i] + r[self.j]

    def positions(self, xyz):
        explicit = (
            Chem.AddHs(positioned(self.mol, xyz), addCoords=True)
            .GetConformer()
            .GetPositions()
        )
        if len(explicit) != self.explicit:
            raise ValueError("Missing idealized hydrogen coordinates")
        result = explicit[self.keep]
        phi = np.arange(6)[:, None] * (np.pi / 3.0)
        for offset, a, b, c, cosine, length in self.terminal:
            axis = eddy.unit(xyz[a] - xyz[b])
            if c is None:
                result[offset] = xyz[a] + length * axis
                continue
            ref = xyz[c] - xyz[b]
            u = eddy.unit(ref - (ref @ axis) * axis)
            v = np.cross(axis, u)
            ring = np.cos(phi) * u + np.sin(phi) * v
            result[offset : offset + 6] = xyz[a] + length * (
                axis * cosine + np.sqrt(1.0 - cosine**2) * ring
            )
        if not np.isfinite(result).all():
            raise ValueError("Invalid hydrogen geometry")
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


def ease(system, xyz, guard=None, *, threshold=0.50, clearance=0.62):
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
