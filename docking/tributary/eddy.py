"""Eddy projects a radial displacement field into rigid and torsional coordinates.

Unlike a free Cartesian correction, the update cannot stretch a bond or alter
a ring. Each channel is an equivariant vector field of known atom types.
"""

import numpy as np

from .chemistry import KINDS

# Carbon, aromatic carbon, polar carbon, neutral N, cation, acceptor N,
# carbonyl, hydroxyl, anionic O, large or halogen. Use metal as the last
# receptor class and pool sparse sulfur/halogen receptor types with carbon.
LIGAND = np.array([0, 1, 2, 3, 3, 5, 4, 6, 7, 8, 9, 9, 9, 9, 9, 3, 9])
PROTEIN = np.array([0, 1, 2, 3, 3, 5, 4, 6, 7, 8, 0, 0, 0, 0, 9, 5, 0])
ATOM_NAMES = ("C", "Ar", "polar_C", "N", "N+", "N_acceptor", "O", "OH", "O-", "S_P_X")
METAL_NAMES = (*ATOM_NAMES[:-1], "metal")
EXTRAS = ("box_center", "compact", "overlap", "crowding", "radial", "overlap_backbone")
WIDTH = 300 + len(EXTRAS)


def names():
    return [
        f"{lig}.{rec}.{r:g}A"
        for lig in ATOM_NAMES
        for rec in METAL_NAMES
        for r in (2.8, 3.8, 5.0)
    ] + list(EXTRAS)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-12)


def rotation(w):
    """Rodrigues matrix acting on row vectors by right multiplication."""
    a, b, c = unit(w)
    skew = np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])
    t = np.linalg.norm(w)
    return np.eye(3) - np.sin(t) * skew + (1 - np.cos(t)) * (skew @ skew)


def jacobian(xyz, hinges):
    n = len(xyz)
    j = np.zeros((n, 3, 6 + len(hinges)))
    j[:, :, :3] = np.eye(3)
    r = xyz - xyz.mean(axis=0)
    for k, e in enumerate(np.eye(3)):
        j[:, :, 3 + k] = np.cross(e, r)
    for k, (u, v, _, _, _, *downstream) in enumerate(hinges):
        j[downstream, :, 6 + k] = np.cross(
            unit(xyz[v] - xyz[u]), xyz[downstream] - xyz[v]
        )
    return j.reshape(3 * n, -1)


def move(xyz, hinges, delta):
    c = xyz.mean(axis=0)
    y = (xyz - c) @ rotation(delta[3:6]) + c + delta[:3]
    for da, (a, b, _, _, _, *downstream) in zip(delta[6:], hinges, strict=True):
        spin = rotation(da * unit(y[b] - y[a]))
        y[downstream] = (y[downstream] - y[b]) @ spin + y[b]
    return y


class Field:
    def __init__(self, system):
        self.box = system.box[0]
        self.hinges = system.hinges
        if len(KINDS) != len(LIGAND):
            raise ValueError("Inconsistent field atom vocabulary")
        self.ligand = LIGAND[system.ligand[:, 3].astype(int)]
        self.protein = PROTEIN[system.protein[:, 3].astype(int)]
        self.coords = system.protein[:, :3].copy()
        self.backbone = system.protein[:, 5]
        self.origin = self.coords - self.box
        self.norm2 = (self.origin**2).sum(axis=1)

    def forces(self, xyz):
        n = len(xyz)
        relative = xyz - self.box
        d2 = (
            (relative**2).sum(axis=1)[:, None]
            + self.norm2
            - 2 * (relative @ self.origin.T)
        )
        a, b = np.nonzero(d2 < 6.5**2)
        d = np.sqrt(np.maximum(0.01, d2[a, b]))
        toward = (self.coords[b] - xyz[a]) / d[:, None]
        pair = self.ligand[a] * 10 + self.protein[b]
        # Hard, contact and hydration-shell forces, with a smooth outer cutoff.
        taper = np.clip(6.5 - d, 0.0, 1.0)
        taper = taper * taper * (3 - 2 * taper)
        f = np.zeros((n, 3, WIDTH))
        for j, (r, width) in enumerate(((2.8, 0.58), (3.8, 0.76), (5.0, 1.0))):
            pulse = taper * np.exp(-(((d - r) / width) ** 2))
            np.add.at(f, (a, slice(None), 3 * pair + j), toward * pulse[:, None])
        f[:, :, 300] = self.box - xyz.mean(axis=0)
        f[:, :, 301] = xyz.mean(axis=0) - xyz
        penetration = np.maximum(0.0, 3.05 - d)
        np.add.at(f[:, :, 302], a, -toward * penetration[:, None])
        np.add.at(
            f[:, :, 303],
            a,
            toward * np.exp(-(((d[:, None] - 4.4) / 1.6) ** 2)) * taper[:, None],
        )
        f[:, :, 304] = self.box - xyz
        np.add.at(f[:, :, 305], a, -toward * (penetration * self.backbone[b])[:, None])
        return f.reshape(3 * n, WIDTH)

    def design(self, xyz):
        j = jacobian(xyz, self.hinges)
        gram = j.T @ j
        # Ridge in motion space damps rotations about nearly collinear axes.
        gram.flat[:: len(gram) + 1] += np.r_[
            [0.4] * 3, [2.0] * 3, [2.5] * len(self.hinges)
        ]
        motion = np.linalg.solve(gram, j.T) @ self.forces(xyz)
        return j, motion

    def step(self, xyz, weights, scale):
        j, motion = self.design(xyz)
        delta = motion @ weights * scale
        norm = np.max(np.linalg.norm((j @ delta).reshape(-1, 3), axis=1))
        delta /= max(1.0, norm / 0.65, np.max(np.abs(delta[3:])) / 0.32)
        return move(xyz, self.hinges, delta)
