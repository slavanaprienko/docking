"""Tidepool. Contrast polar burial and electrostatic complementarity.

Local heavy-atom approximation, in relative units. Integrate inverse fourth
power over attenuated neighbor spheres before and after association. Charges
for the receptor are neutralized residue-level proxies. No input waters,
experimental coordinates, external parameter sets or pKa are required.
"""

import numpy as np
from scipy.spatial import cKDTree
from docking.tributary import chemistry
from docking.rapids.sluice import ELEMENTS
from rdkit import Chem
from . import sites

K = chemistry.K
SIDES = ("ligand", "protein")
TERMS = ("self", "high", "worst", "weak", "equal", "oil", "polar", "tail")
EXTRA = (
    "direct",
    "screened",
    "residual",
    "attract",
    "repel",
    "weak",
    "strong",
    "metal",
    "peptide",
    "outer",
    "pair_solvation",
    "balance",
    "compensation",
    "debt",
    "intra",
    "net",
)
NAMES = [f"solvent.{a}.{k}" for a in SIDES for k in TERMS] + [
    "solvent.pair." + k for k in EXTRA
]
CUTOFF = 10.0


def descreen(R, r, d):
    """Integral of 1/(4 pi |x|^4) within an obscuring sphere and outside R."""
    d = np.maximum(d, 1.0e-6)
    outer = d + r
    inner = np.clip(np.maximum(R, np.abs(d - r)), 0.0, outer)
    inverse = 1.0 / inner
    value = (
        0.5 * (inverse - 1.0 / outer)
        + (r * r - d * d) / (8 * d) * (inverse**2 - 1.0 / outer**2)
        - np.log(outer / inner) / (4 * d)
    )
    full = np.maximum(0.0, 1.0 / R - 1.0 / np.maximum(r - d, R))
    return np.maximum(0.0, value) + full


def effective(r, blocked):
    # Limit double counting where inflated neighbors overlap.
    return r / np.maximum(0.18, 1.0 - np.tanh(r * blocked))


def unbound(tree, r):
    i, j = tree.query_pairs(CUTOFF, output_type="ndarray").T
    d = np.linalg.norm(tree.data[i] - tree.data[j], axis=1)
    own = np.bincount(i, weights=descreen(r[i], 0.82 * r[j], d), minlength=len(r))
    own += np.bincount(j, weights=descreen(r[j], 0.82 * r[i], d), minlength=len(r))
    return own


def receptor_charge(rec):
    # Preserve unit formal side-chain charge for acids and bases. A simple
    # carbonyl dipole is anchored inside each neutral residue. This is not a
    # force-field charge assignment. Incomplete residues remain neutral at
    # their backbone and we retain the metal category supplied by the engine.
    k = rec[:, 3].astype(int)
    q = np.zeros(len(k))
    ids = rec[:, 6].astype(int)
    groups = np.argsort(ids, kind="stable")
    for idx in np.split(groups, np.flatnonzero(np.diff(ids[groups])) + 1):
        row = k[idx]
        q[idx[row == K["M"]]] = 1.0
        for name, total in (("O-", -1.0), ("N+", 1.0)):
            charged = idx[row == K[name]]
            if len(charged):
                q[charged] = total / len(charged)
        for oxygen in idx[row == K["O"]]:
            carbon = idx[row == K["Cp"]]
            if not len(carbon):
                continue
            d = np.linalg.norm(rec[carbon, :3] - rec[oxygen, :3], axis=1)
            if d.min() < 1.60:
                q[oxygen] -= 0.44
                q[carbon[d.argmin()]] += 0.44
    return q


def gb(d, a, b):
    product = a * b
    return 1.0 / np.sqrt(d * d + product * np.exp(-0.25 * d * d / product))


def side(q, r, old, new, mask):
    loss = 1.0 / old - 1.0 / new
    self = 0.5 * q * q * loss
    return [
        self.sum(),
        self[np.abs(q) >= 0.4].sum(),
        self.max(initial=0.0),
        self[np.abs(q) < 0.2].sum(),
        loss.sum(),
        loss[mask].sum(),
        loss[~mask].sum(),
        np.sum(loss * np.abs(q)),
    ]


class Field:
    def __init__(self, s):
        tab = Chem.GetPeriodicTable()
        self.rx = s.protein[:, :3]
        self.rec = cKDTree(self.rx)
        self.kind = s.protein[:, 3].astype(int)
        self.rr = np.array([tab.GetRvdw(e) for e in ELEMENTS])[self.kind]
        self.lr = np.array([tab.GetRvdw(a.GetAtomicNum()) for a in s.mol.GetAtoms()])
        self.rq = receptor_charge(s.protein)
        self.lq = sites.types(s)[:, 4]
        self.peptide = s.protein[:, 5]
        self.free = unbound(self.rec, self.rr)
        self.bare = effective(self.rr, self.free)
        oil = [K[x] for x in ("C", "ar", "S", "X", "F")]
        self.loil = np.isin(s.ligand[:, 3].astype(int), oil)
        self.roil = np.isin(self.kind, oil)
        self.a, self.b = np.triu_indices(len(self.lr), 1)

    def calculate(self, x):
        mobile = cKDTree(x)
        free = unbound(mobile, self.lr)
        old = effective(self.lr, free)
        pairs = mobile.sparse_distance_matrix(self.rec, CUTOFF, output_type="ndarray")
        i, j, d = pairs["i"], pairs["j"], np.maximum(1.0e-6, pairs["v"])
        taper = np.clip((CUTOFF - d) / 2.0, 0.0, 1.0)
        taper = taper * taper * (3.0 - 2.0 * taper)
        lb = np.bincount(
            i,
            weights=descreen(self.lr[i], 0.82 * self.rr[j], d) * taper,
            minlength=len(x),
        )
        rb = np.bincount(
            j,
            weights=descreen(self.rr[j], 0.82 * self.lr[i], d) * taper,
            minlength=len(self.rx),
        )
        new = effective(self.lr, free + lb)
        bound = effective(self.rr, self.free + rb)
        a = side(self.lq, self.lr, old, new, self.loil)
        b = side(self.rq, self.rr, self.bare, bound, self.roil)
        # Keep the direct and reaction-field terms separate so that the fit
        # can decide how useful the local dielectric approximation is.
        q = self.lq[i] * self.rq[j] * taper
        direct = q / np.maximum(0.8, d)
        screened = q * gb(d, new[i], bound[j])
        e = direct - screened
        strong = (np.abs(self.lq[i]) >= 0.4) & (np.abs(self.rq[j]) >= 0.4)
        diff = gb(d, old[i], self.bare[j]) - gb(d, new[i], bound[j])
        delta = 0.5 * self.lq**2 * (1.0 / old - 1.0 / new)
        interaction = np.bincount(i, weights=e, minlength=len(x))
        residual = delta + interaction
        u, v = self.a, self.b
        dist = np.linalg.norm(x[u] - x[v], axis=1)
        intra = np.sum(
            self.lq[u]
            * self.lq[v]
            * (gb(dist, old[u], old[v]) - gb(dist, new[u], new[v]))
        )
        combined = e.sum() + a[0] + b[0]
        other = [
            direct.sum(),
            screened.sum(),
            e.sum(),
            e[e < 0].sum(),
            e[e > 0].sum(),
            e[~strong].sum(),
            e[strong].sum(),
            e[self.kind[j] == K["M"]].sum(),
            e @ self.peptide[j],
            e[d > 5.0].sum(),
            q @ diff,
            combined,
            np.minimum(0.0, residual).sum(),
            np.maximum(0.0, residual).sum(),
            intra,
            combined + intra,
        ]
        return a + b + other


def measure(system, positions):
    field = Field(system)
    x = np.array([field.calculate(v) for v in positions], dtype="f")
    if not np.isfinite(x).all() or x.shape != (len(positions), len(NAMES)):
        raise ValueError("Invalid field")
    return x
