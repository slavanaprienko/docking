"""Small, linear corrections evaluated after the native three-grid search.

All receptor quantities come from a frozen Reservoir. Ligand terms are
calculated once from the same heavy-atom graph used by the control. These
descriptors are empirical measurements in e and Å, not binding free energies.
"""

from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import Lipinski, rdPartialCharges
from scipy.spatial import cKDTree

CHARGE = (
    "potential",
    "short",
    "formal_ligand",
    "backbone",
    "dense",
    "complementary",
    "opposed",
    "buried_charge",
    "induction",
    "polar_field",
)
HYDROGEN = (
    "proton_field",
    "proton_formal",
    "donor_side",
    "donor_backbone",
    "best_acceptor",
    "donor_occupied",
    "h_nonpolar",
    "h_overlap",
    "donor_conflict",
    "acceptor_side",
    "acceptor_backbone",
    "acceptor_occupied",
    "acceptor_conflict",
)
ELECTRIC = ("ions", "amber", "titrate")
GEOMETRY = ("built", "oriented", "flipped")
SCHEMES = {
    "ions": ("ions",),
    "amber": ("amber",),
    "titrate": ("titrate",),
    "built": ("built",),
    "oriented": ("oriented",),
    "flipped": ("flipped",),
    "network": ("amber", "oriented"),
    "combined": ("titrate", "flipped"),
    "separate": ("amber", "shift", "oriented"),
}


@dataclass
class Probe:
    formal: np.ndarray
    partial: np.ndarray
    donor: np.ndarray
    acceptor: np.ndarray
    polar: np.ndarray
    fallback: bool


def probe(graph):
    """No ligand coordinate, conformer generation or protonation search."""
    g = Chem.Mol(graph)
    g.RemoveAllConformers()
    n = g.GetNumAtoms()
    if not n or any(a.GetAtomicNum() == 1 for a in g.GetAtoms()):
        raise ValueError("Expected the original heavy-atom graph")
    formal = np.array([a.GetFormalCharge() for a in g.GetAtoms()], float)
    # Avoid labeling one oxygen of a delocalized anion by arbitrary bond order.
    for a in g.GetAtoms():
        if a.GetAtomicNum() in (6, 15, 16):
            ids = [
                x.GetIdx()
                for x in a.GetNeighbors()
                if x.GetAtomicNum() == 8
                and x.GetDegree() == 1
                and x.GetTotalNumHs() == 0
            ]
            if len(ids) > 1 and min(formal[ids]) < 0:
                formal[ids] = np.mean(formal[ids])

    def role(matches):
        y = np.zeros(n, bool)
        for (i,) in matches(g):
            y[i] = True
        return y

    donor, acc = role(Lipinski._HDonors), role(Lipinski._HAcceptors)
    polar = donor | acc | (formal != 0)
    missing = False
    try:
        explicit = Chem.AddHs(g)
        rdPartialCharges.ComputeGasteigerCharges(
            explicit, nIter=12, throwOnParamFailure=True
        )
        q = np.zeros(n)
        for a in explicit.GetAtoms():
            i = a.GetIdx() if a.GetAtomicNum() != 1 else a.GetNeighbors()[0].GetIdx()
            q[i] += a.GetDoubleProp("_GasteigerCharge")
        if not np.isfinite(q).all() or abs(q.sum() - formal.sum()) > 1.0e-5:
            raise ValueError("Gasteiger total charge")
    except (ValueError, RuntimeError, KeyError):
        missing = True
        q = formal.copy()
    return Probe(formal, q, donor, acc, polar, missing)


def screened(r, cutoff):
    """Shift and smooth the Coulomb potential and its force at the cutoff."""
    floor = 1.35
    d = np.maximum(r, floor)
    s = np.maximum(1 - (d / cutoff) ** 2, 0.0)
    return s * s / d, np.where(
        r > floor, s * s / (d * d) + 4 * s / (cutoff * cutoff), 0.0
    )


def edges(tree, points, cutoff):
    coo = tree.sparse_distance_matrix(cKDTree(points), cutoff, output_type="coo_matrix")
    return coo.row, coo.col, coo.data


def electric(env, ligand, poses, tree):
    """Accumulate signed potential and electric field before taking magnitudes."""
    m, n, _ = poses.shape
    pts = poses.reshape(-1, 3)
    a, j, r = edges(tree, env["xyz"], 9.0)
    w, dw = screened(r, 9.0)
    units = (pts[a] - env["xyz"][j]) * (dw / np.maximum(r, 1.0e-8))[:, None]
    short = w * np.exp(-(((r - 2.9) / 1.15) ** 2))
    crowded = w * np.clip((env["density"][j] - 12.0) / 36.0, 0.0, 1.0)
    backbone = w * ~env["side"][j]
    push = np.exp(-(((r - 3.4) / 1.25) ** 2)) * ~ligand.polar[a % n]

    def project(data):
        return np.bincount(a, weights=data, minlength=m * n).reshape(m, n)

    output = {}
    for col, name in enumerate(ELECTRIC):
        q = env["charge"][j, col].astype(float)
        potential = project(w * q)
        energy = potential * ligand.partial
        squared = sum(project(u * q) ** 2 for u in units.T)
        # A collision with a nonpolar ligand atom can cost more for a
        # highly charged group. This approximates a desolvation penalty.
        cost = project(push * q * q)
        terms = [
            energy,
            project(short * q) * ligand.partial,
            potential * ligand.formal,
            project(backbone * q) * ligand.partial,
            project(crowded * q) * ligand.partial,
            np.minimum(energy, 0.0) ** 2,
            np.maximum(energy, 0.0) ** 2,
            cost,
            squared,
            squared * ligand.polar,
        ]
        output[name] = np.column_stack([t.sum(1) for t in terms])
    output["shift"] = output["titrate"] - output["amber"]
    return output


def hydrogen(env, ligand, poses, tree, name):
    """Use individual polar H coordinates, including OH rotations and flips."""
    m, n, _ = poses.shape
    pts = poses.reshape(-1, 3)
    h, parents, roles, accept, aroles = (
        env[name + "_" + k] for k in ("h", "p", "s", "a", "as")
    )
    a, j, r = edges(tree, h, 6.6)
    i = a % n
    d = pts[a] - h[j]
    arm = h[j] - parents[j]
    length = np.linalg.norm(arm, axis=1)
    cos = (d * arm).sum(1) / np.maximum(r * length, 1e-8)
    da = np.linalg.norm(d + arm, axis=1)
    linear = np.clip((cos - 0.45) / 0.55, 0.0, 1.0) ** 2
    match = np.exp(-(((r - 1.92) / 0.48) ** 2) - ((da - 2.94) / 0.72) ** 2) * linear
    bond = match * ligand.acceptor[i]
    used, side = roles[j].T
    best = np.zeros(m * n)
    np.maximum.at(best, a, bond)
    # A unit charge displaced from the donor to H. The fitted scale
    # represents the effective polarity. Its net added charge is zero.
    dipole = screened(r, 5.0)[0] - screened(da, 5.0)[0]

    def aggregate(labels, values):
        return np.bincount(labels // n, weights=values, minlength=m)

    out = [
        aggregate(a, t)
        for t in (
            dipole * ligand.partial[i],
            dipole * ligand.formal[i],
            bond * side,
            bond * ~side,
            bond * used,
            match * ~ligand.polar[i],
            np.maximum(1.75 - r, 0.0) ** 2,
            match * (ligand.donor[i] & ~ligand.acceptor[i]),
        )
    ]
    out.insert(4, best.reshape(m, n).sum(1))
    a, j, r = edges(tree, accept, 4.4)
    i = a % n
    occupied, side = aroles[j].T
    weight = np.exp(-(((r - 2.9) / 0.45) ** 2))
    bond = weight * ligand.donor[i]
    out.extend(
        aggregate(a, t)
        for t in (
            bond * side,
            bond * ~side,
            bond * occupied,
            weight * (ligand.acceptor[i] & ~ligand.donor[i]),
        )
    )
    return np.column_stack(out)


def columns(group):
    return HYDROGEN if group in GEOMETRY else CHARGE


def names(parts):
    return tuple(f"{g}.{n}" for g in parts for n in columns(g))


def measurements(env, ligand, xyz):
    coords = np.asarray(xyz, float)
    if (
        coords.shape != (len(coords), len(ligand.formal), 3)
        or not len(coords)
        or not np.isfinite(coords).all()
    ):
        raise ValueError("Invalid candidate coordinates")
    available = {name: name + "_h" in env for name in GEOMETRY}
    available.update(
        ions=True,
        amber=True,
        titrate=bool(env["available"]),
        shift=bool(env["available"]),
    )
    blocks = {g: [] for g in available}
    batch = max(1, 2600 // coords.shape[1])
    for first in range(0, len(coords), batch):
        poses = coords[first : first + batch]
        tree = cKDTree(poses.reshape(-1, 3))
        x = electric(env, ligand, poses, tree)
        for g in GEOMETRY:
            if available[g]:
                x[g] = hydrogen(env, ligand, poses, tree, g)
        for g in available:
            v = x[g] if available[g] else np.zeros((len(poses), len(columns(g))))
            if v.shape != (len(poses), len(columns(g))) or not np.isfinite(v).all():
                raise ValueError("Invalid analytical field")
            blocks[g].append(v.astype(np.float32))
    return {g: np.vstack(parts) for g, parts in blocks.items()}, available
