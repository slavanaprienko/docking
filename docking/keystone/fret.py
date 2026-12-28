"""Fret. Intramolecular strain on the heavy-atom geometry of each candidate.

Derive atom types and bonded parameters from the hydrogen-complete query.
Only all-heavy torsions and nonbonded pairs enter these descriptors. These
components are not the total MMFF energy. No hydrogens are optimized here.
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdForceFieldHelpers as ff
from rdkit.ForceField import rdForceField  # noqa: F401  Register MMFF property converters.

CATEGORIES = (
    "rotor",
    "ring",
    "locked",
    "all",
    "near",
    "remote",
    "vdw",
    "clash",
    "opposite",
    "like",
)
SUMMARIES = ("total", "largest", "soft", "excess", "unusual")
NAMES = [f"fret.{k}.{s}" for k in CATEGORIES for s in SUMMARIES]


def cosine(x):
    """Dihedral cosine from four points in graph order."""
    u, v, w = np.moveaxis(np.diff(x, axis=-2), -2, 0)
    a = np.cross(u, v)
    b = np.cross(v, w)
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    return np.clip(
        np.divide((a * b).sum(-1), den, out=np.ones_like(den), where=den > 1.0e-12),
        -1.0,
        1.0,
    )


def torsion(c, v):
    components = np.stack(
        [1.0 + c, 2.0 * (1.0 - c * c), 1.0 + c * (4.0 * c * c - 3.0)], axis=-1
    )
    return 0.5 * (v * components).sum(-1)


def contact(r, sigma, epsilon):
    t = r / sigma
    return epsilon * (1.07 / (t + 0.07)) ** 7 * (1.12 / (t**7 + 0.12) - 2.0)


def summaries(terms):
    if terms.shape[1] == 0:
        return np.zeros((len(terms), len(SUMMARIES)))
    x = np.clip(terms, -15.0, 30.0)
    excess = x - x.min(0)
    return np.column_stack(
        [
            x.sum(1),
            x.max(1),
            np.arcsinh(x).sum(1),
            np.sqrt(excess + 0.01).sum(1),
            (excess / (0.5 + excess)).sum(1),
        ]
    )


def graph(system):
    mol = Chem.AddHs(system.mol)
    if not ff.MMFFHasAllMoleculeParams(mol):
        return None
    props = ff.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    if props is None:
        return None
    n = len(system.ligand)
    edges = system.edges
    rotating = {tuple(sorted(h[:2])) for h in system.hinges}
    quads = []
    angles = []
    buckets = []
    combine = []
    for bond in system.mol.GetBonds():
        b, c = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        group = (
            0 if tuple(sorted((b, c))) in rotating else (1 if bond.IsInRing() else 2)
        )
        marker = len(buckets)
        for a in edges[b]:
            for d in edges[c]:
                if a == c or d == b or a == d:
                    continue
                v = props.GetMMFFTorsionParams(mol, a, b, c, d)
                if v is not None and np.any(v[1:]):
                    quads.append((a, b, c, d))
                    angles.append(v[1:])
                    combine.append(marker)
        if len(combine) and combine[-1] == marker:
            buckets.append(group)
    distance = Chem.GetDistanceMatrix(system.mol)
    ia, ib = np.triu_indices(n, 1)
    keep = distance[ia, ib] >= 3
    i, j = ia[keep], ib[keep]
    pair = [props.GetMMFFVdWParams(int(a), int(b)) for a, b in zip(i, j, strict=True)]
    if any(q is None for q in pair):
        return None
    sigma = np.array([q[2] for q in pair])
    epsilon = np.array([q[3] for q in pair])
    charge = np.asarray(
        [
            props.GetMMFFPartialCharge(a.GetIdx())
            + sum(
                props.GetMMFFPartialCharge(b.GetIdx())
                for b in a.GetNeighbors()
                if b.GetAtomicNum() == 1
            )
            for a in list(mol.GetAtoms())[:n]
        ]
    )
    return (
        np.array(quads, int),
        np.array(angles),
        np.array(buckets),
        np.array(combine, int),
        i,
        j,
        sigma,
        epsilon,
        charge[i] * charge[j],
        distance[i, j],
    )


def measure(system, xyz):
    if (
        xyz.shape[1:] != (len(system.ligand), 3)
        or not np.isfinite(xyz).all()
        or not len(xyz)
    ):
        raise ValueError("Invalid pose geometry")
    try:
        table = graph(system)
    except (RuntimeError, ValueError, OverflowError):
        table = None
    if table is None:
        return np.zeros((len(xyz), len(NAMES)), dtype="f"), False
    quads, constants, classes, combined, i, j, sigma, epsilon, charges, hops = table
    if len(quads):
        starts = np.flatnonzero(np.diff(np.r_[-1, combined]))
        tx = torsion(cosine(xyz[:, quads]), constants)
        energy = np.add.reduceat(tx, starts, axis=1)
    else:
        energy = np.empty((len(xyz), 0))
    if energy.shape[1] != len(classes):
        raise ValueError("Missing torsion blocks")
    r = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=2)
    v = contact(r, sigma, epsilon)
    electro = 80.0 * charges / (r + 0.15)
    blocks = [energy[:, classes == k] for k in range(3)]
    blocks.extend(
        [
            energy,
            v[:, hops == 3],
            v[:, hops > 3],
            v,
            np.maximum(v, 0.0),
            np.minimum(electro, 0.0),
            np.maximum(electro, 0.0),
        ]
    )
    ans = np.column_stack([summaries(b) for b in blocks])
    if ans.shape != (len(xyz), len(NAMES)) or not np.isfinite(ans).all():
        raise ValueError("Unusable strain term")
    return ans.astype("f"), True
