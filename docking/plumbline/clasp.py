"""Measure competition for polar contacts across a protein–ligand interface.

Clasp assigns a unit of contact capacity to each polar heavy atom. It is a
continuous approximation. It does not assign hydrogens or enumerate possible
protonation states. The contact axes and radii come from the same atom types
as the physical search.
"""

import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from .basis import Terms


GROUPS = (
    "ligand_donor",
    "ligand_acceptor",
    "ligand_both",
    "ligand_ion",
    "backbone_donor",
    "backbone_acceptor",
    "side_chain",
    "protein_ion",
)
OBSERVABLES = ("pair", "shared", "exchange", "concentration", "dry", "protected")
NAMES = tuple(f"clasp.{a}.{b}" for a in GROUPS for b in OBSERVABLES)
LATCH = tuple(f"latch.{a}.{b}" for a in GROUPS for b in OBSERVABLES)
CINCH = tuple(f"cinch.{a}.{b}" for a in ("neutral", "ion") for b in OBSERVABLES)


def active(model):
    return any(k.startswith(("clasp.", "latch.", "cinch.")) for k in model.weights)


def compressed(model):
    return any(k.startswith("cinch.") for k in model.weights)


def independent(model):
    return any(k.startswith("latch.") for k in model.weights)


def contract(values):
    """Share a coefficient across neutral sites and one across charged sites.

    A matched contact appears once at each end. Assign one half to each.
    This keeps one unit of total strength when the partners have the same
    type and divides the credit equally for mixed contacts.
    """
    values = np.asarray(values)
    if (
        values.ndim != 2
        or values.shape[1] != len(NAMES)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid terms for Cinch")
    sites = values.reshape(len(values), len(GROUPS), len(OBSERVABLES))
    ion = np.array([name.endswith("_ion") for name in GROUPS])
    return 0.5 * np.column_stack([sites[:, mask].sum(1) for mask in (~ion, ion)])


def attach(terms, values, *, latch=False, cinch=False):
    names = LATCH if latch else NAMES
    if (
        values.shape != (len(terms.matrix), len(names))
        or set(terms.names).intersection(NAMES + LATCH + CINCH)
        or (latch and cinch)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid Clasp terms")
    if cinch:
        values, names = contract(values), CINCH
    return Terms(terms.names + names, np.column_stack([terms.matrix, values]))


def affinity(a, b):
    """Directional heavy-atom contact profile used in the mechanics score."""
    d = b[:, :3] - a[:, :3]
    r = np.linalg.norm(d, axis=1)
    u = d / np.maximum(r, 0.01)[:, None]
    compatible = ((a[:, 8] > 0) & (b[:, 9] > 0)) | ((a[:, 9] > 0) & (b[:, 8] > 0))
    along = (1 + np.einsum("ij,ij->i", u, a[:, 3:6])) * 0.5
    back = (1 - np.einsum("ij,ij->i", u, b[:, 3:6])) * 0.5
    return (
        compatible
        * np.clip(along * back, 0.0, 1.0)
        * np.exp(-0.5 * ((r - 2.9) / 0.38) ** 2)
    )


def occupied(group, size, a, b):
    """Fraction of the outward solvent site blocked by the opposite partner."""
    occupied = np.zeros(size)
    axis = a[:, 3:6]
    # A probe on the polar axis touches the nominal surface of this atom.
    water = a[:, :3] + axis * (a[:, 6, None] + 1.4)
    overlap = b[:, 6] + 1.4 - np.linalg.norm(b[:, :3] - water, axis=1)
    block = np.where(np.square(axis).sum(1) > 0.5, np.clip(overlap / 1.4, 0, 1), 0)
    np.maximum.at(occupied, group, block)
    return occupied


def intramolecular(ligand, protein, graph, residues):
    """Strongest competing internal bond, without consulting bound structures."""
    poses, n, _ = ligand.shape
    left, right = np.zeros((poses, n)), np.zeros(len(protein))
    polar = ligand[0, :, 8:10].any(1)
    a, b = np.where(
        np.triu(
            (Chem.GetDistanceMatrix(graph) >= 4) & polar[:, None] & polar[None, :], 1
        )
    )
    if len(a):
        strength = affinity(ligand[:, a].reshape(-1, 11), ligand[:, b].reshape(-1, 11))
        grid = np.arange(poses)[:, None]
        for atom in (a, b):
            np.maximum.at(left, (grid, atom), strength.reshape(poses, -1))
    ids = np.flatnonzero(protein[:, 8:10].any(1))
    pairs = cKDTree(protein[ids, :3]).query_pairs(4.1, output_type="ndarray")
    a, b = ids[pairs].T
    # Exclude local covalent geometry, in particular adjacent peptide atoms.
    d2 = np.square(protein[a, :3] - protein[b, :3]).sum(1)
    valid = (residues[a] != residues[b]) & (d2 >= 2.35**2)
    a, b = a[valid], b[valid]
    strength = affinity(protein[a], protein[b])
    for atom in (a, b):
        np.maximum.at(right, atom, strength)
    return left.ravel(), right


def share(i, j, raw):
    """Split a contact using the more crowded of its two endpoints.

    Each edge contributes the same mass to both partners. At either endpoint
    the denominator is at least the sum of incident edge weights. Even if all
    neighbors are mutually compatible, the assigned mass there is at most one.
    """
    left = np.bincount(i, weights=raw)[i]
    right = np.bincount(j, weights=raw)[j]
    return raw / np.maximum(1.0, np.maximum(left, right))


def _side(out, edges, groups, pose, own, water, raw, mass, lost):
    count = len(groups)
    assigned = np.bincount(edges, weights=mass, minlength=count)
    blocked = water * np.maximum(0.0, 1.0 - assigned)
    features = np.stack(
        [
            np.bincount(edges, weights=raw, minlength=count),
            assigned,
            np.bincount(edges, weights=mass * lost, minlength=count),
            np.bincount(edges, weights=mass**2, minlength=count),
            blocked * (1.0 - own),
            blocked * own,
        ],
        axis=1,
    )
    polar = groups >= 0
    np.add.at(out, (pose[polar], groups[polar]), features[polar])


def contacts(encoded, graph, *, latch=False):
    """Evaluate each pose independently. Only nearby protein sites need storage."""
    xyz, rec = encoded.ligand, encoded.protein
    poses, n, channels = xyz.shape
    if n != graph.GetNumAtoms() or channels != 11 or rec.shape[1] != 11:
        raise ValueError("Incorrect contact atom layout")
    x = xyz.reshape(-1, 11)
    out = np.zeros((poses, len(GROUPS), len(OBSERVABLES)))
    edges = cKDTree(x[:, :3]).sparse_distance_matrix(
        cKDTree(rec[:, :3]), 7.0, output_type="ndarray"
    )
    i, j = edges["i"], edges["j"]
    # A contact can block a potential water even if just one side is polar.
    keep = x[i, 8:10].any(1) | rec[j, 8:10].any(1)
    i, j = i[keep], j[keep]
    if not len(i):
        return out.reshape(poses, -1).astype(np.float32)
    # Protein indices must be keyed by pose. Reuse of a site in another pose
    # must have no effect on the availability of that site in this one.
    ids, idx = np.unique((i // n) * len(rec) + j, return_inverse=True)
    site = ids % len(rec)
    left, right = intramolecular(xyz, rec, graph, encoded.residues)
    raw = affinity(x[i], rec[j])
    # Latch is an equal-size control. Each side has unit capacity, but
    # only the shared rule couples both ends of a hydrogen bond.
    if latch:
        ligand_mass = raw / np.maximum(1.0, np.bincount(i, weights=raw)[i])
        protein_mass = raw / np.maximum(1.0, np.bincount(idx, weights=raw)[idx])
    else:
        ligand_mass = protein_mass = share(i, idx, raw)
    lost = 1 - (1 - left[i]) * (1 - right[j])
    donor, acceptor = x[:, 8] > 0, x[:, 9] > 0
    lg = np.select(
        [~(donor | acceptor), x[:, 10] != 0, donor & acceptor, donor],
        [-1, 3, 2, 0],
        default=1,
    )
    backbone = np.array([a["name"] in {"N", "O", "OXT"} for a in encoded.atom_info])[
        site
    ]
    pg = np.select(
        [~rec[site, 8:10].any(1), rec[site, 10] != 0, ~backbone, rec[site, 8] > 0],
        [-1, 7, 6, 4],
        default=5,
    )
    _side(
        out,
        i,
        lg,
        np.arange(len(x)) // n,
        left,
        occupied(i, len(x), x[i], rec[j]),
        raw,
        ligand_mass,
        lost,
    )
    _side(
        out,
        idx,
        pg,
        ids // len(rec),
        right[site],
        occupied(idx, len(site), rec[j], x[i]),
        raw,
        protein_mass,
        lost,
    )
    return (out.reshape(poses, -1) / np.sqrt(n)).astype(np.float32)


def measure(case, xyz, *, latch=False):
    from docking.refine import physics
    from docking.refine.rigid._native import library

    encoded = physics.encode(
        case.receptor, case.ligand, case.names, xyz, native=library(), chain=case.chain
    )
    return contacts(encoded, case.graph, latch=latch)
