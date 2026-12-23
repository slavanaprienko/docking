"""Compact nearest protein atom lists indexed by pose and ligand atom."""

import numpy as np

RESIDUES = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()


def neighbors(poses, protein, roles, kinds):
    """Encode 12 neighbors within 7 A, with zero padding and signed directions."""
    from scipy.spatial import cKDTree

    x = np.asarray(poses, float)
    p = np.asarray(protein, float)
    roles = np.asarray(roles)
    if (
        x.ndim != 3
        or x.shape[-1] != 3
        or p.shape != (len(kinds), 3)
        or not len(p)
        or roles.shape != (len(p),)
        or not np.isin(roles, np.arange(10)).all()
    ):
        raise ValueError("Invalid pose or pocket")
    residue = []
    for signature in kinds:
        name, atom, _ = signature.split("|")
        code = RESIDUES.index(name) + 1 if name in RESIDUES else 21
        residue.append(code + (22 if atom in ("CA", "C", "N", "O", "OXT") else 0))
    d, ix = cKDTree(p).query(x, k=12, distance_upper_bound=7)
    valid = ix < len(p)
    ix = np.minimum(ix, len(p) - 1)
    vec = (p[ix] - x[:, :, None, :]) / np.maximum(1e-8, d[..., None])
    out = np.zeros((*d.shape, 6), np.uint8)
    out[..., 0] = roles[ix] + 1
    out[..., 1] = np.asarray(residue)[ix]
    out[..., 2] = np.rint(np.minimum(d, 7) * 32)
    out[..., 3:] = 127 + np.rint(vec * 127)
    out[~valid] = 0
    return out
