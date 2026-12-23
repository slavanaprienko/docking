"""Restrained, differentiable clash relief for a fixed ranked heavy-atom slate."""

import numpy as np
import torch
from rdkit import Chem
from scipy.spatial import cKDTree
from .torsions import Torsions


def relax(
    mol,
    encoded,
    poses,
    *,
    device="cuda",
    steps=60,
    max_move=1.2,
    guidance=None,
    contact_model=None
):
    """Return poses in the original order. Keep the best bounded iterate per pose.

    The score is a soft repulsion plus a displacement restraint. Heavy atom
    covalent geometry is preserved by rigid motions and rotations about
    single bonds. Optional Guidance replaces the displacement penalty.
    A fixed neighbor list covers every admissible displacement.
    """
    xyz = np.asarray(poses, dtype=np.float64)
    if (
        xyz.ndim != 3
        or xyz.shape[1:] != (mol.GetNumAtoms(), 3)
        or not len(xyz)
        or not np.isfinite(xyz).all()
        or not 0 < max_move <= 3
        or steps < 0
    ):
        raise ValueError("Invalid coordinates or relaxation limits")
    if all(a.HasProp("ccd_name") for a in mol.GetAtoms()) and tuple(
        a.GetProp("ccd_name") for a in mol.GetAtoms()
    ) != tuple(encoded.names):
        raise ValueError("Ligand order mismatch")
    p = encoded.protein
    lig = encoded.ligand[0]
    if len(lig) != xyz.shape[1] or not len(p):
        raise ValueError("Invalid atom counts")
    k, n, _ = xyz.shape
    torsion = Torsions(mol, device=device)
    cutoff = max(2.2, 0.83 * (lig[:, 6].max() + p[:, 6].max())) + max_move
    pairs = cKDTree(xyz.reshape(-1, 3)).sparse_distance_matrix(
        cKDTree(p[:, :3]), cutoff, output_type="coo_matrix"
    )
    i, j = pairs.row, pairs.col
    left, right = lig[i % n], p[j]
    polar = (left[:, 8] * right[:, 9] + left[:, 9] * right[:, 8]) > 0
    contact = 0.83 * (left[:, 6] + right[:, 6]) - 0.19 * polar
    metal = (encoded.p_types[j] == 7) & (left[:, 9] > 0)
    contact = np.where(metal, 2.08, contact)
    a, b = np.where(np.triu(Chem.GetDistanceMatrix(mol) >= 3, 1))
    inside = 0.78 * (lig[a, 6] + lig[b, 6])
    u, v = torch.as_tensor(np.stack([a, b]), device=device)
    base = torch.as_tensor(xyz, dtype=torch.float32, device=device)
    pi = torch.as_tensor(i, dtype=torch.long, device=device)
    owner = pi // n
    rec = base.new_tensor(right[:, :3])
    limits = base.new_tensor(contact)
    internal = base.new_tensor(inside)

    penalty = (
        None if guidance is None else guidance.bind(base, pi, rec, polar, metal, limits)
    )

    adjust = None if contact_model is None else contact_model.bind(base, i, j, max_move)

    def objective(x):
        sep = (x.reshape(-1, 3)[pi] - rec).norm(dim=-1)
        pair = torch.relu(limits - sep).square()
        external = x.new_zeros(k).index_add(0, owner, pair)
        if adjust is not None:
            external = external + adjust(x, pair)
        strain = torch.relu(internal - (x[:, u] - x[:, v]).norm(dim=-1)).square().sum(1)
        restraint = (
            penalty(x, sep)
            if penalty is not None
            else 0.035 * (x - base).square().sum((1, 2))
        )
        return external + 2 * strain + restraint

    best = objective(base)
    keep = base
    params = base.new_zeros((k, 6 + torsion.count), requires_grad=True)
    rate = base.new_tensor([0.055] * 3 + [0.008] * 3 + [0.035] * torsion.count)
    m = v2 = 0.0
    for step in range(steps):
        x = torsion.apply(base, params[:, 6:])
        center = x.mean(1, keepdim=True)
        axis = params[:, None, 3:6].expand_as(x)
        cross = torch.linalg.cross(axis, x - center)
        moved = (
            x
            + 2
            * (cross + torch.linalg.cross(axis, cross))
            / (1 + axis.square().sum(-1, keepdim=True))
            + params[:, None, :3]
        )
        score = objective(moved)
        dist = (moved - base).norm(dim=-1).amax(1)
        loss = score + 5 * torch.relu(dist - max_move).square()
        (grad,) = torch.autograd.grad(loss.sum(), params)
        with torch.no_grad():
            take = (score < best) & (dist <= max_move)
            best = torch.where(take, score, best)
            keep = torch.where(take[:, None, None], moved, keep)
            m = 0.9 * m + 0.1 * grad
            v2 = 0.999 * v2 + 0.001 * grad.square()
            factor = (
                (1 - 0.9 * step / steps)
                * (1 - 0.999 ** (step + 1)) ** 0.5
                / (1 - 0.9 ** (step + 1))
            )
            params -= factor * rate * m / (v2.sqrt() + 1e-8)
    return keep.cpu().numpy().astype(float)
