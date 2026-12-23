"""Batched rigid or flexible placement of multiple compounds in one pocket."""

import torch
from torch.nn import functional as F
from .batch_torsions import rotate, internal


def sample(grid, xyz, index, radius):
    """Interpolate a different atom field at each position with one lookup.

    Stack the cubic fields along z. Explicitly clamp each field's local
    coordinate to avoid sampling the adjacent field outside the box.
    """
    c, n, _, _ = grid.shape
    u = (xyz / radius).clamp(-1, 1)
    z = ((u[..., 2] + 1) * (n - 1) + index[:, None] * (2 * n)) / (c * n - 1) - 1
    points = torch.cat((u[..., :2], z.unsqueeze(-1)), dim=-1)
    return F.grid_sample(
        grid.reshape(1, 1, c * n, n, n),
        points[None],
        align_corners=True,
        padding_mode="border",
    )[0, 0]


def place(grid, xyz, types, mask, initial, *, radius=10.0, steps=48, flex=None):
    """Minimize field and boundary energy for every ligand/start independently.

    Return the best energy and center-relative pose of every trajectory.
    Positions start as centered (batch, atom, 3) coordinates. Initial
    transforms hold translations, scalar-first quaternions and optional
    torsion offsets in radians. The flexible input supplies heavy-atom
    bond indices, descendant masks and upper-triangular clash limits.
    """
    count = 0 if flex is None else flex["bonds"].size(1)
    if (
        grid.ndim != 4
        or len(set(grid.shape[1:])) != 1
        or grid.size(-1) < 2
        or xyz.ndim != 3
        or xyz.size(2) != 3
        or xyz.shape[:2] != mask.shape
        or types.shape != mask.shape
        or mask.dtype != torch.bool
        or initial.ndim != 3
        or initial.size(2) != 7 + count
        or initial.size(0) != xyz.size(0)
        or not initial.size(1)
        or not mask.any(1).all()
        or radius <= 0
        or steps < 1
        or types.dtype != torch.long
        or types.min() < 0
        or types.max() >= len(grid)
    ):
        raise ValueError("Invalid pocket or ligand batch")
    if flex is not None:
        b, n = mask.shape
        bonds = flex["bonds"]
        if (
            bonds.shape != (b, count, 2)
            or bonds.dtype != torch.long
            or flex["moving"].shape != (b, count, n)
            or flex["limits"].shape != (b, n, n)
            or (bonds < 0).any()
            or (bonds >= n).any()
            or flex["moving"].dtype != xyz.dtype
        ):
            raise ValueError("Invalid batched torsion topology")
    x = initial.detach().clone().requires_grad_(True)
    coords = xyz.detach()[:, None]
    fields = grid.detach()
    rate = x.new_tensor([0.18] * 3 + [0.045] * 4 + [0.08] * count)
    m = torch.zeros_like(x)
    v = torch.zeros_like(x)
    best = x.new_full(x.shape[:2], torch.inf)
    poses = x.new_zeros((*best.shape, xyz.size(1), 3))
    for t in range(steps + 1):
        if count:
            coords = rotate(xyz.detach(), x[..., 7:], flex["bonds"], flex["moving"])
            coords = (
                coords
                - (coords * mask[:, None, :, None]).sum(2, keepdim=True)
                / mask.sum(1)[:, None, None, None]
            )
        q = F.normalize(x[..., None, 3:7], dim=-1)
        axis = q[..., 1:]
        a = torch.linalg.cross(axis, coords)
        p = (
            coords
            + 2 * (q[..., :1] * a + torch.linalg.cross(axis, a))
            + x[..., None, :3]
        )
        value = sample(fields, p, types, radius)
        penalty = 5 * F.relu(p.abs() - radius).square().sum(-1)
        energy = ((value + penalty) * mask[:, None]).sum(-1)
        if flex is not None:
            energy = energy + internal(coords, flex["limits"])
        with torch.no_grad():
            poses.copy_(torch.where((energy < best)[..., None, None], p, poses))
            torch.minimum(best, energy, out=best)
        if t == steps:
            break
        (grad,) = torch.autograd.grad(energy.sum(), x)
        with torch.no_grad():
            m.lerp_(grad, 0.1)
            v.lerp_(grad.square(), 0.001)
            factor = (
                (1 - 0.9 * t / steps)
                * (1 - 0.999 ** (t + 1)) ** 0.5
                / (1 - 0.9 ** (t + 1))
            )
            x.addcdiv_(rate * m, v.sqrt() + 1e-8, value=-factor)
    return best, poses.masked_fill(~mask[:, None, :, None], 0)
