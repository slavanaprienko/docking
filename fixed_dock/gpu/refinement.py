"""Experimental rigid proposals using the continuous geometry score only."""

import math
import torch
from .geometry import Pocket


def transform(rows, rotation, translation):
    """Use a unit quaternion with positive real component to rotate atom axes too."""
    q = rotation[:, None, :]
    den = 1 + q.square().sum(-1, keepdim=True)

    def rotate(v):
        perp = torch.linalg.cross(q.expand_as(v), v)
        return v + 2 * (perp + torch.linalg.cross(q.expand_as(v), perp)) / den

    xyz = rows[..., :3]
    center = xyz.mean(1, keepdim=True)
    moved = rotate(xyz - center) + center + translation[:, None, :]
    return torch.cat((moved, rotate(rows[..., 3:6]), rows[..., 6:]), -1)


def proposals(
    encoded,
    coefficients,
    *,
    device="cuda",
    steps=12,
    batch_size=8,
    radius=0.85,
    rate=0.045,
):
    """Optimize all poses independently. Keep the best in-bound step, including zero.

    Outputs are the original and proposed continuous physics scores and proposed
    xyz. Higher is better. These are candidate proposals, not calibrated ranks.
    """
    if not (0 < radius <= 0.85 and 0 < rate < 1 and batch_size >= 1 and steps >= 0):
        raise ValueError("Invalid optimizer parameters")
    pocket = Pocket(encoded, device=device)
    rows = torch.tensor(encoded.ligand, device=device, dtype=torch.float32)
    if not len(rows) or not len(pocket.lt) or not len(pocket.pt):
        raise ValueError("Expected at least one pose with receptor and ligand atoms")
    weights = torch.tensor(coefficients, device=device, dtype=rows.dtype)
    if weights.shape != (890,) or not torch.isfinite(weights).all():
        raise ValueError("Expected 890 finite coefficients")
    weights = weights * math.sqrt(25 / len(pocket.lt))

    def optimize(batch):
        initial = pocket.features(batch, batch_size=batch_size) @ weights
        best, xyz = initial, batch[..., :3]
        displacement = torch.zeros(len(batch), 6, device=device, requires_grad=True)
        opt = torch.optim.Adam([displacement], lr=rate)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            moved = transform(batch, displacement[:, :3] * 0.25, displacement[:, 3:])
            scores = pocket.features(moved, batch_size=batch_size) @ weights
            (-scores.sum()).backward()
            opt.step()
            with torch.no_grad():
                new = transform(batch, displacement[:, :3] * 0.25, displacement[:, 3:])
                value = pocket.features(new, batch_size=batch_size) @ weights
                delta = new[..., :3] - batch[..., :3]
                rms2 = delta.square().sum(-1).mean(-1)
                keep = (rms2 <= radius**2) & (value > best)
                best = torch.where(keep, value, best)
                xyz = torch.where(keep[:, None, None], new[..., :3], xyz)
        return initial, best, xyz

    result = [optimize(chunk) for chunk in rows.split(batch_size)]
    outputs = tuple(torch.cat(parts) for parts in zip(*result))
    if not all(torch.isfinite(t).all() for t in outputs):
        raise ValueError("Non-finite proposal or score")
    return outputs
