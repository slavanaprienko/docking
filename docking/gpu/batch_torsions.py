"""Rigid-fragment rotations for a batch of independent ligand trees."""

import torch
from torch.nn import functional as F


class _Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, angles, xyz, bonds, moving):
        # Apply descendants first so every axis can use the input frame.
        row = torch.arange(len(xyz), device=xyz.device)[:, None]
        a = xyz[row, bonds[..., 0]]
        axes = F.normalize(xyz[row, bonds[..., 1]] - a, dim=-1)
        out = xyz[:, None].expand(-1, angles.size(1), -1, -1)
        sin = angles.sin()
        cos = angles.cos()
        for i in reversed(range(bonds.size(1))):
            axis = axes[:, None, i, None]
            delta = out - a[:, None, i, None]
            perp = torch.linalg.cross(axis, delta)
            displacement = sin[:, :, i, None, None] * perp + (
                1 - cos[:, :, i, None, None]
            ) * torch.linalg.cross(axis, perp)
            out = out + moving[:, None, i, :, None] * displacement
        ctx.save_for_backward(out, bonds, moving)
        return out

    @staticmethod
    def backward(ctx, grad):
        # Sum torques for all descendants simultaneously, then project each
        # onto its bond axis in the final frame. No intermediate poses needed.
        x, bonds, moving = ctx.saved_tensors
        b, s, n, _ = x.shape
        endpoints = x.gather(2, bonds.reshape(b, 1, -1, 1).expand(-1, s, -1, 3))
        p = endpoints[:, :, ::2]
        axis = F.normalize(endpoints[:, :, 1::2] - p, dim=-1)
        wrench = torch.cat((grad, torch.linalg.cross(x, grad)), dim=-1)
        sums = torch.bmm(moving, wrench.transpose(1, 2).reshape(b, n, s * 6))
        force, moment = sums.reshape(b, -1, s, 6).transpose(1, 2).chunk(2, -1)
        torque = moment - torch.linalg.cross(p, force)
        return (axis * torque).sum(-1), None, None, None


def rotate(xyz, angles, bonds, moving):
    """Differentiate angles only. Inputs describe a fixed reference conformation."""
    if xyz.requires_grad or moving.requires_grad:
        raise ValueError("Only torsion angles are trainable")
    if not bonds.size(1):
        return xyz[:, None] + angles.sum(-1)[:, :, None, None] * 0
    return _Rotate.apply(angles, xyz, bonds, moving)


def internal(x, limits):
    """One-sided steric penalty on nonlocal pairs in the upper triangle."""
    d = torch.cdist(x, x, compute_mode="use_mm_for_euclid_dist")
    return 4 * F.relu(limits[:, None] - d).square().sum((-2, -1))
