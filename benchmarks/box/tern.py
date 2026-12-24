"""Tern learns to place a flexible fragment using competing predictions of that query.

Each pose nominates reliable atoms. The network learns how much to move toward
those nominations. All displacements are differences in the receptor frame.
The network sees neither an experimental query conformation nor a site ligand.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .graph_data import moments
from .learn import WIDTH


def consensus(xyz, logits, dose):
    """Two spatial kernels for local precision and larger fragment corrections."""
    x = (xyz - xyz.mean(1, keepdim=True)).transpose(1, 2)
    r = x.square().sum(-1, keepdim=True)
    d2 = (r + r.transpose(-1, -2) - 2.0 * (x @ x.transpose(-1, -2))).clamp_min(0.0)
    tight = torch.exp(-0.5 * d2 / 1.1**2)
    broad = torch.exp(-0.5 * d2 / 2.6**2)
    population = tight.sum(-1).transpose(1, 2)[..., None].clamp_min(1.0)
    votes = (logits - 0.6 * population.log()).softmax(1).transpose(1, 2)
    out, evidence = [], []
    for i, radial in enumerate((tight, broad)):
        support = radial * votes[..., i].unsqueeze(-2)
        total = support.sum(-1, keepdim=True)
        delta = (support @ x - total * x) / (0.10 + total)
        out.append(delta.transpose(1, 2))
        evidence.append(
            torch.cat([total, total - votes[..., i : i + 1], radial.mean(-1, keepdim=True)], -1).transpose(
                1, 2
            )
        )
    field = out[0] * dose[..., 0:1] + out[1] * dose[..., 1:2]
    return field, torch.cat(evidence, -1)


class Tern(nn.Module):
    def __init__(self, examples, atom_dim, pose_dim):
        super().__init__()
        for mode in ("atom", "pose"):
            mean, inverse = moments(examples, mode)
            self.register_buffer(mode + "_mean", torch.from_numpy(mean))
            self.register_buffer(mode + "_inverse", torch.from_numpy(inverse))
        a, p = atom_dim, pose_dim
        self.env = nn.Linear(160, a)
        self.env_norm = nn.LayerNorm(a)
        self.message = nn.Linear(3 * a, a)
        self.message_norm = nn.LayerNorm(a)
        self.pose = nn.Linear(WIDTH, p)
        self.pose_norm = nn.LayerNorm(p)
        self.quality = nn.Linear(a, 6)
        self.prior = nn.Linear(p, 4)
        self.evidence = nn.Linear(2 * a + 10, a)
        self.evidence_norm = nn.LayerNorm(a)
        self.vote = nn.Linear(a, 2)
        self.pool = nn.Linear(4 * a + 2 * p + 4, p)
        self.pool_norm = nn.LayerNorm(p)
        self.gate = nn.Linear(p, 1)
        self.compare = nn.Linear(3 * p, p)
        self.compare_norm = nn.LayerNorm(p)
        self.rank = nn.Linear(p, 1)
        self.drop = nn.Dropout(0.16)

    def forward(self, environment, links, mask, descriptors, xyz):
        local = ((environment - self.atom_mean) * self.atom_inverse).clamp(-7, 7)
        pose = ((descriptors - self.pose_mean) * self.pose_inverse).clamp(-7, 7)
        if self.training:
            pose[:, :, 24:58] *= torch.rand((len(pose), 1, 1)) > 0.25
            pose[:, :, :24] *= torch.rand((len(pose), 1, 1)) > 0.12
        p = F.silu(self.pose_norm(self.pose(pose)))
        a = F.silu(self.env_norm(self.env(local))) * mask
        chem = torch.cat([a, links[:, None] @ a, a - a.mean(1, keepdim=True)], -1)
        a = self.message_norm(a + F.silu(self.message(chem))) * mask
        quality = self.quality(a)
        controls = quality[..., 2:] + self.prior(p)[:, :, None]
        field, mass = consensus(xyz, controls[..., :2], 0.95 * controls[..., 2:].sigmoid())
        # Neighboring atoms on the same fragment tend to move coherently.
        bond = links[:, None] @ field
        to_center = xyz - (xyz * mask).sum(2, keepdim=True) / mask.sum(2, keepdim=True)
        unit = to_center / to_center.norm(dim=-1, keepdim=True).clamp_min(0.1)
        motion = torch.stack(
            [
                field.square().sum(-1),
                (field * bond).sum(-1),
                (field - bond).square().sum(-1),
                (field * unit).sum(-1),
            ],
            -1,
        )
        detail = torch.cat([a, a - (links[:, None] @ a), mass, motion], -1)
        a = self.evidence_norm(a + F.silu(self.evidence(detail))) * mask
        focus = (self.vote(a) - 1.0e4 * (1.0 - mask)).softmax(2)
        pooling = (focus.transpose(-1, -2) @ a).flatten(-2)
        count = mask.sum(2)
        summary = torch.cat(
            [
                a.sum(2) / count,
                (a - 1.0e4 * (1.0 - mask)).amax(2),
                pooling,
                (quality[..., :2] * mask).sum(2) / count,
                (motion[..., :2] * mask).sum(2) / count,
                p,
                p - p.mean(1, keepdim=True),
            ],
            -1,
        )
        h = F.silu(self.pool_norm(self.pool(self.drop(summary))))
        center = self.gate(h).softmax(1).transpose(1, 2) @ h
        comparison = torch.cat([h, h - center, h - h.mean(1, keepdim=True)], -1)
        final = self.compare_norm(h + F.silu(self.compare(comparison)))
        return self.rank(self.drop(final)).squeeze(-1), quality[..., :2], field


def steering(field, target, labels, mask):
    # Match the part of each error that can be recovered by local moves.
    # Poses several angstroms from the answer still contribute ranking labels.
    d = (target - field).square().sum(-1, keepdim=True)
    weight = (0.08 + torch.sigmoid((3.4 - labels) / 0.48))[..., None, None] * mask
    loss = torch.sqrt(1.0 + d) - torch.sqrt(1.0 + target.square().sum(-1, keepdim=True))
    return (loss * weight).sum() / weight.sum()
