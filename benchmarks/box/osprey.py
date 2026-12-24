"""Learn a spatial correspondence between poses of the same query.

Osprey can match a well-placed fragment even when the rest of the two poses
disagrees. The graph supplies atom correspondence, not a reference structure.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .graph_data import moments
from .learn import WIDTH


def overlap(xyz):
    # Avoid cancellation in pockets far from the global coordinate origin.
    x = (xyz - xyz.mean(1, keepdim=True)).transpose(1, 2)
    sq = x.square().sum(-1, keepdim=True)
    d2 = (sq + sq.transpose(-1, -2) - 2.0 * (x @ x.transpose(-1, -2))).clamp_min(0.0)
    remote = 1.0 - torch.eye(x.shape[2])
    return (torch.exp(-0.50 * d2) * remote, torch.exp(-0.10 * d2) * remote)


class Osprey(nn.Module):
    def __init__(self, examples, atom_dim=48, pose_dim=96):
        super().__init__()
        for mode in ("atom", "pose"):
            mean, inverse = moments(examples, mode)
            self.register_buffer(mode + "_mean", torch.from_numpy(mean))
            self.register_buffer(mode + "_inverse", torch.from_numpy(inverse))
        a, p, v = atom_dim, pose_dim, max(8, atom_dim // 4)
        self.environment = nn.Linear(160, a)
        self.env_norm = nn.LayerNorm(a)
        self.chemical = nn.Linear(3 * a, a)
        self.chem_norm = nn.LayerNorm(a)
        self.pose = nn.Linear(WIDTH, p)
        self.pose_norm = nn.LayerNorm(p)
        self.reliable = nn.Linear(a, 2 + v)
        self.prior = nn.Linear(p, 2)
        self.exchange = nn.Linear(2 * a + 2 * v + 6, a)
        self.exchange_norm = nn.LayerNorm(a)
        self.quality = nn.Linear(a, 4)
        self.fuse = nn.Linear(4 * a + 2 * p + 4, p)
        self.fuse_norm = nn.LayerNorm(p)
        self.weight = nn.Linear(p, 1)
        self.rivals = nn.Linear(4 * p + 2, p)
        self.rivals_norm = nn.LayerNorm(p)
        self.logit = nn.Linear(p, 1)
        self.drop = nn.Dropout(0.16)

    def forward(self, environment, links, mask, descriptors, xyz):
        local = ((environment - self.atom_mean) * self.atom_inverse).clamp(-7, 7)
        pose = ((descriptors - self.pose_mean) * self.pose_inverse).clamp(-7, 7)
        if self.training:
            pose[:, :, 24:58] *= torch.rand((len(pose), 1, 1)) > 0.24
            pose[:, :, :24] *= torch.rand((len(pose), 1, 1)) > 0.14
        a = F.silu(self.env_norm(self.environment(local))) * mask
        chem = torch.cat([a, a - a.mean(1, keepdim=True), links[:, None] @ a], dim=-1)
        a = self.chem_norm(a + F.silu(self.chemical(chem))) * mask
        p = F.silu(self.pose_norm(self.pose(pose)))
        tight, broad = overlap(xyz)
        info = self.reliable(a)
        # Attention here is across poses, independently for each atom.
        density = (1.0 + tight.sum(-1)).transpose(1, 2)[..., None]
        logits = info[..., :2] + self.prior(p)[:, :, None] - 0.5 * density.log()
        weights = logits.softmax(dim=1).transpose(1, 2)
        values = info[..., 2:].transpose(1, 2)
        shared = []
        for k, kernel in enumerate((tight, broad)):
            attention = kernel * weights[..., k].unsqueeze(-2)
            mass = attention.sum(-1, keepdim=True)
            mean = (attention @ values) / (mass + 0.04)
            normal = kernel.mean(-1, keepdim=True)
            shared.append(torch.cat([mean, mass, normal, mass - normal], dim=-1).transpose(1, 2))
        exchange = torch.cat([a, links[:, None] @ a, *shared], dim=-1)
        a = self.exchange_norm(a + F.silu(self.exchange(exchange))) * mask
        quality = self.quality(a)
        count = mask.sum(2)
        focus = (quality[..., 2:] - 1.0e4 * (1.0 - mask)).softmax(2)
        pooled = (focus.transpose(-1, -2) @ a).flatten(-2)
        per_pose = torch.cat(
            [
                a.sum(2) / count,
                (a - 1.0e4 * (1.0 - mask)).amax(2),
                pooled,
                (quality * mask).sum(2) / count,
                p,
                p - p.mean(1, keepdim=True),
            ],
            dim=-1,
        )
        h = F.silu(self.fuse_norm(self.fuse(self.drop(per_pose))))
        score = self.weight(h).softmax(1)
        mean = score.transpose(1, 2) @ h
        # Whole-pose similarity is the fraction of atoms sharing a basin.
        # Weight support by each rival's reliability and mask padded atoms.
        valid = mask.transpose(1, 2)
        agreement = (broad * valid).sum(1) / count
        shared = agreement * score.transpose(1, 2)
        signal = shared.sum(-1, keepdim=True)
        other = (shared @ h) / (signal + 0.04)
        rivals = torch.cat(
            [h, h - mean, h - h.mean(1, keepdim=True), h - other, signal, agreement.mean(-1, keepdim=True)],
            dim=-1,
        )
        final = self.rivals_norm(h + F.silu(self.rivals(rivals)))
        return self.logit(self.drop(final)).squeeze(-1), quality[..., :2]
