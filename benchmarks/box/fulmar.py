"""Train Fulmar to score each placement independently from its contacts."""

import torch
from torch import nn
from torch.nn import functional as F

from .graph_data import moments


class Fulmar(nn.Module):
    def __init__(self, examples, atom_dim=48, pose_dim=80):
        super().__init__()
        mean, inverse = moments(examples, "atom")
        self.register_buffer("atom_mean", torch.from_numpy(mean))
        self.register_buffer("atom_inverse", torch.from_numpy(inverse))
        a, p = atom_dim, pose_dim
        self.chem = nn.Linear(75, 2 * a)
        self.local = nn.Linear(160, a)
        self.local_norm = nn.LayerNorm(a)
        self.bonds = nn.Linear(2 * a, a)
        self.bond_norm = nn.LayerNorm(a)
        self.context = nn.Linear(3 * a, a)
        self.context_norm = nn.LayerNorm(a)
        self.quality = nn.Linear(a, 4)
        self.pack = nn.Linear(4 * a + 4, p)
        self.pack_norm = nn.LayerNorm(p)
        self.energy = nn.Linear(p, 1)
        self.drop = nn.Dropout(0.15)

    def forward(self, atom, link, mask, features):
        del features
        x = ((atom - self.atom_mean) * self.atom_inverse).clamp(-7.0, 7.0) * mask
        # The first 25 channels describe the query graph alone, so chemical
        # conditioning is identical for every conformation of a molecule.
        u = x[:, :1, :, :25]
        v = link[:, None] @ u
        scale, shift = self.chem(torch.cat([u, v, link[:, None] @ v], dim=-1)).chunk(2, dim=-1)
        a = self.local_norm(self.local(x))
        a = F.silu(a * (1.0 + 0.6 * scale.tanh()) + shift) * mask
        m = self.bonds(torch.cat([a, link[:, None] @ a], dim=-1))
        b = self.bond_norm(a + F.silu(m)) * mask
        h = self.context(torch.cat([a, b, link[:, None] @ b], dim=-1))
        c = self.context_norm(b + F.silu(h)) * mask
        quality = self.quality(c)
        focus = (quality[..., 2:] - 1.0e4 * (1.0 - mask)).softmax(2)
        pooled = (focus.transpose(-1, -2) @ c).flatten(-2)
        count = mask.sum(2)
        combined = torch.cat(
            [c.sum(2) / count, (c - 1.0e4 * (1.0 - mask)).amax(2), pooled, (quality * mask).sum(2) / count],
            dim=-1,
        )
        result = self.energy(self.drop(F.silu(self.pack_norm(self.pack(self.drop(combined))))))
        return result.squeeze(-1), quality[..., :2]
