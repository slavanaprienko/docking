"""Alternate evidence across poses with spatial context within each pose."""

import torch
from torch import nn
from torch.nn import functional as F
from .contest import Contest, PoseCompetition


class SpatialCompetition(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.compare = PoseCompetition(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(2 * width, width),
        )
        self.final = nn.LayerNorm(width)
        self.drop = nn.Dropout(0.15)
        # Last head has no distance penalty, for molecule-wide context.
        self.register_buffer("decay", torch.tensor([0.22, 0.055, 0.014, 0.0]))

    def forward(self, h, pos, mask):
        h = self.compare(h, pos, mask)
        b, k, a, w = h.shape
        q, key, v = self.qkv(h).reshape(b, k, a, 3, 4, w // 4).permute(3, 0, 1, 4, 2, 5)
        d2 = (pos.float().unsqueeze(-2) - pos.float().unsqueeze(-3)).square().sum(-1)
        bias = -d2.unsqueeze(2) * self.decay[:, None, None]
        bias = bias.masked_fill(~mask.transpose(-1, -2).unsqueeze(2), -torch.inf)
        context = F.scaled_dot_product_attention(q, key, v, attn_mask=bias.to(q.dtype))
        update = self.project(context.transpose(2, 3).reshape_as(h))
        h = self.norm(h + self.drop(update))
        return self.final(h + self.drop(self.ff(h))) * mask


class SpatialContest(Contest):
    def __init__(self, width=512):
        super().__init__(width)
        self.competition = SpatialCompetition(width)
