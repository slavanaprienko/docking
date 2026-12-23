"""Pose-ranking network with ligand graph and spatial competition."""

import torch
from torch import nn
from torch.nn import functional as F


class GraphBlock(nn.Module):
    """Propagate local pocket evidence along the normalized ligand graph."""

    def __init__(self, width):
        super().__init__()
        self.update = nn.Sequential(
            nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, h, adj, mask):
        neighbors = torch.matmul(adj[:, None], h)
        return self.norm(h + self.update(torch.cat((h, neighbors), dim=-1))) * mask


class PoseCompetition(nn.Module):
    """Compare each atom's pocket evidence across the candidate ensemble."""

    def __init__(self, width, heads=4):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.update = nn.Sequential(
            nn.Linear(2 * width + heads, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.norm = nn.LayerNorm(width)
        self.register_buffer("scales", torch.tensor([0.75, 1.5, 3.0, 6.0]))

    def forward(self, h, pos, mask):
        # Group candidates by atom; only relative geometry enters the model.
        b, k, a, width = h.shape
        x = h.transpose(1, 2)
        coords = pos.transpose(1, 2).float()
        delta = coords.unsqueeze(-2) - coords.unsqueeze(-3)
        d2 = delta.square().sum(-1)
        log_kernel = -d2.unsqueeze(2) / (2 * self.scales.view(1, 1, -1, 1, 1).square())
        # Spatial support across distinct candidates at four resolutions.
        support = (log_kernel.exp().sum(-1) - 1) / max(k - 1, 1)
        support = support.transpose(-1, -2)
        qkv = self.qkv(x).reshape(b, a, k, 3, self.heads, self.head_dim)
        q, key, value = qkv.permute(3, 0, 1, 4, 2, 5).unbind(0)
        # Content attention with a spatial prior. Broad kernels can relate
        # alternative binding modes; narrow kernels compare nearly shared sites.
        context = F.scaled_dot_product_attention(
            q, key, value, attn_mask=log_kernel.clamp_min(-12).to(q.dtype)
        )
        context = context.transpose(2, 3).reshape(b, a, k, width)
        update = self.update(torch.cat((x, context - x, support.to(x.dtype)), dim=-1))
        return self.norm(x + update).transpose(1, 2) * mask


class Contest(nn.Module):
    """Score a slate of poses and individual ligand atoms (higher is better).

    Scalar descriptors are normalized to [-1, 1] before calling this model.
    Ligand features and row-normalized bond adjacency are used as stored.
    All geometry is independent of the coordinate frame and slate ordering.
    """

    def __init__(self, width=64):
        super().__init__()
        self.scalar = nn.Linear(222, width)
        self.ligand = nn.Linear(69, width)
        self.input_norm = nn.LayerNorm(width)
        self.local = GraphBlock(width)
        self.competition = PoseCompetition(width)
        self.final = GraphBlock(width)
        self.atom_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        self.pose_head = nn.Sequential(
            nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, 1)
        )

    def forward(self, s, lig, adj, pos, mask):
        mask = mask.bool()
        valid = mask[:, None, :, None]
        adj = adj.masked_fill(~(mask[:, :, None] & mask[:, None, :]), 0)
        h = self.input_norm(self.scalar(s) + self.ligand(lig)[:, None])
        h = self.local(h.masked_fill(~valid, 0), adj, valid)
        h = self.competition(h, pos.masked_fill(~valid, 0), valid)
        h = self.final(h, adj, valid)
        atom = self.atom_head(h).squeeze(-1).masked_fill(~valid.squeeze(-1), 0)
        n = mask.sum(-1).clamp_min(1)[:, None, None]
        mean = h.sum(2) / n
        peak = h.masked_fill(~valid, torch.finfo(h.dtype).min).amax(2)
        peak = peak.masked_fill(~mask.any(-1)[:, None, None], 0)
        relative = mean - mean.mean(1, keepdim=True)
        logits = self.pose_head(torch.cat((mean, peak, relative), dim=-1)).squeeze(-1)
        return logits + atom.sum(-1) / n.squeeze(-1), atom
