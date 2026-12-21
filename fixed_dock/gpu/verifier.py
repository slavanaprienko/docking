"""Pose-independent pocket classifier with distance-biased atom attention."""

import torch
from torch import nn
from torch.nn import functional as F


class AtomAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width))
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(width * 2, width),
        )

    def forward(self, x, bias):
        b, n, w = x.shape
        q, k, v = (
            self.qkv(x)
            .view(b, n, 3, self.heads, w // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.out(h.transpose(1, 2).reshape(b, n, w))
        return x + self.ff(x)


class Verifier(nn.Module):
    """Estimate pose success at 1, 2 and 4 A and per-atom agreement."""

    def __init__(self, width=192, heads=6, depth=4):
        super().__init__()
        self.inp = nn.Linear(222, width)
        self.chem = nn.Linear(69, width)
        self.dist = nn.Embedding(18, heads)
        self.blocks = nn.ModuleList(AtomAttention(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.atom = nn.Linear(width, 1)
        self.pool = nn.Linear(width, 1)
        self.pose = nn.Sequential(
            nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 3)
        )

    def forward(self, s, lig, adj, pos, mask):
        b, k, n, _ = s.shape
        live = mask[:, None, :].expand(b, k, n).reshape(-1, n).bool()
        x = (self.inp(s) + self.chem(lig)[:, None]).reshape(
            -1, n, self.inp.out_features
        )
        x = x.masked_fill(~live[:, :, None], 0)
        coords = pos.float().reshape(-1, n, 3).masked_fill(~live[:, :, None], 0)
        d = torch.cdist(coords, coords, compute_mode="donot_use_mm_for_euclid_dist")
        bucket = (d * 2).long().clamp(max=15).view(b, k, n, n)
        bucket = bucket.masked_fill(adj[:, None] > 0, 16)
        bucket = bucket.masked_fill(torch.eye(n, device=s.device, dtype=torch.bool), 17)
        bias = self.dist(bucket.reshape(-1, n, n)).permute(0, 3, 1, 2).contiguous()
        bias = bias.masked_fill(~live[:, None, None, :], -torch.inf)
        for layer in self.blocks:
            x = layer(x, bias)
        x = self.norm(x)
        atom = self.atom(x).squeeze(-1).masked_fill(~live, 0)
        attention = self.pool(x).squeeze(-1).masked_fill(~live, -torch.inf).softmax(-1)
        mean = (x * live[:, :, None]).sum(1) / live.sum(1, keepdim=True).clamp_min(1)
        context = (x * attention[:, :, None]).sum(1)
        logits = self.pose(torch.cat([mean, context], -1))
        return logits.view(b, k, 3), atom.view(b, k, n)


@torch.inference_mode()
def score_poses(model, row, batch_size=128):
    """Return the 2 Å logits from ranking.features, with no search-rank prior."""
    if model.training or batch_size < 1:
        raise ValueError("Use eval mode and positive batch size")
    device = next(model.parameters()).device
    scalar, lig, adj, pos = [
        torch.as_tensor(row[k], device=device, dtype=torch.float32)
        for k in ("scalar", "lig", "adj", "pos")
    ]
    if not len(scalar) or pos.shape != (*scalar.shape[:2], 3) or not len(lig):
        raise ValueError("Expected nonempty aligned features")
    mask = torch.ones(1, len(lig), device=device, dtype=torch.bool)
    outputs = []
    for s, p in zip(scalar.split(batch_size), pos.split(batch_size), strict=True):
        scores, _ = model(s[None] / 127, lig[None], adj[None], p[None], mask)
        outputs.append(scores[0, :, 1])
    result = torch.cat(outputs)
    if not result.isfinite().all():
        raise ValueError("Nonfinite pose score")
    return result.cpu().numpy()
