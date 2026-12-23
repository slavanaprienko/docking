"""Directional protein atom messages, pose competition and displacement estimates."""

import torch
from torch import nn
from .contest import Contest


class Interface(Contest):
    def __init__(self, width=96):
        super().__init__(width)
        self.role = nn.Embedding(11, 32)
        self.residue = nn.Embedding(44, 32)
        self.radial = nn.Linear(16, 32)
        self.query = nn.Linear(69, 32)
        self.message = nn.Sequential(
            nn.SiLU(), nn.Linear(32, 48), nn.SiLU(), nn.Linear(48, 32)
        )
        self.project = nn.Linear(64, width)
        self.force = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 32)
        )
        self.register_buffer("centers", torch.linspace(1.0, 7.0, 16))

    def environment(self, edges, lig):
        role, residue, r = edges[..., :3].long().unbind(-1)
        d = r.float() / 32
        direction = (edges[..., 3:].float() - 127) / 127
        strength = (role != 0) * ((7 - d) / 3).clamp(0, 1)
        rbf = torch.exp(-((d[..., None] - self.centers) / 0.45).square())
        pair = (
            self.role(role)
            + self.residue(residue)
            + self.radial(rbf)
            + self.query(lig)[:, None, :, None]
        )
        messages = self.message(pair) * strength[..., None]
        vectors = messages.transpose(-1, -2) @ direction
        summary = torch.cat(
            [messages.sum(-2), torch.linalg.vector_norm(vectors.float(), dim=-1)], -1
        )
        return self.project(summary), vectors

    def forward(self, s, lig, adj, pos, mask, edges):
        valid = mask[:, None, :, None]
        adj = adj.masked_fill(~(mask[:, :, None] & mask[:, None, :]), 0)
        pocket, vectors = self.environment(edges, lig)
        h = self.input_norm(self.scalar(s) + self.ligand(lig)[:, None] + pocket)
        h = self.local(h.masked_fill(~valid, 0), adj, valid)
        h = self.competition(h, pos.masked_fill(~valid, 0), valid)
        h = self.final(h, adj, valid)
        displacement = (self.force(h).unsqueeze(-2) @ vectors).squeeze(-2) * valid
        atom = self.atom_head(h).squeeze(-1).masked_fill(~valid.squeeze(-1), 0)
        n = mask.sum(-1).clamp_min(1)[:, None, None]
        mean = h.sum(2) / n
        peak = h.masked_fill(~valid, torch.finfo(h.dtype).min).amax(2)
        relative = mean - mean.mean(1, keepdim=True)
        logits = self.pose_head(torch.cat([mean, peak, relative], -1)).squeeze(-1)
        return logits + atom.sum(-1) / n.squeeze(-1), atom, displacement


def rigid_step(poses, displacements, limit=0.75):
    """Project predicted movements onto bounded rigid rotations and translations."""
    import numpy as np

    x = np.asarray(poses, float)
    y = np.asarray(displacements, float)
    if (
        x.ndim != 3
        or x.shape != y.shape
        or x.shape[-1] != 3
        or x.shape[1] < 3
        or not np.isfinite([x, y]).all()
        or not 0 < limit <= 2
    ):
        raise ValueError("Invalid rigid update")
    center = x.mean(1, keepdims=True)
    a = x - center
    for _ in range(10):
        b = a + y
        u, _, v = np.linalg.svd(a.transpose(0, 2, 1) @ b)
        u[:, :, -1] *= np.sign(np.linalg.det(u @ v))[:, None]
        updated = a @ (u @ v) + center + y.mean(1, keepdims=True)
        size = np.linalg.norm(updated - x, axis=-1).max(1)
        if np.all(size <= limit):
            return updated
        y = np.where((size > limit)[:, None, None], y * 0.5, y)
    return np.where((size > limit)[:, None, None], x, updated)


@torch.inference_mode()
def predict(model, row, edges):
    """Return scores and unconstrained movement vectors for one pose list."""
    if model.training:
        raise ValueError("Use eval mode")
    device = next(model.parameters()).device
    s, lig, a, p = [
        torch.as_tensor(row[n], dtype=torch.float32, device=device)[None]
        for n in ("scalar", "lig", "adj", "pos")
    ]
    e = torch.as_tensor(edges, device=device)
    if e.dtype != torch.uint8 or e.shape != (*s.shape[1:3], 12, 6):
        raise ValueError("Expected 12 encoded neighbors per ligand atom")
    mask = torch.ones(lig.shape[:2], dtype=torch.bool, device=device)
    scores, _, delta = model(s / 127, lig, a, p, mask, e[None])
    if not scores.isfinite().all() or not delta.isfinite().all():
        raise ValueError("Nonfinite outputs")
    return scores[0].cpu().numpy(), delta[0].cpu().numpy()
