"""Recompute atom contacts on device for every placement, including translations."""

import torch
from torch import nn
from .contest import GraphBlock, PoseCompetition


def perturb(pos, reference_delta, rms, mask, generator):
    """Translate half of each list. The optimal symmetry mapping survives translation."""
    b, k = pos.shape[:2]
    opts = dict(device=pos.device, generator=generator)
    direction = torch.nn.functional.normalize(torch.randn(b, k, 3, **opts), dim=-1)
    radius = 0.25 + 3.75 * torch.rand(b, k, 1, **opts).square()
    active = torch.rand(b, k, **opts).argsort(-1) < k // 2
    move = direction * radius * active.unsqueeze(-1)
    mean = (reference_delta.float() * mask[:, None, :, None]).sum(2) / mask.sum(-1)[
        :, None, None
    ]
    d2 = rms.float().square() + move.square().sum(-1) - 2 * (move * mean).sum(-1)
    return pos + move[:, :, None], torch.where(
        active, d2.clamp_min(0).sqrt(), rms.float()
    )


class Shift(nn.Module):
    """Encode ligand geometry with directional protein messages and cross-pose attention."""

    def __init__(self, width=384):
        super().__init__()
        self.chem = nn.Linear(69, width)
        self.role = nn.Embedding(11, 32)
        self.residue = nn.Embedding(44, 32)
        self.ligand = nn.Linear(69, 32)
        self.radial = nn.Linear(20, 32)
        self.register_buffer("knots", torch.linspace(1, 7, 20))
        self.pair = nn.Sequential(
            nn.SiLU(), nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 48)
        )
        self.env = nn.Linear(96, width)
        self.norm = nn.LayerNorm(width)
        self.local = nn.ModuleList(GraphBlock(width) for _ in range(4))
        self.compare = nn.ModuleList(PoseCompetition(width) for _ in range(2))
        self.readout = nn.Sequential(
            nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, 1)
        )

    def neighborhood(self, lig, pos, protein):
        b, k, n, _ = pos.shape
        p = protein[:, :, :3]
        with (
            torch.no_grad(),
            torch.autocast(device_type=pos.device.type, enabled=False),
        ):
            d = torch.cdist(pos.flatten(1, 2).float(), p.float())
            d.masked_fill_(protein[:, None, :, 3] == 0, torch.inf)
            ids = d.topk(min(16, p.shape[1]), largest=False, sorted=False).indices
        rows = protein[
            torch.arange(b, device=p.device)[:, None, None, None], ids.view(b, k, n, -1)
        ]
        delta = rows[..., :3] - pos.unsqueeze(-2)
        dist = delta.norm(dim=-1)
        role, res = rows[..., 3:].long().unbind(-1)
        weight = ((7 - dist) / 3).clamp(0, 1) * (role > 0)
        rbf = torch.exp(-((dist[..., None] - self.knots) / 0.4).square())
        h = (
            self.role(role)
            + self.residue(res)
            + self.radial(rbf)
            + self.ligand(lig)[:, None, :, None, :]
        )
        msg = self.pair(h) * weight.unsqueeze(-1)
        direction = delta / dist.clamp_min(0.01).unsqueeze(-1)
        vectors = msg.transpose(-1, -2) @ direction
        return self.env(torch.cat([msg.sum(-2), vectors.float().norm(dim=-1)], -1))

    def forward(self, lig, adj, pos, mask, protein):
        live = mask[:, None, :, None]
        pos = pos.masked_fill(~live, 0)
        adj = adj.masked_fill(~(mask[:, :, None] & mask[:, None, :]), 0)
        h = self.norm(self.neighborhood(lig, pos, protein) + self.chem(lig)[:, None])
        h = h.masked_fill(~live, 0)
        for i, block in enumerate(self.local):
            h = block(h, adj, live)
            if i in (0, 2):
                h = self.compare[i // 2](h, pos, live)
        mean = h.sum(2) / mask.sum(-1).clamp_min(1)[:, None, None]
        peak = h.masked_fill(~live, torch.finfo(h.dtype).min).amax(2)
        return self.readout(
            torch.cat([mean, peak, mean - mean.mean(1, keepdim=True)], -1)
        ).squeeze(-1)


def encode_protein(encoded, origin):
    """Prepare atom coordinates, chemical roles and residue types in the pose frame."""
    import numpy as np
    from .neighbors import RESIDUES

    codes = []
    for row in encoded.atom_info:
        name = row["residue"]
        code = RESIDUES.index(name) + 1 if name in RESIDUES else 21
        codes.append(code + (22 if row["name"] in ("CA", "C", "N", "O", "OXT") else 0))
    if not np.isin(encoded.p_types, np.arange(10)).all():
        raise ValueError("Unknown protein role")
    return np.column_stack(
        [encoded.protein[:, :3] - origin, encoded.p_types + 1, codes]
    ).astype("f")


@torch.inference_mode()
def score(model, row, protein):
    """Score all poses jointly, with the protein and row positions in the same frame."""
    if model.training:
        raise ValueError("Use eval mode")
    device = next(model.parameters()).device
    lig, adj, pos, p = [
        torch.as_tensor(t, dtype=torch.float32, device=device)[None]
        for t in (row["lig"], row["adj"], row["pos"], protein)
    ]
    if p.ndim != 3 or p.shape[2] != 5 or not p.shape[1] or not pos.shape[1]:
        raise ValueError("Expected nonempty poses and protein")
    out = model(
        lig, adj, pos, torch.ones(lig.shape[:2], dtype=torch.bool, device=device), p
    )
    if not out.isfinite().all():
        raise ValueError("Nonfinite prediction")
    return out[0].cpu().numpy()


def translation_gradient(model, row, protein, index):
    """Derivative of one score under translation of only that candidate."""
    if model.training:
        raise ValueError("Use eval mode")
    device = next(model.parameters()).device
    lig, adj, pos, p = [
        torch.as_tensor(t, dtype=torch.float32, device=device)[None]
        for t in (row["lig"], row["adj"], row["pos"], protein)
    ]
    if not 0 <= index < pos.shape[1]:
        raise ValueError("Invalid pose index")
    mask = torch.ones(lig.shape[:2], dtype=torch.bool, device=device)
    with torch.enable_grad():
        shift = torch.zeros(3, device=device, requires_grad=True)
        select = torch.arange(pos.shape[1], device=device) == index
        moved = pos + select[None, :, None, None] * shift
        value = model(lig, adj, moved, mask, p)[0, index]
        (gradient,) = torch.autograd.grad(value, shift)
    if not gradient.isfinite().all():
        raise ValueError("Nonfinite gradient")
    return gradient.detach().cpu().numpy()
