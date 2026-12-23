"""Choose optimization trajectories after an inexpensive common probe."""

import numpy as np
import torch
from .vote import score_pool


def choose(strategy, energy, neural, count, groups=32):
    """Keep seed order on ties and return trajectory IDs in original order."""
    if energy.ndim != 1 or not 1 <= count <= len(energy) or not energy.isfinite().all():
        raise ValueError("Invalid probe scores or count")
    if strategy == "seed":
        return torch.arange(count, device=energy.device)
    order = torch.argsort(energy, stable=True)
    if strategy == "energy":
        return order[:count].sort().values
    if (
        strategy not in ("learned", "stratified")
        or neural is None
        or neural.shape != energy.shape
        or not neural.isfinite().all()
    ):
        raise ValueError("Invalid strategy or neural scores")
    if strategy == "learned":
        return torch.argsort(-neural, stable=True)[:count].sort().values
    if not 1 <= groups <= count:
        raise ValueError("Expected one or more starts per group")
    # Each repeating block alternates native and perturbed torsions by conformer.
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order), device=order.device)
    value = neural - 0.5 * torch.log1p(rank.float())
    idx = torch.arange(len(order), device=order.device)
    slots = idx % groups
    best = value.new_full((groups,), -torch.inf).scatter_reduce_(
        0, slots, value, reduce="amax"
    )
    winners = idx.new_full((groups,), len(order)).scatter_reduce_(
        0, slots, torch.where(value == best[slots], idx, len(order)), reduce="amin"
    )
    preferred = value.clone()
    preferred[winners] = torch.inf
    return torch.argsort(-preferred, stable=True)[:count].sort().values


def selector(strategy, count, ranker, encoded, ccd, groups=32):
    def select(x, energy):
        neural = None
        if strategy in ("learned", "stratified"):
            poses = x.detach().cpu().numpy().astype(np.float64)
            logits = score_pool(ranker, encoded, ccd, poses, prior=0)
            neural = torch.as_tensor(logits, device=x.device)
        return choose(strategy, energy, neural, count, groups)

    return select
