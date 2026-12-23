"""Rank a full search by the support neighboring trajectories give each pose."""

import numpy as np
import torch

from .ranking import diverse, features


@torch.inference_mode()
def select(poses, logits, *, keep=9, width=1.5, device="cpu", return_gains=False):
    """Greedy Gaussian coverage in the fixed pocket frame, keeping 1 Å separation.

    Treat each search trajectory as a vote weighted by its logit. The marginal
    credit for representing it decreases as closer poses enter the shortlist.
    """
    xyz = torch.as_tensor(poses, dtype=torch.float32, device=device)
    scores = torch.as_tensor(logits, dtype=torch.float32, device=device)
    if (
        xyz.ndim != 3
        or xyz.shape[-1] != 3
        or not xyz.numel()
        or scores.shape != (len(xyz),)
        or not torch.isfinite(xyz).all()
        or not torch.isfinite(scores).all()
        or not np.isfinite(width)
        or width <= 0
        or keep < 1
    ):
        raise ValueError(
            "Expected nonempty finite poses, one logit each and positive width and count"
        )
    # Remove the shared offset to reduce cancellation in squared distances.
    x = (xyz - xyz[0].mean(0)).flatten(1)
    d2 = torch.cdist(x, x).square() / xyz.shape[1]
    d2.fill_diagonal_(0)
    kernel = torch.exp(d2 * (-0.5 / width**2))
    mass = scores.softmax(0)
    covered = torch.zeros_like(mass)
    excluded = torch.zeros_like(mass, dtype=torch.bool)
    order = []
    gains = []
    for _ in range(min(keep, len(scores))):
        gain = (kernel - covered).clamp_min_(0) @ mass
        gain.masked_fill_(excluded, -torch.inf)
        idx = gain.argmax()
        if excluded[idx]:
            break
        order.append(idx)
        gains.append(gain[idx])
        covered = torch.maximum(covered, kernel[idx])
        excluded |= d2[idx] < 1
    ids = torch.stack(order).cpu().numpy()
    return (ids, torch.stack(gains).cpu().numpy()) if return_gains else ids


def score_pool(ranker, encoded, ccd, poses, *, seed=17, workers=1, prior=0.5):
    row = features(encoded, ccd, poses, workers=workers)
    return ranker.pooled_scores(row, seed) - prior * np.log1p(np.arange(len(poses)))


def compare(ranker, encoded, ccd, poses, *, seed=17, keep=9):
    """Compare the same energy-sorted pool with and without neighborhood voting."""
    logits = score_pool(ranker, encoded, ccd, poses, seed=seed)
    direct = diverse(poses, np.argsort(-logits, kind="stable"), keep)
    voted = select(poses, logits, keep=keep, device=ranker.device)
    return direct, voted
