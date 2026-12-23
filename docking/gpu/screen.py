"""Assay-specific ranking using training-only count feature selection."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def select_columns(matrix, labels, width=256):
    """Select enriched, depleted and common bits with a prevalence floor."""
    if np.ndim(labels) != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary labels")
    y = np.asarray(labels, dtype=bool)
    matrix = matrix.tocsr(copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if matrix.shape[0] != len(y) or width < 4 or not 0 < y.sum() < len(y):
        raise ValueError("Expected aligned examples of both classes")
    n = len(y)
    df = np.asarray(matrix.getnnz(axis=0), float)
    pos = np.asarray(matrix[y].getnnz(axis=0), float)
    a = pos + 1
    b = df - pos + 1
    c = y.sum() - pos + 1
    d = n - y.sum() - (df - pos) + 1
    enrichment = np.log((a * d) / (b * c)) / np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    keep = {}
    for score, limit in (
        (enrichment, width // 2),
        (-enrichment, 3 * width // 4),
        (df * (n - df), width),
    ):
        for j in np.argsort(-score, kind="stable"):
            if len(keep) >= limit:
                break
            if 4 <= df[j] <= n - 4:
                keep[j] = None
    return np.array(list(keep), dtype=int)


class AssayRanker(nn.Module):
    """Learn additive and nonlinear contributions to within-assay rank."""

    def __init__(self, width):
        super().__init__()
        self.additive = nn.Linear(width, 1)
        self.local = nn.Sequential(
            nn.Linear(width, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(128, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        perturbed = F.dropout(x, p=0.25, training=self.training)
        return (self.additive(perturbed) + self.local(perturbed)).squeeze(-1)


def normalize(counts, phys, n):
    """Compute scaling constants on the training partition only."""
    if len(counts) != len(phys) or not 0 < n <= len(phys):
        raise ValueError("Invalid split")
    x = np.log1p(np.asarray(counts, dtype=np.float32))
    p = np.asarray(phys, dtype=np.float32)
    if not np.isfinite(x).all() or not np.isfinite(p).all():
        raise ValueError("Nonfinite descriptors")
    x = (x - x[:n].mean(0)) / np.maximum(0.3, x[:n].std(0))
    p = (p - p[:n].mean(0)) / np.maximum(0.02, p[:n].std(0))
    return np.column_stack([np.clip(x, -4, 4), np.clip(p, -4, 4)])


def train_one(x, y, scaffolds, seed, steps=240):
    """Draw rare positive series more frequently and emphasize hard negatives."""
    scaffolds = np.asarray(scaffolds)
    if np.ndim(y) != 1 or scaffolds.ndim != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary labels and scaffold vector")
    y = np.asarray(y, dtype=bool)
    if (
        len(x) != len(y)
        or len(y) != len(scaffolds)
        or not 0 < y.sum() < len(y)
        or steps < 1
    ):
        raise ValueError("Need aligned examples of both classes")
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    _, inv, freq = np.unique(scaffolds[pos], return_inverse=True, return_counts=True)
    w = freq[inv] ** (-0.5)
    rng = np.random.default_rng(seed)
    draws = np.column_stack(
        [rng.choice(pos, (steps, 64), p=w / w.sum()), rng.choice(neg, (steps, 1024))]
    )
    ids = torch.as_tensor(draws, device=x.device)
    torch.manual_seed(seed)
    net = AssayRanker(x.shape[1]).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.08)
    for i in range(steps):
        if i == int(0.75 * steps):
            opt.param_groups[0]["lr"] = 0.0004
        scores = net(x.index_select(0, ids[i]))
        a, b = scores[:64], scores[64:]
        hard = F.softmax(b.detach() * 1.5, dim=0)
        loss = (
            F.softplus(-a).mean()
            + 0.5 * F.softplus(b).mean()
            + 0.5 * (hard * F.softplus(b)).sum()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


@torch.inference_mode()
def predict(model, x):
    scores = torch.cat([model(batch) for batch in x.split(4096)]).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite predicted score")
    return scores


def rank_library(counts, phys, y, scaffolds, sid, valid, *, device="cpu", steps=240):
    """Training rows precede an unlabeled library. Invalid rows keep their slots."""
    from scipy.special import ndtri
    from scipy.stats import rankdata

    sid = np.asarray(sid)
    valid = np.asarray(valid)
    n = len(y)
    if (
        sid.ndim != 1
        or valid.shape != sid.shape
        or valid.dtype != bool
        or not valid.any()
        or len(np.unique(sid)) != len(sid)
        or len(counts) != n + len(sid)
    ):
        raise ValueError("Expected unique library IDs and an aligned boolean mask")
    x = torch.as_tensor(normalize(counts, phys, n), device=device)
    raw = np.stack(
        [
            predict(train_one(x[:n], y, scaffolds, seed, steps), x[n:])
            for seed in (31, 83, 131)
        ]
    )
    indices = np.flatnonzero(valid)
    margin = ndtri((rankdata(raw[:, indices], axis=1) - 0.5) / len(indices)).mean(0)
    order = np.arange(len(sid))
    order[indices] = indices[np.lexsort((sid[indices], -margin))]
    return order, raw
