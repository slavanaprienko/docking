"""Balanced ridge ranking on similarities to measured assay compounds."""

from dataclasses import dataclass
import numpy as np
import torch
from torch.nn.functional import normalize


def reference_set(y, groups, limit=512, seed=119):
    y = np.asarray(y)
    groups = np.asarray(groups)
    if (
        y.ndim != 1
        or groups.shape != y.shape
        or limit < 1
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Expected aligned binary labels and scaffold groups")
    active = np.flatnonzero(y)
    negative = np.flatnonzero(y == 0)
    if not active.size or not negative.size:
        raise ValueError("Need examples from both classes")
    _, idx, counts = np.unique(groups[active], return_inverse=True, return_counts=True)
    p = 1 / np.sqrt(counts[idx])
    p /= p.sum()
    w = np.zeros(len(y))
    w[active] = 0.5 * p
    w[negative] = 0.5 / len(negative)
    rng = np.random.default_rng(seed)
    a = rng.choice(active, min(limit, len(active)), replace=False, p=p)
    n = rng.choice(negative, min(limit, len(negative)), replace=False)
    return np.r_[a, n], len(a), w


def views(counts, device):
    if counts.ndim != 2 or not counts.shape[1] or counts.shape[1] % 4:
        raise ValueError("Expected four equal-width count views")
    x = torch.as_tensor(counts, dtype=torch.float32, device=device)
    if not torch.isfinite(x).all() or (x < 0).any():
        raise ValueError("Counts must be nonnegative and finite")
    return (
        normalize(x.log1p().reshape(len(x), 4, -1), dim=2).transpose(0, 1).contiguous()
    )


def similarities(x, reference):
    cos = torch.bmm(x, reference.transpose(1, 2)).clamp(0, 1)
    return (cos / (2 - cos)).mean(0), cos.mean(0)


@dataclass
class AssayRidge:
    reference: torch.Tensor
    active_count: int
    coefficients: torch.Tensor
    offsets: torch.Tensor

    def predict(self, counts, batch=4096):
        if batch < 1 or counts.shape[1] != self.reference.shape[2] * 4:
            raise ValueError("Incompatible feature width or batch")
        result = []
        for start in range(0, len(counts), batch):
            x = views(counts[start : start + batch], self.reference.device)
            a, b = similarities(x, self.reference)
            outputs = [
                z @ w + offset
                for z, w, offset in zip(
                    (a, b), self.coefficients, self.offsets, strict=True
                )
            ]
            result.append(
                torch.stack([*outputs, a[:, : self.active_count].amax(1)], 1)
                .cpu()
                .numpy()
            )
        return np.concatenate(result) if result else np.empty((0, 3), np.float32)


def fit(counts, y, groups, *, device="cpu", batch=4096, limit=512):
    """Return Tanimoto ridge, cosine ridge and nearest-active scoring in one model."""
    ids, n, w = reference_set(y, groups, limit)
    if len(counts) != len(w) or batch < 1:
        raise ValueError("Invalid training rows")
    reference = views(counts[ids], device)
    gram = np.zeros((2, len(ids), len(ids)), float)
    mean = np.zeros((2, len(ids)), float)
    target = np.zeros_like(mean)
    labels = 2 * np.asarray(y, float) - 1
    for start in range(0, len(w), batch):
        sl = slice(start, start + batch)
        x = views(counts[sl], device)
        weight = torch.as_tensor(w[sl], device=device, dtype=torch.float32)[:, None]
        signed = (
            weight
            * torch.as_tensor(labels[sl], device=device, dtype=torch.float32)[:, None]
        )
        for i, z in enumerate(similarities(x, reference)):
            weighted = z * weight
            gram[i] += (z.T @ weighted).cpu().numpy()
            mean[i] += weighted.sum(0).cpu().numpy()
            target[i] += (z * signed).sum(0).cpu().numpy()
    beta = []
    for g, m, t in zip(gram, mean, target, strict=True):
        cov = (g + g.T) / 2 - np.outer(m, m)
        ridge = max(0.001 * cov.trace(), 1e-7)
        beta.append(np.linalg.solve(cov + ridge * np.eye(len(m)), t))
    beta = np.asarray(beta)
    coef = torch.as_tensor(beta, dtype=torch.float32, device=device)
    offset = torch.as_tensor(-(mean * beta).sum(1), dtype=torch.float32, device=device)
    return AssayRidge(reference, n, coef, offset)
