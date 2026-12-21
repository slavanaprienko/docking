"""Sample training lists from the extended archive, retaining original evaluation inputs."""

from pathlib import Path
import sys

import numpy as np
import torch

from .train import fit, load

from .pack_extra import CHANNELS


def augment(batches, folder):
    files = sorted(folder.glob("b*.npz"))
    for (d, meta, _), f in zip(batches, files, strict=True):
        with np.load(f) as z:
            counts = z["counts"]
            if counts.shape != (len(meta),) or np.any(counts[meta[:, 0] != 0]):
                raise ValueError("Additional poses must only enter training cases")
            if (counts < 0).any() or (counts > z["rms"].shape[1]).any():
                raise ValueError("Invalid candidate counts")
            device = d["rms"].device
            pool = {
                k: torch.cat([d[k], torch.as_tensor(z[k], device=device)], dim=1)
                for k in CHANNELS
            }
            d["pool"] = pool
            d["counts"] = torch.as_tensor(counts, device=device) + 24


def single_hit(rms, counts, u, *, ranked=False):
    """Keep uniform samples when there is no hit or fewer than 23 misses."""
    col = torch.arange(u.size(1), device=u.device)
    valid = col < counts[:, None]
    hits = valid & (rms < 2)
    misses = valid & ~hits
    feasible = hits.any(1) & (misses.sum(1) >= 23)
    # Choose the positive uniformly. In the ranked arm give the first 24
    # search misses priority over additional archive candidates.
    chosen = u.masked_fill(~hits, 2).argmin(1, keepdim=True)
    cost = u + (col >= 24) if ranked else u
    cost = cost.masked_fill(~misses, 3).scatter(1, chosen, -1.0)
    cost = torch.where(feasible[:, None], cost, u.masked_fill(~valid, 3))
    selected = cost.topk(24, largest=False).indices
    # Retain original search order so the selected hit has no designated slot.
    return selected.sort(1).values


def resample(batches, seed, epoch, *, strategy="uniform"):
    """Keep six original passes, sample without replacement on six others."""
    for j, (d, _, _) in enumerate(batches):
        pool = d["pool"]
        if epoch % 2:
            for k in CHANNELS:
                d[k] = pool[k][:, :24]
            continue
        counts = d["counts"]
        g = torch.Generator(device=counts.device).manual_seed(
            seed + 10000 * epoch + 100 * j
        )
        u = torch.rand(pool["rms"].shape, generator=g, device=counts.device)
        col = torch.arange(u.size(1), device=u.device)
        if strategy == "uniform":
            idx = (
                u.masked_fill(col >= counts[:, None], 2).topk(24, largest=False).indices
            )
        elif strategy in ("single", "ranked"):
            idx = single_hit(pool["rms"], counts, u, ranked=strategy == "ranked")
        else:
            raise ValueError(strategy)
        idx = torch.where(counts[:, None] == 24, col[:24], idx)
        row = torch.arange(len(counts), device=u.device)[:, None]
        for k in CHANNELS:
            d[k] = pool[k][row, idx]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    torch.set_float32_matmul_precision("high")
    data = load(root / "bank")
    augment(data, root / "extra")
    for name, width, rate in (("small", 64, 0.002), ("large", 512, 0.0007)):
        target = root / name
        (target / "checkpoints").mkdir(parents=True)
        for seed in (41, 113, 997):
            fit(seed, data, target, width=width, learning_rate=rate, sampler=resample)
    print("complete", flush=True)
