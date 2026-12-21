"""Train the interface ranker and geometry correction head on the Contest bank."""

import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from fixed_dock.gpu.interface import Interface
from .train import load, inputs, loss


def objective(scores, atoms, delta, q, mask):
    error = (delta.float() - q["delta"].float()).square().sum(-1)
    weight = mask[:, None, :] / (1 + (q["rms"].float()[:, :, None] / 2) ** 4)
    correction = ((error + 0.04).sqrt() * weight).sum() / weight.sum().clamp_min(1)
    return loss(scores.float(), atoms, q, mask) + 0.5 * correction


def train(root):
    random.seed(712)
    torch.manual_seed(712)
    torch.set_float32_matmul_precision("high")
    batches = load(root / "bank")
    for f, (data, _, _) in zip(
        sorted((root / "bank").glob("b*.npz")), batches, strict=True
    ):
        with np.load(root / "edges" / f.name) as z:
            for name in ("edges", "delta"):
                data[name] = torch.as_tensor(z[name], device="cuda")
            assert data["delta"].shape == data["pos"].shape
    model = Interface().cuda()
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0015, weight_decay=0.015, fused=True
    )
    start = time.monotonic()
    for epoch in range(14):
        jobs = []
        for data, meta, _ in batches:
            ids = torch.tensor(np.flatnonzero(meta[:, 0] == 0), device="cuda")
            batch = 48 if data["lig"].shape[1] <= 32 else 24
            jobs.extend(
                (data, idx)
                for idx in ids[torch.randperm(len(ids), device="cuda")].split(batch)
                if len(idx)
            )
        random.shuffle(jobs)
        values = []
        if epoch in (8, 12):
            optimizer.param_groups[0]["lr"] *= 0.3
        for data, idx in jobs:
            x, q = inputs(data, idx)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(*x, q["edges"])
            value = objective(*out, q, x[-1])
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            values.append(value.detach())
        avg = torch.stack(values).mean().item()
        if not np.isfinite(avg):
            raise RuntimeError("Nonfinite loss")
        print(
            epoch + 1,
            avg,
            time.monotonic() - start,
            torch.cuda.max_memory_allocated() / 1e9,
            flush=True,
        )
    torch.save(model.state_dict(), root / "progress.pt")
    model.eval()
    result = {}
    with torch.inference_mode():
        for data, meta, labels in batches:
            for indices in torch.tensor(
                np.flatnonzero(meta[:, 0] == 1), device="cuda"
            ).split(32):
                if not len(indices):
                    continue
                x, q = inputs(data, indices)
                scores, _, delta = model(*x, q["edges"])
                if not scores.isfinite().all() or not delta.isfinite().all():
                    raise ValueError("Nonfinite prediction")
                for i, s, r in zip(
                    indices.tolist(), scores.tolist(), q["rms"].tolist(), strict=True
                ):
                    key, protein = labels[i]
                    result[key] = dict(scores=s, rms=r, protein=protein)
    assert len(result) == 2189
    (root / "validation.json").write_text(json.dumps(result))
    print("complete", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    train(Path(sys.argv[1]))
