"""Train an independent pocket classifier on the frozen Contest split."""

import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from fixed_dock.gpu.verifier import Verifier
from .train import load, inputs, evaluate, loss


def objective(logits, atoms, q, mask):
    rms = q["rms"].float()
    labels = (rms[..., None] < rms.new_tensor([1.0, 2.0, 4.0])).float()
    binary = F.binary_cross_entropy_with_logits(
        logits.float(), labels, reduction="none"
    )
    return loss(logits[:, :, 1].float(), atoms, q, mask) + binary.mean()


class Head(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *args):
        logits, atoms = self.model(*args)
        return logits[:, :, 1], atoms


def train(root):
    random.seed(711)
    torch.manual_seed(711)
    torch.set_float32_matmul_precision("high")
    batches = load(root / "bank")
    model = Verifier().cuda()
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0006, weight_decay=0.03, fused=True
    )
    start = time.monotonic()
    for epoch in range(16):
        jobs = []
        for data, meta, _ in batches:
            ids = torch.tensor(np.flatnonzero(meta[:, 0] == 0), device="cuda")
            batch = 32 if data["lig"].shape[1] <= 32 else 16
            jobs.extend(
                (data, idx)
                for idx in ids[torch.randperm(len(ids), device="cuda")].split(batch)
                if len(idx)
            )
        random.shuffle(jobs)
        values = []
        if epoch in (10, 14):
            optimizer.param_groups[0]["lr"] *= 0.3
        for data, idx in jobs:
            x, q = inputs(data, idx)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, atoms = model(*x)
            value = objective(logits, atoms, q, x[-1])
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
    result = evaluate(Head(model), batches)
    assert len(result) == 2189
    (root / "validation.json").write_text(json.dumps(result))
    print("complete", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    train(Path(sys.argv[1]))
