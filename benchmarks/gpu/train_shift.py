"""Compare two initial-state matched fits on the same frozen protein split."""

from pathlib import Path
import json
import random
import sys
import time
import torch
from torch.nn import functional as F
import numpy as np
from fixed_dock.gpu.shift import Shift, perturb


def batches(root, device):
    out = []
    for f in sorted((root / "bank").glob("b*.npz")):
        with (
            np.load(f) as z,
            np.load(root / "edges" / f.name) as e,
            np.load(root / "pockets" / f.name) as p,
        ):
            meta = z["meta"]
            data = {
                k: torch.as_tensor(z[k], device=device)
                for k in ("lig", "adj", "pos", "meta", "rms")
            }
            data["protein"] = torch.as_tensor(p["protein"], device=device)
            data["delta"] = torch.as_tensor(e["delta"], device=device)
            assert (
                len(data["protein"]) == len(meta)
                and data["delta"].shape == data["pos"].shape
            )
        out.append((data, meta, json.loads(f.with_suffix(".json").read_text())))
    return out


def inputs(d, ids, gen=None):
    lig, adj, pos, rms, p = [
        d[k][ids].float() for k in ("lig", "adj", "pos", "rms", "protein")
    ]
    m = d["meta"][ids]
    mask = torch.arange(lig.shape[1], device=lig.device)[None, :] < m[:, 2:3]
    if gen is not None:
        pos, rms = perturb(pos, d["delta"][ids], rms, mask, gen)
    return (lig, adj, pos, mask, p), rms, m


def objective(scores, rms, m):
    good = (rms < 2).float()
    soft = 1 / (1 + (rms / 2) ** 4)
    target = good + soft
    target = target / target.sum(-1, keepdim=True).clamp_min(1e-6)
    rank = -(scores.log_softmax(-1) * target).sum(-1)
    point = F.binary_cross_entropy_with_logits(
        scores, 0.75 * good + 0.25 * soft, reduction="none"
    ).mean(-1)
    weight = m[:, 3].float().pow(-0.33) * (1 + 0.5 * m[:, 1])
    return (
        (rank * (0.2 + 0.8 * soft.amax(-1)) + 0.7 * point) * weight
    ).sum() / weight.sum()


def train(root, data, augment):
    seed = 932
    random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator(device="cuda").manual_seed(341) if augment else None
    name = "shift" if augment else "plain"
    net = Shift().cuda()
    print(name, sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=0.02, fused=True)
    start = time.monotonic()
    for epoch in range(14):
        jobs = []
        for d, meta, _ in data:
            ids = torch.tensor(np.flatnonzero(meta[:, 0] == 0), device="cuda")
            jobs.extend(
                (d, j)
                for j in ids[torch.randperm(len(ids), device="cuda")].split(32)
                if len(j)
            )
        random.shuffle(jobs)
        if epoch in (8, 12):
            opt.param_groups[0]["lr"] *= 0.3
        values = []
        for d, j in jobs:
            x, rms, m = inputs(d, j, gen)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = net(*x)
            v = objective(scores.float(), rms, m)
            v.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            values.append(v.detach())
        avg = torch.stack(values).mean().item()
        assert np.isfinite(avg)
        print(
            name,
            epoch + 1,
            avg,
            time.monotonic() - start,
            torch.cuda.max_memory_allocated() / 1e9,
            flush=True,
        )
    net.eval()
    torch.save(net.state_dict(), root / (name + ".pt"))
    results = {}
    with torch.inference_mode():
        for d, meta, labels in data:
            for ids in torch.tensor(
                np.flatnonzero(meta[:, 0] == 1), device="cuda"
            ).split(32):
                if not len(ids):
                    continue
                x, rms, _ = inputs(d, ids)
                scores = net(*x)
                if not scores.isfinite().all():
                    raise ValueError("Nonfinite prediction")
                for i, s, r in zip(
                    ids.tolist(), scores.tolist(), rms.tolist(), strict=True
                ):
                    k, a = labels[i]
                    results[k] = dict(scores=s, rms=r, protein=a)
    assert len(results) == 2189
    (root / (name + ".json")).write_text(json.dumps(results))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    torch.set_float32_matmul_precision("high")
    data = batches(root, "cuda")
    for augment in (False, True):
        train(root, data, augment)
    print("complete", flush=True)
