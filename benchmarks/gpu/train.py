"""Fixed epoch GPU pilot. Store held-out logits and weights on the pod volume."""

import time
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from fixed_dock.gpu.contest import Contest


device = "cuda"


epochs = 12


def load(path):
    batches = []
    for f in sorted(path.glob("b*.npz")):
        with np.load(f) as z:
            meta = z["meta"]
            tensors = {k: torch.as_tensor(z[k], device=device) for k in z.files}
        batches.append((tensors, meta, json.load(open(f.with_suffix(".json")))))
    return batches


def inputs(data, idx):
    q = {k: v[idx] for k, v in data.items() if k not in ("pool", "counts")}
    m = q["meta"]
    mask = torch.arange(q["lig"].shape[1], device=device)[None, :] < m[:, 2:3]
    return (
        q["scalar"].float() / 127,
        q["lig"].float(),
        q["adj"].float(),
        q["pos"].float(),
        mask,
    ), q


def loss(scores, atoms, q, mask):
    rms = q["rms"].float()
    err = q["err"].float()
    good = (rms < 2).float()
    soft = (1 + (rms / 2.0) ** 4).reciprocal()
    target = good + soft
    target = target / (target.sum(-1, keepdim=True) + 1e-6)
    rank = -(scores.log_softmax(-1) * target).sum(-1)
    point = F.binary_cross_entropy_with_logits(
        scores, 0.75 * good + 0.25 * soft, reduction="none"
    ).mean(-1)
    atom = F.binary_cross_entropy_with_logits(
        atoms.float(), (1 + (err / 1.6) ** 4).reciprocal(), reduction="none"
    )
    atom = (atom * mask[:, None]).sum((1, 2)) / (24 * mask.sum(1))
    weight = q["meta"][:, 3].float().pow(-0.33) * (1 + 0.5 * q["meta"][:, 1])
    return (
        (rank * (0.2 + 0.8 * soft.amax(-1)) + 0.7 * point + atom) * weight
    ).sum() / weight.sum()


def evaluate(model, batches):
    result = {}
    model.eval()
    with torch.inference_mode():
        for d, meta, labels in batches:
            for ids in np.array_split(
                np.where(meta[:, 0] == 1)[0], max(1, len(meta) // 96 + 1)
            ):
                if not len(ids):
                    continue
                x, q = inputs(d, torch.tensor(ids, device=device))
                scores, atoms = model(*x)
                assert torch.isfinite(scores).all()
                for i, logits, rms in zip(
                    ids, scores.cpu().numpy(), q["rms"].cpu().numpy()
                ):
                    result[labels[i][0]] = dict(
                        protein=labels[i][1],
                        domain=int(meta[i, 1]),
                        scores=logits.tolist(),
                        rms=rms.tolist(),
                    )
    return result


def fit(
    seed,
    batches,
    root,
    *,
    width=64,
    learning_rate=0.002,
    architecture="contest",
    sampler=None,
):
    random.seed(seed)
    torch.manual_seed(seed)
    if architecture == "spatial":
        from fixed_dock.gpu.spatial import SpatialContest

        model = SpatialContest(width=width).to(device)
    elif architecture == "contest":
        model = Contest(width=width).to(device)
    else:
        raise ValueError(architecture)
    opt = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.015, fused=True
    )
    start = time.time()
    for epoch in range(epochs):
        if sampler is not None:
            sampler(batches, seed, epoch)
        model.train()
        jobs = []
        for d, meta, _ in batches:
            ids = torch.tensor(np.where(meta[:, 0] == 0)[0], device=device)
            n = 64 if d["lig"].shape[1] <= 48 else 32
            jobs.extend(
                (d, i)
                for i in ids[torch.randperm(len(ids), device=device)].split(n)
                if len(i)
            )
        random.shuffle(jobs)
        values = []
        for d, idx in jobs:
            x, q = inputs(d, idx)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, atoms = model(*x)
            obj = loss(pred.float(), atoms, q, x[-1])
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            values.append(obj.detach())
        avg = torch.stack(values).mean().item()
        assert np.isfinite(avg)
        print(
            seed,
            epoch + 1,
            round(avg, 4),
            round(time.time() - start, 2),
            round(torch.cuda.max_memory_allocated() / 1e9, 2),
            flush=True,
        )
        if epoch == 7:
            opt.param_groups[0]["lr"] = learning_rate / 4
    target = root / "checkpoints" / f"contest-{seed}.pt"
    torch.save(
        dict(
            state=model.state_dict(),
            seed=seed,
            epochs=epochs,
            width=width,
            architecture=architecture,
        ),
        target,
    )
    result = evaluate(model, batches)
    assert len(result) == 2189
    (root / "checkpoints" / f"validation-{seed}.json").write_text(json.dumps(result))
    return result


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    root = Path(sys.argv[1])
    (root / "checkpoints").mkdir(exist_ok=True)
    batches = load(root / "bank")
    print("GPU", torch.cuda.get_device_name(0), "torch", torch.__version__, flush=True)
    models = [fit(s, batches, root) for s in (41, 113, 997)]
    for domain in (1, 0):
        keys = [k for k, v in models[0].items() if v["domain"] == domain]
        rms = np.array([models[0][k]["rms"] for k in keys])
        z = np.array([[m[k]["scores"] for k in keys] for m in models])
        prior = -np.log1p(np.arange(24))
        for name, score in [
            ("native", np.broadcast_to(prior, rms.shape)),
            ("single", z[0]),
            ("mean", z.mean(0)),
            ("blend", z.mean(0) + 0.5 * prior),
        ]:
            ranked = np.take_along_axis(rms, (-score).argsort(1), axis=1)
            print(
                domain,
                name,
                len(keys),
                [(ranked[:, :n].min(1) < 2).sum().item() for n in (1, 9, 24)],
                flush=True,
            )
