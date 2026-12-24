"""Fit a local optimizer on external poses, projecting through valid motions."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from docking.refine import helm
from docking.refine.rigid._models import FEATURE_SHA256
from .learn import roster


@dataclass
class Example:
    scalar: np.ndarray
    vector: np.ndarray
    field: np.ndarray
    projection: np.ndarray
    target: np.ndarray


def read(row, *, inputs):
    key = row["pair"]
    path = inputs / row["split"] / (key + ".npz")
    if not path.is_file():
        return None
    with np.load(path) as z:
        if str(z["version"]) != helm.VERSION or str(z["key"]) != key:
            raise ValueError("Unexpected movement archive")
        s, v, f, m, y = (z[k] for k in ("scalar", "vector", "field", "map", "target"))
        n, a, _ = s.shape
        if (
            not 1 <= n <= 6
            or not a
            or v.shape[:2] != (n, a)
            or v.shape[-1] != 3
            or f.shape != (n, a, 3)
            or y.shape != f.shape
            or m.shape[::2] != (n, 3 * a)
            or not all(np.isfinite(x).all() for x in (s, v, f, m, y))
            or not np.allclose(np.sqrt(np.square(y).sum(2).mean(1)), z["rmsd"], atol=1.0e-5)
        ):
            raise ValueError("Invalid displacement supervision")
        return Example(s, v, f, m, y)


def read_all(rows, inputs, workers):
    with ThreadPoolExecutor(workers) as pool:
        return [x for x in pool.map(partial(read, inputs=inputs), rows) if x is not None]


def batches(data, count, rng=None):
    order = sorted(range(len(data)), key=lambda i: data[i].scalar.shape[1])
    if rng is not None:
        for k in range(0, len(order), 4 * count):
            subset = order[k : k + 4 * count]
            rng.shuffle(subset)
            order[k : k + 4 * count] = subset
    groups = [order[k : k + count] for k in range(0, len(order), count)]
    if rng is not None:
        rng.shuffle(groups)
    for ids in groups:
        examples = [data[i] for i in ids]
        size = sum(len(e.scalar) for e in examples)
        atoms = max(e.scalar.shape[1] for e in examples)
        rank = max(e.projection.shape[1] for e in examples)
        shape = (size, atoms)
        scalar = np.zeros((*shape, examples[0].scalar.shape[-1]), np.float32)
        vector = np.zeros((*shape, examples[0].vector.shape[-2], 3), np.float32)
        mask = np.zeros((*shape, 1), np.float32)
        field = np.zeros((*shape, 3), np.float32)
        target = np.zeros_like(field)
        projection = np.zeros((size, rank, atoms * 3), np.float32)
        k = 0
        for e in examples:
            n, a, _ = e.scalar.shape
            sl = slice(k, k + n)
            scalar[sl, :a] = e.scalar
            vector[sl, :a] = e.vector
            field[sl, :a] = e.field
            mask[sl, :a] = 1.0
            target[sl, :a] = e.target
            projection[sl, : e.projection.shape[1], : 3 * a] = e.projection
            k += n
        yield tuple(map(torch.from_numpy, (scalar, vector, field, mask, projection, target)))


class Net(nn.Module):
    def __init__(self, examples, width):
        super().__init__()
        sums = squares = 0.0
        count = 0
        for i in range(0, len(examples), 256):
            x = np.concatenate([e.scalar[0] for e in examples[i : i + 256]]).astype(float)
            sums += x.sum(0)
            squares += np.square(x).sum(0)
            count += len(x)
        mean = sums / count
        sd = np.sqrt(np.maximum(squares / count - mean**2, 0.03**2))
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("inverse", torch.as_tensor(1.0 / sd, dtype=torch.float32))
        self.atom = nn.Linear(len(mean), width)
        self.atom_norm = nn.LayerNorm(width)
        self.message = nn.Linear(2 * width, width)
        self.message_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, examples[0].vector.shape[-2])
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.drop = nn.Dropout(0.12)

    def forward(self, scalar, vector, field, mask):
        x = ((scalar - self.mean) * self.inverse).clamp(-6.0, 6.0)
        a = F.silu(self.atom_norm(self.atom(x))) * mask
        center = a.sum(1, keepdim=True) / mask.sum(1, keepdim=True)
        hidden = F.silu(self.message_norm(self.message(torch.cat([a, a - center], dim=-1))))
        coefficient = self.out(self.drop(hidden))
        return field + (coefficient[..., None] * vector).sum(2)


def delta(force, projection):
    flat = force.flatten(1).unsqueeze(-1)
    return (projection.transpose(1, 2) @ (projection @ flat)).reshape_as(force)


def rms(residual, mask):
    return torch.sqrt(residual.square().sum((1, 2)) / mask.sum((1, 2)) + 1.0e-6)


def objective(y, field, base, mask, matrix):
    dist = rms(y, mask)
    prediction = delta(field, matrix)
    after = rms(y - prediction, mask)
    # Avoid pushing already close poses away from the optimum. Central
    # examples on both sides of 2 Å receive the most gradient.
    focus = 0.12 + 0.88 * torch.exp(-0.5 * ((dist - 1.6) / 1.20).square())
    placement = after + 0.38 * torch.sigmoid((after - 2.0) / 0.28)
    cost = 0.08 * rms(field - base, mask) + 0.10 * rms(y - field, mask)
    return (focus * (placement + cost)).mean()


@torch.no_grad()
def metrics(net, data, batch):
    net.eval()
    records = []
    for scalar, vector, field, mask, mat, target in batches(data, batch):
        force = net(scalar, vector, field, mask)
        records.append(torch.stack([rms(target - delta(f, mat), mask) for f in (field, force)]).numpy())
    before, after = np.concatenate(records, axis=1)
    return dict(
        poses=len(before),
        base=int((before <= 2.0).sum()),
        hits=int((after <= 2.0).sum()),
        change=float(np.mean(after - before)),
        within1=int((after <= 1.0).sum()),
    )


def save(net, dest, example):
    values = {key: v.detach().cpu().numpy() for key, v in net.state_dict().items()}
    np.savez_compressed(dest, version=helm.VERSION, rigid=FEATURE_SHA256, **values)
    digest = sha256(dest.read_bytes()).hexdigest()
    weights = helm.load(dest, digest)
    x, v, f, mask, *_ = next(batches([example], 1))
    with torch.no_grad():
        actual = net(x, v, f, mask).numpy()
    portable = helm.predict(weights, x.numpy(), v.numpy(), f.numpy())
    if not np.allclose(actual, portable, rtol=1.0e-5, atol=1.0e-5):
        raise ValueError("CPU movement model does not match the fit")
    return digest


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    groups, _ = roster(args.root, args.upto)
    training, valid = [read_all(groups[name], args.inputs, args.readers) for name in ("train", "valid")]
    if not training or not valid:
        raise ValueError("Need local displacement examples from both partitions")
    net = Net(training, args.width)
    report = dict(
        version=helm.VERSION,
        train=len(training),
        valid=len(valid),
        poses=sum(len(x.target) for x in training),
        parameters=sum(w.numel() for w in net.parameters()),
        options={k: v for k, v in vars(args).items() if not isinstance(v, Path)},
        epochs=[],
    )
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.025)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=(len(training) + args.batch - 1) // args.batch,
        pct_start=0.18,
    )
    best = None
    print("Loaded", report, round(monotonic() - start, 1), flush=True)
    for epoch in range(1, args.epochs + 1):
        net.train()
        for x, v, f, mask, mat, target in batches(training, args.batch, rng):
            field = net(x, v, f, mask)
            loss = objective(target, field, f, mask, mat)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
        result = dict(epoch=epoch, **metrics(net, valid, args.batch))
        report["epochs"].append(result)
        strength = result["hits"] - 0.12 * result["poses"] * result["change"]
        if best is None or strength > best:
            best = strength
            report["best"] = result
            report["weights"] = save(net, args.output / "best.npz", valid[0])
        print("Epoch", round(monotonic() - start, 1), result, flush=True)
        (args.output / "study.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--upto", type=int)
    p.add_argument("--workers", "--readers", dest="readers", type=int, default=3)
    p.add_argument("--width", type=int, default=80)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=127)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--batch", type=int, default=32)
    run(p.parse_args())
