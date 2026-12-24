"""Train the Breakwater residue contact predictor and pose selector on CPU."""

from argparse import ArgumentParser
from collections import Counter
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

from docking.refine import breakwater as B, sounder
from .learn import roster, WIDTH


@dataclass(frozen=True)
class Case:
    key: str
    family: str
    redock: bool
    static: np.ndarray
    local: np.ndarray
    features: np.ndarray
    target: np.ndarray
    label: np.ndarray


def read(row, *, folder, root):
    key = row["pair"]
    with np.load(folder / (key + ".npz")) as f, np.load(root / "decoys" / row["split"] / (key + ".npz")) as z:
        if (
            str(f["version"]) != B.VERSION
            or str(f["key"]) != key
            or str(z["pair"]) != key
            or str(f["family"]) != row["family"]
            or str(z["family"]) != row["family"]
            or str(z["schema"]) != sounder.schema()
            or not np.array_equal(f["label"], z["label"][:24])
        ):
            raise ValueError("Mismatched external examples")
        example = Case(
            key,
            row["family"],
            row["redock"],
            f["static"],
            f["values"],
            z["features"][:24].copy(),
            f["target"],
            f["label"].astype(np.float32),
        )
    n = len(example.static)
    if (
        example.static.shape != (n, 33)
        or not 0 < n <= B.RESIDUE_LIMIT
        or example.local.shape != (24, n, 39)
        or example.target.shape != (n, 6)
        or example.features.shape != (24, WIDTH)
        or not all(
            np.isfinite(m).all()
            for m in (example.static, example.local, example.features, example.target, example.label)
        )
    ):
        raise ValueError("Invalid contact features")
    return example


def stats(examples, field):
    counts = 0
    s = sq = 0.0
    for k in range(0, len(examples), 256):
        items = [getattr(e, field) for e in examples[k : k + 256]]
        block = np.concatenate([x.reshape(-1, x.shape[-1])[::5] for x in items]).astype(float)
        counts += len(block)
        s += block.sum(0)
        sq += (block * block).sum(0)
    mean = s / counts
    sigma = np.sqrt(np.maximum(0, sq / counts - mean * mean))
    return mean.astype(np.float32), (1.0 / np.maximum(sigma, 0.08)).astype(np.float32)


def batch(cases):
    n = max(len(e.static) for e in cases)
    local = np.zeros((len(cases), 24, n, 39), np.float32)
    static = np.zeros((len(cases), n, 33), np.float32)
    target = np.zeros((len(cases), n, 6), np.float32)
    mask = np.zeros((len(cases), n, 1), np.float32)
    for k, example in enumerate(cases):
        length = len(example.static)
        local[k, :, :length] = example.local
        static[k, :length] = example.static
        target[k, :length] = example.target
        mask[k, :length] = 1
    label = np.stack([e.label for e in cases])
    features = np.stack([e.features for e in cases]).astype(np.float32)
    inputs = tuple(map(torch.from_numpy, (static, local, features, mask)))
    return inputs, torch.from_numpy(target), torch.from_numpy(label)


class Breakwater(nn.Module):
    """Predict expected contacts from all candidates and evaluate individual hypotheses."""

    def __init__(self, training, dim=32, width=96):
        super().__init__()
        for field in ("local", "static", "features"):
            mean, scale = stats(training, field)
            self.register_buffer(field + "_mean", torch.from_numpy(mean))
            self.register_buffer(field + "_inverse", torch.from_numpy(scale))
        self.contact = nn.Linear(39, dim)
        self.residue = nn.Linear(33, dim)
        self.link = nn.LayerNorm(dim)
        self.pose = nn.Linear(WIDTH, width)
        self.norm = nn.LayerNorm(width)
        self.prior = nn.Linear(width, 1)
        self.focus = nn.Linear(dim, 1)
        self.compare = nn.Linear(3 * dim, dim)
        self.expected = nn.Linear(dim, 6)
        self.combine = nn.Linear(3 * dim + 12, dim)
        self.combine_norm = nn.LayerNorm(dim)
        self.quality = nn.Linear(dim, 4)
        self.pool = nn.Linear(4 * dim + 4 + 2 * width, width)
        self.pool_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 1)
        self.drop = nn.Dropout(0.2)

    def forward(self, site, x, desc, mask):
        observed = x[..., (0, 1, 2, 8, 6)]
        side = (x[..., :1] - x[..., 8:9]).clamp_min(0.0)
        observed = torch.cat((observed, side), dim=-1)
        site = ((site - self.static_mean) * self.static_inverse).clamp(-7, 7)
        x = ((x - self.local_mean) * self.local_inverse).clamp(-7, 7)
        desc = ((desc - self.features_mean) * self.features_inverse).clamp(-7, 7)
        if self.training:
            desc[:, :, 24:58] *= torch.rand((len(desc), 1, 1)) > 0.18
            desc[:, :, :24] *= torch.rand((len(desc), 1, 1)) > 0.15
        p = F.silu(self.norm(self.pose(desc)))
        r = self.residue(site)
        a = F.silu(self.link(self.contact(x) + r[:, None]))
        # Marginalize over rival poses to estimate what should occupy each residue.
        weights = (self.focus(a) + self.prior(p)[:, :, None]).softmax(1)
        site = F.silu(self.compare(torch.cat((r, a.mean(1), (weights * a).sum(1)), dim=-1)))
        expected = self.expected(site)
        overlap = expected.sigmoid()[:, None] * observed
        compare = torch.cat((a, a - a.mean(1, keepdim=True), a - site[:, None], observed, overlap), dim=-1)
        a = self.combine_norm(a + F.silu(self.combine(compare))) * mask[:, None]
        quality = self.quality(a)
        focus = (quality[..., 2:] - 1e4 * (1.0 - mask[:, None])).softmax(2)
        pool = (focus.transpose(-1, -2) @ a).flatten(-2)
        n = mask.sum(1, keepdim=True)
        x = torch.cat(
            (
                pool,
                a.sum(2) / n,
                (a - 1e4 * (1.0 - mask[:, None])).amax(2),
                (quality * mask[:, None]).sum(2) / n,
                p,
                p - p.mean(1, keepdim=True),
            ),
            dim=-1,
        )
        pred = self.out(self.drop(F.silu(self.pool_norm(self.pool(self.drop(x)))))).squeeze(-1)
        return pred, expected, quality[..., :2], observed


def objective(output, label, target, mask, weights):
    pred, expected, quality, observed = output
    near = ((2.0 - label) / 0.17).sigmoid()
    payoff = 0.75 * near + 0.25 * torch.exp(-0.5 * (label / 2.0) ** 2)
    ideal = payoff / payoff.sum(1, keepdim=True).clamp_min(1e-8)
    weight = 0.2 + 0.8 * payoff.amax(1)
    rank_loss = -(ideal * pred.log_softmax(1)).sum(1)
    # Optimize top-one utility as well as likelihood over suitable alternatives.
    risk = pred.logsumexp(1) - (pred + payoff.clamp_min(1e-6).log()).logsumexp(1)
    likelihood = F.binary_cross_entropy_with_logits(pred, near, reduction="none").mean(1)
    primary = (((0.76 * rank_loss + 0.24 * risk) * weight + 0.50 * likelihood) * weights).mean()
    contact = F.binary_cross_entropy_with_logits(expected, target, reduction="none")
    site_loss = (contact * mask).sum() / (mask.sum() * 6)
    shared = torch.minimum(target[:, None], observed).mean(-1)
    lost = (target[:, None] - observed).abs().mean(-1)
    actual = torch.stack((shared, lost), -1)
    local = F.binary_cross_entropy_with_logits(quality, actual, reduction="none")
    pose_loss = (local * mask[:, None]).sum() / (mask.sum() * 24 * 2)
    return primary + 0.80 * site_loss + 0.70 * pose_loss


@torch.inference_mode()
def validate(model, data, batch_size):
    model.eval()
    scores = []
    for j in range(0, len(data), batch_size):
        inputs, _, _ = batch(data[j : j + batch_size])
        scores.append(model(*inputs)[0].numpy())
    scores = np.concatenate(scores)
    labels = np.stack([e.label for e in data])
    redock = np.array([e.redock for e in data])
    best = labels[np.arange(len(data)), scores.argmax(1)]
    hit = best <= 2.0
    return dict(
        top1=int(hit.sum()),
        cross=int(hit[~redock].sum()),
        redock=int(hit[redock].sum()),
        below1=int((best <= 1.0).sum()),
        total=len(data),
    ), scores


def export(model, example, output):
    weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    np.savez_compressed(output, version=B.VERSION, schema=sounder.schema(), **weights)
    digest = sha256(output.read_bytes()).hexdigest()
    B.load.cache_clear()
    saved = B.load(str(output), digest)
    with torch.inference_mode():
        truth = model(*batch([example])[0])[0].numpy()[0]
    test = B.predict(saved, example.static, example.local, example.features)
    np.testing.assert_allclose(test, truth, atol=1.0e-5, rtol=1.0e-5)
    return digest


def train(args):
    begin = monotonic()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    groups, failed = roster(args.root, args.upto)
    args.output.mkdir(exist_ok=False, parents=True)
    job = partial(read, root=args.root, folder=args.inputs)
    with ThreadPoolExecutor(args.readers) as executor:
        learn, valid = (list(executor.map(job, groups[k])) for k in ("train", "valid"))
    model = Breakwater(learn, args.dim, args.width)
    params = sum(p.numel() for p in model.parameters())
    report = dict(
        version=B.VERSION,
        failed=failed,
        training=len(learn),
        validation=len(valid),
        parameters=params,
        schema=sounder.schema(),
        torch=torch.__version__,
        options={k: v for k, v in vars(args).items() if k not in ("root", "output", "inputs")},
        history=[],
    )
    print("Loaded", len(learn), len(valid), params, round(monotonic() - begin, 2), flush=True)
    counts = Counter(e.family for e in learn)
    w = np.array([max(1.0, counts[e.family] / 45.0) ** (-0.25) for e in learn], np.float32)
    w /= w.mean()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.025)
    steps = (len(learn) + args.batch - 1) // args.batch
    cycle = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, epochs=args.epochs, steps_per_epoch=steps, pct_start=0.18
    )
    best = None
    for i in range(1, args.epochs + 1):
        model.train()
        indices = rng.permutation(len(learn))
        losses = []
        for j in range(0, len(learn), args.batch):
            take = indices[j : j + args.batch]
            inputs, target, label = batch([learn[k] for k in take])
            loss = objective(model(*inputs), label, target, inputs[-1], torch.from_numpy(w[take]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            optimizer.step()
            cycle.step()
            losses.append(loss.item())
        stats, scores = validate(model, valid, args.batch)
        point = dict(epoch=i, loss=float(np.mean(losses)), **stats)
        report["history"].append(point)
        quality = (stats["top1"], stats["cross"], stats["below1"])
        if best is None or quality > best:
            best = quality
            report["best"] = point
            report["weight_sha256"] = export(model, valid[0], args.output / "best.npz")
            np.savez_compressed(
                args.output / "selection.npz",
                pair=[e.key for e in valid],
                scores=scores,
                label=np.stack([e.label for e in valid]),
            )
        (args.output / "study.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Epoch", round(monotonic() - begin, 2), point, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for folder in ("root", "inputs", "output"):
        p.add_argument(folder, type=Path)
    for name, value in dict(
        threads=1, readers=2, epochs=12, batch=48, dim=32, width=96, seed=1009, upto=12800
    ).items():
        p.add_argument("--" + name, type=int, default=value)
    p.add_argument("--lr", type=float, default=0.0016)
    train(p.parse_args())
