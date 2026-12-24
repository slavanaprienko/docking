"""Train box-only graph networks with simultaneous pose and per-atom supervision on CPU."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from docking.refine import fulmar, gannet, sounder, osprey, tern
from .graph_data import read_all, moments, batches
from .learn import roster, WIDTH


class Network(nn.Module):
    def __init__(self, examples, atom_dim=40, pose_dim=80):
        super().__init__()
        for mode in ("atom", "pose"):
            mean, inverse = moments(examples, mode)
            self.register_buffer(mode + "_mean", torch.from_numpy(mean))
            self.register_buffer(mode + "_inverse", torch.from_numpy(inverse))
        self.local = nn.Linear(160, atom_dim)
        self.local_norm = nn.LayerNorm(atom_dim)
        self.message = nn.Linear(3 * atom_dim, atom_dim)
        self.atom_norm = nn.LayerNorm(atom_dim)
        self.quality = nn.Linear(atom_dim, 3)
        self.input = nn.Linear(WIDTH, pose_dim)
        self.input_norm = nn.LayerNorm(pose_dim)
        self.pool = nn.Linear(2 * pose_dim + 3 * atom_dim + 2, pose_dim)
        self.pool_norm = nn.LayerNorm(pose_dim)
        self.gate = nn.Linear(pose_dim, 1)
        self.compare = nn.Linear(3 * pose_dim, pose_dim)
        self.final_norm = nn.LayerNorm(pose_dim)
        self.out = nn.Linear(pose_dim, 1)
        self.dropout = nn.Dropout(0.13)

    def forward(self, atom, link, mask, features):
        # Batches are grouped by receptor-query pair. All contrasts are
        # computed within one such group. Padding is masked before pooling.
        atom = ((atom - self.atom_mean) * self.atom_inverse).clamp(-7, 7)
        pose = ((features - self.pose_mean) * self.pose_inverse).clamp(-7, 7)
        if self.training:
            # Explicitly simulate poorly centered search regions.
            pose[:, :, 24:58] *= torch.rand((len(pose), 1, 1)) > 0.22
            pose[:, :, :24] *= torch.rand((len(pose), 1, 1)) > 0.10
        a = F.silu(self.local_norm(self.local(atom))) * mask
        message = torch.cat([a, a - a.mean(1, keepdim=True), link[:, None] @ a], -1)
        a = self.atom_norm(a + F.silu(self.message(message))) * mask
        quality = self.quality(a)
        count = mask.sum(2)
        focus = (quality[..., 2:3] - 1.0e4 * (1.0 - mask)).softmax(2)
        pooled = torch.cat(
            [
                a.sum(2) / count,
                (a - 1.0e4 * (1.0 - mask)).amax(2),
                (focus * a).sum(2),
                (quality[..., :2] * mask).sum(2) / count,
            ],
            -1,
        )
        p = F.silu(self.input_norm(self.input(pose)))
        summary = torch.cat([p, p - p.mean(1, keepdim=True), pooled], -1)
        hidden = F.silu(self.pool_norm(self.pool(self.dropout(summary))))
        center = self.gate(hidden).softmax(1).transpose(1, 2) @ hidden
        comparison = torch.cat([hidden, hidden - center, hidden - hidden.mean(1, keepdim=True)], -1)
        hidden = self.final_norm(hidden + F.silu(self.compare(comparison)))
        return self.out(self.dropout(hidden)).squeeze(-1), quality[..., :2]


def loss(output, label, error, mask, aux):
    logits, quality = output[:2]
    near = torch.sigmoid((2.0 - label) / 0.16)
    target = 0.75 * near + 0.25 * torch.exp(-0.5 * (label / 2.0) ** 2)
    probability = target / target.sum(1, keepdim=True).clamp_min(1.0e-8)
    ranking = -(probability * logits.log_softmax(1)).sum(1)
    weight = 0.2 + 0.8 * target.amax(1)
    classification = F.binary_cross_entropy_with_logits(logits, near)
    atom = torch.stack([torch.sigmoid((1.5 - error) / 0.3), torch.sigmoid((3.0 - error) / 0.55)], -1)
    residual = F.binary_cross_entropy_with_logits(quality, atom, reduction="none")
    local = ((residual * mask).sum(2) / mask.sum(2)).mean()
    return (ranking * weight).mean() + 0.6 * classification + aux * local


@torch.inference_mode()
def evaluate(model, data, batch, poses):
    model.eval()
    pred = np.full((len(data), poses), -1.0e9, np.float32)
    y = np.full_like(pred, np.inf)
    directional_errors = []
    for ids, inputs, labels_and_errors in batches(data, poses, batch):
        labels = labels_and_errors[0]
        n = labels.shape[1]
        result = model(*map(torch.from_numpy, inputs))
        pred[ids, :n] = result[0].numpy()
        if len(result) > 2:
            field = result[2].numpy()
            target = labels_and_errors[2]
            residual = np.square(target - field).sum(-1)
            changed = np.sqrt(residual.sum(-1) / inputs[2].sum((2, 3)))
            directional_errors.append((labels[labels <= 3.5] - changed[labels <= 3.5]).ravel())
        y[ids, :n] = labels
    row = np.arange(len(data))
    selected = y[row, pred.argmax(1)]
    hit = selected <= 2.0
    cross = np.array([not item.redock for item in data])
    return dict(
        pairs=len(data),
        raw=int((y[:, 0] <= 2).sum()),
        top1=int(hit.sum()),
        cross=int(hit[cross].sum()),
        redock=int(hit[~cross].sum()),
        below1=int((selected <= 1.0).sum()),
        available=int((y.min(1) <= 2.0).sum()),
        **(
            dict(mean_raw_gain=float(np.concatenate(directional_errors).mean())) if directional_errors else {}
        ),
    ), pred


def export(model, out, example):
    runtime = (
        tern
        if example.displacement is not None
        else fulmar
        if not example.pose.shape[1]
        else (gannet if example.xyz is None else osprey)
    )
    values = {key: value.detach().cpu().numpy() for key, value in model.state_dict().items()}
    np.savez_compressed(out, **values, version=runtime.VERSION, schema=sounder.schema())
    digest = sha256(out.read_bytes()).hexdigest()
    runtime.load.cache_clear()
    weights = runtime.load(str(out), digest)
    ids, inputs, _ = next(batches([example], 24, 1))
    atom, _, _, pose, *coords = inputs
    with torch.inference_mode():
        result = model(*map(torch.from_numpy, inputs))
        expected = result[0].numpy()[0]
    actual = runtime.predict(weights, atom[0], example.edge, pose[0], *(x[0] for x in coords))
    if runtime is tern:
        moved = runtime.predict(weights, atom[0], example.edge, pose[0], coords[0][0], explain=True)[2]
        np.testing.assert_allclose(moved, result[2].numpy()[0], atol=1.0e-5, rtol=1.0e-5)
    if not np.allclose(actual, expected, rtol=1.0e-5, atol=1.0e-5):
        raise ValueError(f"Portable {runtime.VERSION} differs by {np.max(abs(actual - expected))}")
    return digest


def fit(args):
    start = monotonic()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    groups, failed = roster(args.root, args.upto)
    args.output.mkdir(exist_ok=False, parents=True)
    steering = args.model == "tern"
    spatial = args.model in ("osprey", "tern")
    contact = args.model == "fulmar"
    if args.pairs is not None and not contact:
        raise ValueError("Only Fulmar uses matched placements")
    if args.keep < 24:
        raise ValueError("Keep at least 24 poses")
    train, valid = [
        read_all(
            args.root,
            groups[k],
            args.keep,
            args.readers,
            positions=spatial,
            vectors=steering,
            atom_only=contact,
            pairs=args.pairs,
        )
        for k in ("train", "valid")
    ]
    report = dict(
        version=(tern if steering else fulmar if contact else osprey if spatial else gannet).VERSION,
        augmented=sum(e.augmented for e in train),
        schema=sounder.schema(),
        torch=torch.__version__,
        training_pairs=len(train),
        validation_pairs=len(valid),
        training_families=len(set(e.group for e in train)),
        validation_families=len(set(e.group for e in valid)),
        training_poses=sum(len(e.label) for e in train),
        failed=failed,
        options={k: v for k, v in vars(args).items() if k not in ("root", "output", "pairs")},
        history=[],
    )
    print("Loaded", len(train), len(valid), round(monotonic() - start, 2), flush=True)
    if contact:
        from .fulmar import Fulmar

        model = Fulmar(train, args.atom_dim, args.pose_dim)
    elif steering:
        from .tern import Tern, steering as motion_loss

        model = Tern(train, args.atom_dim, args.pose_dim)
    elif spatial:
        from .osprey import Osprey

        model = Osprey(train, args.atom_dim, args.pose_dim)
    else:
        model = Network(train, args.atom_dim, args.pose_dim)
    report["parameters"] = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    steps = (len(train) + args.batch - 1) // args.batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, epochs=args.epochs, steps_per_epoch=steps, pct_start=0.14
    )
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for _, inputs, targets in batches(train, args.poses, args.batch, rng=rng, variable=True):
            tensors = tuple(map(torch.from_numpy, inputs))
            result = model(*tensors)
            label, error = map(torch.from_numpy, targets[:2])
            objective = loss(result, label, error, tensors[2], args.aux)
            if steering:
                objective = objective + args.motion * motion_loss(
                    result[2], torch.from_numpy(targets[2]), label, tensors[2]
                )
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            losses.append(objective.item())
        stats, scores = evaluate(model, valid, args.batch, args.poses)
        point = dict(epoch=epoch, loss=float(np.mean(losses)), **stats)
        report["history"].append(point)
        strength = stats["top1"], stats["cross"], stats["below1"]
        if best is None or strength > best:
            best = strength
            report["best"] = point
            report["weight_sha256"] = export(model, args.output / "best.npz", valid[0])
            np.savez_compressed(
                args.output / "selection.npz",
                scores=scores,
                pair=[ex.key for ex in valid],
                label=np.stack([ex.label[: args.poses] for ex in valid]),
            )
        (args.output / "study.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Epoch", round(monotonic() - start, 2), point, flush=True)
    print("Selected", report["best"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pairs", type=Path)
    p.add_argument("--model", choices=("gannet", "osprey", "fulmar", "tern"), default="gannet")
    p.add_argument("--motion", type=float, default=3.0)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--readers", type=int, default=4)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--poses", type=int, default=24, choices=(9, 16, 24))
    p.add_argument("--keep", type=int, default=40)
    p.add_argument("--atom-dim", type=int, default=40)
    p.add_argument("--pose-dim", type=int, default=80)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--aux", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=3141)
    p.add_argument("--upto", type=int)
    fit(p.parse_args())
