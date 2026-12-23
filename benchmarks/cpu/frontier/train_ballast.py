"""Train the atom-context selector using externally generated cross-docking poses."""

import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from docking.refine import ballast, binnacle


ROOT = Path("build/frontier")
HEADS = ("shortlist", "short_box")


def read_rows(limit, dataset=None, poses=9):
    blocked = set(json.loads((ROOT / "train-excluded.json").read_text()))
    blocked.update((ROOT / "aligndock/exclude.txt").read_text().splitlines())
    train, valid = [], []
    paths = (sorted(dataset.glob("*.npz")) if dataset is not None else
             sorted((ROOT / "quay").glob("*.npz")) + sorted((ROOT / "ballast-redocks").glob("*.npz")))
    paths.sort(key=lambda path: hashlib.sha256(path.stem.encode()).digest())
    for path in paths:
        if path.name.endswith(".tmp.npz"):
            continue
        assert all(key[:4] not in blocked for key in path.stem.split("__"))
        with np.load(path) as data:
            if "atom_environment" not in data:
                continue
            names = ("atom_environment", "edges", "short_box", "shortlist_rmsd", "family")
            row = {name: data[name] for name in names}
            if "shortlist" in data:
                row["shortlist"] = data["shortlist"]
        row["site_available"] = "shortlist" in row
        if len(row["shortlist_rmsd"]) != poses or not all(np.isfinite(row[name]).all()
                                                      for name in ("atom_environment", *HEADS, "shortlist_rmsd")
                                                      if name in row):
            continue
        row["family"] = str(row["family"]).split("-")[0]
        row["pair"] = path.stem
        partition = int(hashlib.sha256(("quay-family17" + row["family"]).encode()).hexdigest()[:8], 16) % 5
        (valid if partition == 0 else train).append(row)
        if limit and len(train) + len(valid) >= limit:
            break
    return train, valid


def normalization(rows):
    result = {}
    for key, prefix in (("atom_environment", "atom"), *((head, head) for head in HEADS)):
        eligible = [row for row in rows if key in row]
        width = eligible[0][key].shape[-1]
        total, square, count = np.zeros(width), np.zeros(width), 0
        for row in eligible:
            values = row[key].reshape(-1, width).astype(np.float64)
            total += values.sum(0)
            square += np.square(values).sum(0)
            count += len(values)
        mean = total / count
        result[prefix + "_mean"] = torch.tensor(mean, dtype=torch.float32)
        result[prefix + "_scale"] = torch.tensor(np.sqrt(np.maximum(.0025, square / count - mean ** 2)),
                                                  dtype=torch.float32)
    return result


def batches(rows, size, generator=None):
    # Similar ligand sizes limit padding and the cost of dense adjacency.
    order = sorted(range(len(rows)), key=lambda i: rows[i]["atom_environment"].shape[1])
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    if generator is not None:
        # Shuffle within coarse size buckets, then shuffle batches.
        buckets = [order[i:i + size * 16] for i in range(0, len(order), size * 16)]
        groups = []
        for bucket in buckets:
            shuffled = [bucket[i] for i in torch.randperm(len(bucket), generator=generator).tolist()]
            groups.extend(shuffled[i:i + size] for i in range(0, len(shuffled), size))
        groups = [groups[i] for i in torch.randperm(len(groups), generator=generator).tolist()]
    return groups


def collate(rows, stats, device):
    count = len(rows)
    atoms = max(row["atom_environment"].shape[1] for row in rows)
    poses = len(rows[0]["shortlist_rmsd"])
    features = torch.zeros(count, poses, atoms, len(stats["atom_mean"]))
    links = torch.zeros(count, atoms, atoms)
    mask = torch.zeros(count, atoms, dtype=torch.bool)
    for i, row in enumerate(rows):
        value = torch.from_numpy(row["atom_environment"].astype(np.float32))
        n = value.shape[1]
        features[i, :, :n] = ballast.normalize(value, stats["atom_mean"], stats["atom_scale"])
        links[i, :n, :n] = torch.from_numpy(binnacle.adjacency(row["edges"], n))
        mask[i, :n] = True
    site_available = torch.tensor([row["site_available"] for row in rows], dtype=torch.bool)
    site = torch.zeros(count, poses, len(stats["shortlist_mean"]))
    if site_available.any():
        available = torch.from_numpy(np.stack([row["shortlist"] for row in rows if row["site_available"]])).float()
        site[site_available] = ballast.normalize(available, stats["shortlist_mean"], stats["shortlist_scale"])
    box = ballast.normalize(torch.from_numpy(np.stack([row["short_box"] for row in rows])).float(),
                             stats["short_box_mean"], stats["short_box_scale"])
    rmsd = torch.from_numpy(np.stack([row["shortlist_rmsd"] for row in rows])).float()
    return tuple(value.to(device) for value in (features, links, mask, site, box, rmsd, site_available))


def loss_of(prediction, distance):
    near = (distance <= 2).float()
    score = ballast.ranking_score(prediction)
    target = torch.softmax(-distance / .85 + near, dim=1)
    ranking = -(target * F.log_softmax(score, dim=1)).sum(1)
    # Reward all valid alternatives instead of forcing the model to prefer the
    # single closest reference pose when multiple candidates recover it.
    positive = torch.logsumexp(score.masked_fill(near == 0, -1.e6), dim=1)
    ambiguous = torch.where(near.sum(1) > 0, torch.logsumexp(score, dim=1) - positive, 0.)
    binary = F.binary_cross_entropy_with_logits(prediction[..., 1], near, reduction="none",
                                               pos_weight=near.new_tensor(2.)).mean(1)
    regression = F.smooth_l1_loss(prediction[..., 2], torch.log1p(distance), reduction="none").mean(1)
    return .6 * ranking + .6 * ambiguous + .35 * binary + .2 * regression


def validate(model, rows, stats, device, size):
    model.eval()
    result = {head: [] for head in HEADS}
    distances = {head: [] for head in HEADS}
    with torch.inference_mode():
        for ids in batches(rows, size):
            x, links, mask, site, box, y, has_site = collate([rows[i] for i in ids], stats, device)
            output = model(x, links, mask, site, box)
            for head in HEADS:
                subset = has_site if head == "shortlist" else torch.ones_like(has_site)
                result[head].append(ballast.ranking_score(output[head])[subset].cpu())
                distances[head].append(y[subset].cpu())
    receipt = {}
    for head in HEADS:
        y = torch.cat(distances[head])
        rank_cost = torch.log1p(torch.arange(y.shape[1])).float()
        values = torch.cat(result[head])
        options = []
        for penalty in (0., .2, .4, .7, 1., 1.5):
            adjusted = values - penalty * rank_cost
            best, choice = adjusted.max(dim=1)
            for threshold in (0., .15, .3, .6, 1.):
                selected = torch.where(best - adjusted[:, 0] >= threshold, choice, 0)
                dist = y[torch.arange(len(y)), selected]
                options.append((int((dist <= 2).sum()), -float(dist.mean()), penalty, threshold))
        hits, mean, penalty, threshold = max(options)
        receipt[head] = dict(hits=hits, cases=len(y), baseline=int((y[:, 0] <= 2).sum()),
                             oracle=int((y.min(dim=1).values <= 2).sum()), mean_rmsd=-mean,
                             penalty=penalty, threshold=threshold)
    return receipt


def fit(train, valid, args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(17)
    generator = torch.Generator().manual_seed(17)
    device = torch.device(args.device)
    stats = normalization(train)
    model = ballast.AtomContextRanker(len(stats["atom_mean"]), len(stats["shortlist_mean"]),
                                      len(stats["short_box_mean"]), hidden=args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4.e-4, weight_decay=.003)
    family_count = Counter(row["family"] for row in train)
    weights = torch.tensor([1 / family_count[row["family"]] ** .5 for row in train], device=device)
    weights /= weights.mean()
    baseline = sum(row["shortlist_rmsd"][0] <= 2 for row in valid)
    oracle = sum(row["shortlist_rmsd"].min() <= 2 for row in valid)
    print("train", len(train), "validation", len(valid), "baseline", int(baseline),
          "oracle", int(oracle), "parameters", sum(p.numel() for p in model.parameters()), flush=True)
    best, best_epoch = -1, 0
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        total_loss = 0.
        for ids in batches(train, args.batch, generator):
            x, links, mask, site, box, y, has_site = collate([train[i] for i in ids], stats, device)
            output = model(x, links, mask, site, box)
            objective = (loss_of(output["short_box"], y) + has_site * loss_of(output["shortlist"], y)) / (1 + has_site)
            loss = (objective * weights[ids]).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total_loss += float(loss.detach()) * len(ids)
        val = validate(model, valid, stats, device, args.batch)
        hits = sum(val[head]["hits"] / val[head]["cases"] for head in HEADS)
        print("epoch", epoch, "loss", round(total_loss / len(train), 4), val,
              "seconds", round(time.monotonic() - start, 1), flush=True)
        if hits > best:
            best, best_epoch = hits, epoch
            target = ROOT / f"ballast{args.suffix}.pt"
            temporary = target.with_suffix(".tmp")
            torch.save(dict(weights={k: v.detach().cpu() for k, v in model.state_dict().items()},
                            hidden=args.hidden, penalties={h: val[h]["penalty"] for h in HEADS},
                            thresholds={h: val[h]["threshold"] for h in HEADS}, **stats), temporary)
            temporary.replace(target)
            receipt = dict(
                training=[row["pair"] for row in train], validation=[row["pair"] for row in valid],
                results=val, baseline=int(baseline), oracle=int(oracle), epoch=epoch)
            if args.dataset is not None and (args.dataset / "manifest.json").is_file():
                receipt.update(json.loads((args.dataset / "manifest.json").read_text()))
            target.with_suffix(".json").write_text(json.dumps(receipt, indent=2))
        if epoch - best_epoch >= args.patience:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--suffix", default="-expanded")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--poses", type=int, default=9)
    args = parser.parse_args()
    train, valid = read_rows(args.limit, args.dataset, args.poses)
    if len(train) < 50 or len(valid) < 20:
        raise ValueError("Insufficient disjoint cross-docking families")
    fit(train, valid, args)
