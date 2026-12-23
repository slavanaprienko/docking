"""Train a joint 9/24-pose atom prototype ranker on all external shortlists."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from docking.refine import ballast, rigging
from rigging_data import Packed, pack
from train_ballast import loss_of
from train_flotilla import ROOT


def predict_batches(model, data, args):
    rows = defaultdict(list)
    model.eval()
    with torch.inference_mode():
        for ids in data.batches(data.valid, args.batch_atoms, args.max_batch):
            x, links, mask, box, marker, y, present = data.collate(ids)
            summary = model.encode_atoms(x, links, mask)
            box_context = rigging.normalize_context(box, marker, torch.zeros_like(present), data.stats)
            box_scores = ballast.ranking_score(model.score_context(summary, box_context)).numpy()
            free_context = rigging.normalize_context(box, marker, present, data.stats, torch.zeros_like(present))
            free_scores = ballast.ranking_score(model.score_context(summary, free_context)).numpy()
            sites = present.numpy()
            if sites.any():
                site_context = rigging.normalize_context(box[present], marker[present], present[present], data.stats)
                site_scores = ballast.ranking_score(model.score_context(summary[present], site_context)).numpy()
            sources = data.index["source"][ids]
            for source in set(sources):
                select = sources == source
                kind = "simulated_box" if source != "ballast-redocks" else "box"
                rows[(kind, source, y.shape[1])].append((box_scores[select], y.numpy()[select]))
                if source != "ballast-redocks":
                    rows[("site", source, y.shape[1])].append((site_scores[select[sites]], y.numpy()[select]))
                rows[("metadata_free", source, y.shape[1])].append((free_scores[select], y.numpy()[select]))
    return {key: (np.concatenate([v[0] for v in batches]), np.concatenate([v[1] for v in batches]))
            for key, batches in rows.items()}


def select(scores, penalty, threshold):
    adjusted = scores - penalty * np.log1p(np.arange(scores.shape[1]))
    selected = adjusted.argmax(1)
    return np.where(adjusted[np.arange(len(adjusted)), selected] - adjusted[:, 0] >= threshold, selected, 0)


def metrics(table, rule):
    scores, y = table
    indices = np.arange(len(y))
    chosen = select(scores, rule["penalty"], rule["threshold"])
    distance = y[indices, chosen]
    return dict(cases=len(y), baseline=int((y[:, 0] <= 2.).sum()),
                raw=int((y[indices, scores.argmax(1)] <= 2.).sum()),
                hits=int((distance <= 2.).sum()), oracle=int((y.min(1) <= 2.).sum()),
                changed=int((chosen != 0).sum()), mean_rmsd=float(distance.mean()))


def calibrate(tables):
    if not tables:
        raise ValueError("No held-out groups to calibrate this context")
    trials = []
    for penalty in (0., .2, .4, .7, 1., 1.5):
        for threshold in (0., .15, .3, .6, 1.):
            rule = dict(penalty=penalty, threshold=threshold)
            results = [metrics(table, rule) for table in tables]
            hits = sum(result["hits"] for result in results)
            distance = sum(result["mean_rmsd"] * result["cases"] for result in results)
            changed = sum(result["changed"] for result in results)
            trials.append((hits, -distance, -changed, rule))
    return max(trials, key=lambda row: row[:3])[3]


def validate(model, data, args):
    rows = predict_batches(model, data, args)
    rules, by_pose_count = {}, {}
    for mode in ("site", "box"):
        actual = {key: value for key, value in rows.items() if key[0] == mode}
        if not actual:
            raise ValueError(f"No held-out real {mode} shortlists for calibration")
        rules[mode] = calibrate(actual.values())
        by_pose_count[mode] = {str(poses): calibrate([table for key, table in actual.items() if key[2] == poses])
                               for poses in {key[2] for key in actual}}
    results = {}
    for (mode, source, poses), value in sorted(rows.items()):
        if mode == "metadata_free":
            rule = dict(penalty=0., threshold=0.)
        else:
            head = "box" if mode == "simulated_box" else mode
            rule = by_pose_count[head].get(str(poses), rules[head])
        results[f"{mode}/{source}/{poses}"] = dict(**metrics(value, rule), **rule)
    # Actual source rates are given equal weight, rather than counting related
    # Quay and Spinnaker lists twice as strongly as independent redocks.
    actual = [result for name, result in results.items() if name.startswith(("site/", "box/"))]
    criterion = (float(np.mean([result["hits"] / result["cases"] for result in actual])),
                 -float(np.mean([result["mean_rmsd"] for result in actual])))
    return results, rules, by_pose_count, criterion


def inventory(data):
    def rows(ids):
        return [(str(data.index["source"][i]), str(data.index["key"][i]), str(data.index["family"][i])) for i in ids]
    return dict(training=rows(data.train), validation=rows(data.valid), preparation=data.manifest,
                family_split="quay-family17")


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def fit(data, args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(min(2, args.threads))
    torch.manual_seed(17)
    if not len(data.train) or not len(data.valid):
        raise ValueError("Both training and held-out families are required")
    families = data.index["family"]
    if set(families[data.train]) & set(families[data.valid]):
        raise ValueError("Training and held-out families overlap")
    model = rigging.AtomPrototypeRanker(args.hidden, args.heads)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.003)
    source_counts = Counter(data.index["source"][data.train])
    family_counts = Counter(families[data.train])
    weights = np.ones(len(families), dtype=np.float32)
    for i in data.train:
        weights[i] = 1. / np.sqrt(family_counts[families[i]] * source_counts[data.index["source"][i]])
    weights /= weights[data.train].mean()
    weights = torch.from_numpy(weights)
    best, start_epoch = (-1., -np.inf), 1
    if args.resume is not None:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (state["hidden"] != args.hidden or state["heads"] != args.heads
                or state["archive_sha256"] != data.manifest["inputs"]["archive_sha256"]):
            raise ValueError("Resume checkpoint has a different architecture or training inventory")
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        best, start_epoch = tuple(state["best"]), state["epoch"] + 1
    sources = inventory(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    inventory_path = args.output.with_name(args.output.stem + "-inventory.json")
    inventory_path.write_text(json.dumps(sources, indent=2))
    inventory_hash = hashlib.sha256(inventory_path.read_bytes()).hexdigest()
    print("train", len(data.train), dict(source_counts), "validation", len(data.valid),
          "parameters", sum(p.numel() for p in model.parameters()), flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        start = time.monotonic()
        model.train()
        generator = np.random.default_rng(17 + epoch)
        batches = data.batches(data.train, args.batch_atoms, args.max_batch, generator)
        total_loss, count = 0., 0
        for step, ids in enumerate(batches, 1):
            x, links, mask, box, marker, y, present = data.collate(ids)
            available = present & torch.from_numpy(generator.random(len(ids)) >= args.marker_dropout)
            metadata = torch.from_numpy(generator.random(len(ids)) >= args.metadata_dropout)
            context = rigging.normalize_context(box, marker, available, data.stats, metadata)
            prediction = model(x, links, mask, context)
            # Independent redocks carry the full box loss. Withholding the
            # marker on site-guided lists provides a smaller auxiliary loss.
            multiplier = torch.where(present & ~available, args.simulated_box_weight, 1.)
            loss = (loss_of(prediction, y) * weights[ids] * multiplier).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total_loss += float(loss.detach()) * len(ids)
            count += len(ids)
            if step % 200 == 0:
                print("epoch", epoch, "batches", step, "of", len(batches), "loss", round(total_loss / count, 4),
                      "seconds", round(time.monotonic() - start, 1), flush=True)
        results, rules, by_pose_count, criterion = validate(model, data, args)
        improved = criterion > best
        if improved:
            best = criterion
        report = dict(epoch=epoch, loss=total_loss / count, results=results, rules=rules,
                      by_pose_count=by_pose_count, criterion=criterion, best=best, inventory_sha256=inventory_hash,
                      inventory=inventory_path.name, archive_sha256=data.manifest["inputs"]["archive_sha256"],
                      seconds=time.monotonic() - start, marker_dropout=args.marker_dropout,
                      simulated_box_weight=args.simulated_box_weight, metadata_dropout=args.metadata_dropout)
        state = dict(version=1, box_width=rigging.BOX_WIDTH, hidden=args.hidden, heads=args.heads,
                     weights=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                     best=best, archive_sha256=report["archive_sha256"], inventory_sha256=inventory_hash,
                     penalties={mode: rule["penalty"] for mode, rule in rules.items()},
                     thresholds={mode: rule["threshold"] for mode, rule in rules.items()},
                     by_pose_count=by_pose_count, **data.stats)
        checkpoint = args.output.with_name(f"{args.output.stem}-epoch{epoch:03d}.pt")
        save_checkpoint(checkpoint, state)
        checkpoint.with_suffix(".json").write_text(json.dumps(report, indent=2))
        if improved:
            temporary = args.output.with_suffix(".tmp")
            shutil.copyfile(checkpoint, temporary)
            temporary.replace(args.output)
            args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
        print("epoch", epoch, "loss", round(report["loss"], 4), "best", best,
              "held-out", results, "seconds", round(report["seconds"], 1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hidden", type=int, choices=(64, 96), default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--batch-atoms", type=int, default=24000)
    parser.add_argument("--max-batch", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=4.e-4)
    parser.add_argument("--marker-dropout", type=float, default=.35)
    parser.add_argument("--metadata-dropout", type=float, default=.2)
    parser.add_argument("--simulated-box-weight", type=float, default=.5)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if (not 1 <= args.workers <= 256 or not 1 <= args.threads <= 256 or args.epochs <= 0
            or args.heads < 2 or args.hidden % args.heads or args.batch_atoms <= 0 or args.max_batch <= 0
            or not 0 <= args.marker_dropout <= 1 or not 0 <= args.metadata_dropout <= 1
            or not 0 < args.simulated_box_weight <= 1
            or args.learning_rate <= 0 or args.limit < 0):
        parser.error("Invalid Rigging training options")
    args.cache = args.cache or args.root / "rigging-data"
    args.output = args.output or args.root / "rigging.pt"
    pack(args.root, args.cache, args.workers, args.limit)
    if not args.prepare_only:
        fit(Packed(args.cache), args)


if __name__ == "__main__":
    main()
