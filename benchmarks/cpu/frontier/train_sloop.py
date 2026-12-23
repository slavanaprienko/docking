"""Distill the external Ballast and Spinnaker selectors into a compact atom student."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from docking.refine import ballast, rigging, sloop
from rigging_data import Packed
from sloop_teachers import generate, heldout_metrics, sha256
from train_ballast import loss_of
from train_flotilla import ROOT
from train_rigging import calibrate, inventory, metrics, save_checkpoint, select


def teacher_batch(data, logits, ids, poses):
    offsets = data.index["pose_offsets"][ids, None] + np.arange(poses)
    return torch.from_numpy(logits[offsets])


def distillation_loss(prediction, teacher, temperature):
    student = ballast.ranking_score(prediction) / temperature
    target = F.softmax(teacher / temperature, dim=1)
    return F.kl_div(F.log_softmax(student, dim=1), target, reduction="none").sum(1) * temperature**2


def validate(model, data, logits, selected, args):
    rows = defaultdict(list)
    model.eval()
    with torch.inference_mode():
        for ids in data.batches(data.valid, args.batch_atoms, args.max_batch):
            x, links, mask, box, marker, y, present = data.collate(ids)
            context = rigging.normalize_context(box, marker, present, data.stats)
            scores = ballast.ranking_score(model(x, links, mask, context)).numpy()
            teacher = teacher_batch(data, logits, ids, y.shape[1]).numpy()
            sources = data.index["source"][ids]
            for source in set(sources):
                mask = sources == source
                mode = "box" if source == "ballast-redocks" else "site"
                rows[(mode, str(source), y.shape[1])].append((scores[mask], y.numpy()[mask], teacher[mask], selected[ids[mask]]))
    tables = {key: tuple(np.concatenate([entry[j] for entry in batches]) for j in range(4))
              for key, batches in rows.items()}
    rules, by_pose_count = {}, {}
    for mode in ("site", "box"):
        actual = {key: values[:2] for key, values in tables.items() if key[0] == mode}
        if not actual:
            raise ValueError(f"No held-out real {mode} shortlists to calibrate")
        rules[mode] = calibrate(actual.values())
        by_pose_count[mode] = {str(poses): calibrate([table for key, table in actual.items() if key[2] == poses])
                               for poses in {key[2] for key in actual}}
    results = {}
    for (mode, source, poses), (scores, y, teacher, teacher_selected) in sorted(tables.items()):
        rule = by_pose_count[mode].get(str(poses), rules[mode])
        report = metrics((scores, y), rule)
        student_selected = select(scores, rule["penalty"], rule["threshold"])
        actual = y[np.arange(len(y)), teacher_selected]
        predicted = y[np.arange(len(y)), student_selected]
        report.update(teacher=int((actual <= 2.).sum()), teacher_raw=int((y[np.arange(len(y)), teacher.argmax(1)] <= 2.).sum()),
                      teacher_mean_rmsd=float(actual.mean()), agreement=int((student_selected == teacher_selected).sum()),
                      gained=int(((actual > 2.) & (predicted <= 2.)).sum()), lost=int(((actual <= 2.) & (predicted > 2.)).sum()), **rule)
        results[f"{mode}/{source}/{poses}"] = report
    criterion = (float(np.mean([value["hits"] / value["cases"] for value in results.values()])),
                 -float(np.mean([value["mean_rmsd"] for value in results.values()])))
    return results, rules, by_pose_count, criterion


def fit(data, logits, selected, teacher_config, args):
    torch.manual_seed(17)
    families = data.index["family"]
    if not len(data.train) or not len(data.valid) or set(families[data.train]) & set(families[data.valid]):
        raise ValueError("Sloop requires disjoint training and held-out families")
    model = sloop.CompactRanker(args.hidden, args.heads)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.003)
    source_counts = Counter(data.index["source"][data.train])
    family_counts = Counter(families[data.train])
    weights = np.ones(len(families), dtype=np.float32)
    for i in data.train:
        weights[i] = 1. / np.sqrt(family_counts[families[i]] * source_counts[data.index["source"][i]])
    weights /= weights[data.train].mean()
    weights = torch.from_numpy(weights)
    teacher_sha256 = sha256(args.teacher_cache)
    best, start_epoch = (-1., -np.inf), 1
    if args.resume is not None:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (state.get("kind") != "sloop" or state["hidden"] != args.hidden or state["heads"] != args.heads
                or state["teacher_sha256"] != teacher_sha256 or state["archive_sha256"] != teacher_config["archive_sha256"]):
            raise ValueError("Resume checkpoint has different student architecture or teacher inventory")
        if "optimizer" not in state:
            raise ValueError("Resume from a Sloop epoch checkpoint that includes optimizer state")
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        best, start_epoch = tuple(state["best"]), state["epoch"] + 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    inventory_path = args.output.with_name(args.output.stem + "-inventory.json")
    sources = inventory(data)
    sources.update(teachers=teacher_config, teacher_sha256=teacher_sha256)
    inventory_path.write_text(json.dumps(sources, indent=2))
    inventory_hash = sha256(inventory_path)
    parameters = sum(p.numel() for p in model.parameters())
    print("train", len(data.train), dict(source_counts), "validation", len(data.valid),
          "parameters", parameters, "teacher held-out", heldout_metrics(data, logits, selected), flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        start = time.monotonic()
        model.train()
        generator = np.random.default_rng(17 + epoch)
        batches = data.batches(data.train, args.batch_atoms, args.max_batch, generator)
        total_loss, supervised_total, teacher_total, count = 0., 0., 0., 0
        for step, ids in enumerate(batches, 1):
            x, links, mask, box, marker, y, present = data.collate(ids)
            context = rigging.normalize_context(box, marker, present, data.stats)
            prediction = model(x, links, mask, context)
            teacher = teacher_batch(data, logits, ids, y.shape[1])
            supervised = loss_of(prediction, y)
            distilled = distillation_loss(prediction, teacher, args.temperature)
            loss = (((1. - args.teacher_weight) * supervised + args.teacher_weight * distilled) * weights[ids]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total_loss += float(loss.detach()) * len(ids)
            supervised_total += float(supervised.detach().sum())
            teacher_total += float(distilled.detach().sum())
            count += len(ids)
            if step % 200 == 0:
                print("epoch", epoch, "batches", step, "of", len(batches), "loss", round(total_loss / count, 4),
                      "teacher KL", round(teacher_total / count, 4), "seconds", round(time.monotonic() - start, 1), flush=True)
        results, rules, by_pose_count, criterion = validate(model, data, logits, selected, args)
        improved = criterion > best
        if improved:
            best = criterion
        report = dict(epoch=epoch, parameters=parameters, loss=total_loss / count,
                      teacher_kl=teacher_total / count, supervised_loss=supervised_total / count,
                      results=results, rules=rules, by_pose_count=by_pose_count, criterion=criterion, best=best,
                      inventory=inventory_path.name, inventory_sha256=inventory_hash,
                      archive_sha256=teacher_config["archive_sha256"], teacher_sha256=teacher_sha256,
                      teacher_weight=args.teacher_weight, temperature=args.temperature, seconds=time.monotonic() - start)
        state = dict(kind="sloop", version=1, box_width=rigging.BOX_WIDTH, hidden=args.hidden, heads=args.heads,
                     weights=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch, best=best,
                     archive_sha256=report["archive_sha256"], teacher_sha256=teacher_sha256, inventory_sha256=inventory_hash,
                     penalties={mode: rule["penalty"] for mode, rule in rules.items()},
                     thresholds={mode: rule["threshold"] for mode, rule in rules.items()},
                     by_pose_count=by_pose_count, **data.stats)
        checkpoint = args.output.with_name(f"{args.output.stem}-epoch{epoch:03d}.pt")
        save_checkpoint(checkpoint, state)
        checkpoint.with_suffix(".json").write_text(json.dumps(report, indent=2))
        if improved:
            # Keep the deployed student compact. Epoch checkpoints retain the
            # optimizer for uninterrupted resumption of training.
            save_checkpoint(args.output, {key: value for key, value in state.items() if key != "optimizer"})
            report["inference_checkpoint_bytes"] = args.output.stat().st_size
            args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
        print("epoch", epoch, "loss", round(report["loss"], 4), "teacher KL", round(report["teacher_kl"], 4),
              "best", best, "held-out", results, "seconds", round(report["seconds"], 1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache", type=Path, help="Existing Rigging packed corpus")
    parser.add_argument("--teacher-cache", type=Path)
    parser.add_argument("--ballast", type=Path, action="append", required=True)
    parser.add_argument("--spinnaker", type=Path, required=True)
    parser.add_argument("--teacher-only", action="store_true")
    parser.add_argument("--teacher-workers", type=int, default=8)
    parser.add_argument("--teacher-batch-atoms", type=int, default=24000)
    parser.add_argument("--teacher-max-batch", type=int, default=128)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hidden", type=int, choices=(16, 24, 32), default=24)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--batch-atoms", type=int, default=32000)
    parser.add_argument("--max-batch", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=4.e-4)
    parser.add_argument("--teacher-weight", type=float, default=.7)
    parser.add_argument("--temperature", type=float, default=1.)
    args = parser.parse_args()
    if len(args.ballast) != 2 or len({path.resolve() for path in args.ballast}) != 2:
        parser.error("Supply the two distinct final-nine Ballast ensemble checkpoints")
    if (not 1 <= args.threads <= 256 or not 1 <= args.teacher_workers <= 256 or args.epochs <= 0
            or args.heads < 2 or args.hidden % args.heads or min(args.batch_atoms, args.max_batch,
                                                                 args.teacher_batch_atoms, args.teacher_max_batch) <= 0
            or not 0 < args.teacher_weight < 1 or not 0 < args.temperature or not 0 < args.learning_rate
            or not np.isfinite([args.temperature, args.learning_rate]).all()):
        parser.error("Invalid Sloop training options")
    args.cache = args.cache or args.root / "rigging-data"
    args.teacher_cache = args.teacher_cache or args.root / "sloop-teachers.npz"
    args.output = args.output or args.root / "sloop.pt"
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(min(2, args.threads))
    data = Packed(args.cache)
    logits, selected, config = generate(data, args.root, args.teacher_cache, tuple(args.ballast), args.spinnaker,
                                         workers=args.teacher_workers, atom_budget=args.teacher_batch_atoms,
                                         max_batch=args.teacher_max_batch)
    if not args.teacher_only:
        fit(data, logits, selected, config, args)


if __name__ == "__main__":
    main()
