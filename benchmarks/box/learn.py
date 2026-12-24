"""Fit per-query pose selectors on independent search decoys, grouped by accession."""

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
from docking.refine import sounder
from .plan import split

WIDTH = 585


@dataclass
class Groups:
    features: np.ndarray
    label: np.ndarray
    counts: np.ndarray
    family: np.ndarray
    redock: np.ndarray
    keys: list

    def __post_init__(self):
        self.start = np.r_[0, self.counts.cumsum()[:-1]]
        self.index = np.repeat(np.arange(len(self.counts)), self.counts)

    def rates(self, predictions=None):
        if predictions is None:
            chosen = self.start
        else:
            if not np.isfinite(predictions).all() or len(predictions) != len(self.features):
                raise ValueError("Invalid candidate scores")
            best = np.maximum.reduceat(predictions, self.start)
            chosen = np.minimum.reduceat(
                np.where(predictions == best[self.index], np.arange(len(predictions)), len(predictions)),
                self.start,
            )
        hit = self.label[chosen] <= 2.0
        return dict(
            total=int(hit.sum()),
            count=len(hit),
            cross=int(hit[~self.redock].sum()),
            redock=int(hit[self.redock].sum()),
            sub_angstrom=int((self.label[chosen] <= 1.0).sum()),
        )


def load(row, *, root, width, limit, schema):
    path = root / "decoys" / row["split"] / (row["pair"] + ".npz")
    with np.load(path, allow_pickle=False) as data:
        if (
            str(data["schema"]) != schema
            or str(data["pair"]) != row["pair"]
            or str(data["family"]) != row["family"]
            or str(data["budget"]) != row["budget"]
            or bool(data["redock"]) != row["redock"]
        ):
            raise ValueError(f"Unexpected training metadata for {path}")
        values = data["features"][:limit].copy()
        y = data["label"][:limit].copy()
    if (
        values.shape != (len(y), width)
        or y.ndim != 1
        or not len(y)
        or not np.isfinite(values).all()
        or not np.isfinite(y).all()
        or y.min() < 0
    ):
        raise ValueError(f"Invalid pose descriptor in {path}")
    return values, y


def read(root, rows, *, limit=128, columns=None, workers=4):
    """Bound peak memory even on large validation archives."""
    cols = slice(None) if columns is None else np.asarray(columns)
    width = WIDTH if columns is None else len(columns)
    matrix = np.empty((len(rows) * limit, width), np.float32)
    labels = np.empty(len(matrix), np.float32)
    counts = []
    n = 0
    loader = partial(load, root=root, width=WIDTH, limit=limit, schema=sounder.schema())
    with ThreadPoolExecutor(workers) as pool:
        for offset in range(0, len(rows), 500):
            for x, y in pool.map(loader, rows[offset : offset + 500]):
                matrix[n : n + len(y)] = x[:, cols]
                labels[n : n + len(y)] = y
                counts.append(len(y))
                n += len(y)
    return Groups(
        matrix[:n],
        labels[:n],
        np.array(counts, dtype=np.int32),
        np.array([r["family"] for r in rows]),
        np.array([r["redock"] for r in rows]),
        [r["pair"] for r in rows],
    )


def roster(root, upto=None):
    rows = [json.loads(line) for line in (root / "roster.jsonl").read_text().splitlines()][:upto]
    excluded = set((root / "block.txt").read_text().upper().split())
    if not excluded or len(set(r["pair"] for r in rows)) != len(rows):
        raise ValueError("Missing exclusions or duplicate pair")
    failed = []
    groups = {"train": [], "valid": []}
    for row in rows:
        if row["split"] != split(row["family"]) or any(
            k[:4].upper() in excluded for k in row["pair"].split("__")
        ):
            raise ValueError("Blocked training structure or mixed validation groups")
        path = root / "decoys" / row["split"] / (row["pair"] + ".npz")
        if path.is_file():
            groups[row["split"]].append(row)
        else:
            failed.append(row["pair"])
    if len(failed) > 0.02 * len(rows) or any(len(r) == 0 for r in groups.values()):
        raise ValueError(f"Too few external groups, missing {len(failed)} of {len(rows)}")
    return groups, failed


def labels(groups, kind, balancing):
    y = groups.label
    if kind == "soft":
        target = 0.60 * (y <= 2.0) + 0.40 * np.exp(-0.5 * (y / 1.9) ** 2)
    elif kind == "rank":
        target = np.searchsorted([-6.0, -4.0, -3.0, -2.4, -2.0, -1.5, -1.0], -y, side="right")
    elif kind == "binary":
        target = (y <= 2.0).astype(np.float32)
    else:
        raise ValueError(kind)
    counts = Counter(groups.family)
    balance = np.array([max(1, counts[f] / 30) ** -balancing for f in groups.family])
    weights = balance[groups.index]
    if kind != "rank":
        # Keep the many similar solutions of an easy redock from dominating.
        mass = np.add.reduceat((y <= 2.0).astype(float), groups.start)
        weights *= np.where(
            y <= 2.0, np.clip(np.sqrt(36.0 / np.maximum(1.0, mass[groups.index])), 1.0, 4.0), 1.0
        )
    return target, (weights / weights.mean()).astype(np.float32)


def fit(args):
    import lightgbm as lgb

    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    groups, failed = roster(args.root, args.upto)
    columns = list(range(WIDTH))
    if args.omit_box:
        columns = columns[:24] + columns[58:]
    if args.core:
        columns = columns[:175]
    train, valid = (
        read(args.root, groups[key], limit=args.limit, columns=columns, workers=args.readers)
        for key in ("train", "valid")
    )
    reference = valid.rates()
    summary = dict(
        schema=sounder.schema(),
        roster=sha256((args.root / "roster.jsonl").read_bytes()).hexdigest(),
        version=lgb.__version__,
        failed=failed,
        valid=reference,
        training_pairs=len(train.keys),
        training_poses=len(train.label),
        columns=columns,
        validation_pairs=len(valid.keys),
        validation_poses=len(valid.label),
        validation_cross=int((~valid.redock).sum()),
        validation_redock=int(valid.redock.sum()),
        training_families=len(set(train.family)),
        validation_families=len(set(valid.family)),
        baseline_train=train.rates(),
        prefix=args.upto,
        limit=args.limit,
        balancing=args.balance,
        kind=args.kind,
    )
    print(
        "Loaded",
        round(monotonic() - start, 2),
        train.features.shape,
        valid.features.shape,
        reference,
        flush=True,
    )
    y, w = labels(train, args.kind, args.balance)
    settings = dict(
        objective={"rank": "lambdarank", "soft": "cross_entropy", "binary": "binary"}[args.kind],
        learning_rate=args.rate,
        num_leaves=args.leaves,
        num_threads=args.threads,
        min_data_in_leaf=args.minimum,
        lambda_l2=2.0,
        max_bin=args.bins,
        feature_fraction=0.70,
        bagging_fraction=0.84,
        bagging_freq=1,
        deterministic=True,
        force_col_wise=True,
        seed=args.seed,
        verbosity=-1,
        metric="None",
    )
    if args.kind == "rank":
        settings.update(lambdarank_truncation_level=6, label_gain=[0, 1, 2, 4, 7, 18, 22, 24])
    ds = lgb.Dataset(train.features, label=y, weight=w, group=train.counts, params=settings)
    ds.construct()
    print("Binned", round(monotonic() - start, 2), flush=True)
    summary["settings"] = settings
    summary["checkpoints"] = []
    best = None
    score = np.zeros(len(valid.label), dtype=np.float64)
    k = 0

    def check(env):
        nonlocal best, k
        steps = env.iteration + 1
        if steps % args.interval and steps != args.trees:
            return
        score[:] += env.model.predict(
            valid.features,
            start_iteration=k,
            num_iteration=steps - k,
            raw_score=True,
            num_threads=args.threads,
        )
        k = steps
        rates = valid.rates(score)
        entry = dict(trees=steps, **rates)
        summary["checkpoints"].append(entry)
        print("Validation", round(monotonic() - start, 2), entry, flush=True)
        selection = rates["total"], rates["cross"], rates["sub_angstrom"]
        if best is None or selection > best:
            best = selection
            summary["best"] = entry
            env.model.save_model(str(args.output / "best.txt"), num_iteration=steps)
            np.savez_compressed(
                args.output / "selection.npz",
                scores=score.astype(np.float32),
                label=valid.label,
                count=valid.counts,
                pair=valid.keys,
            )
        (args.output / "study.json").write_text(json.dumps(summary, indent=2) + "\n")

    model = lgb.train(settings, ds, num_boost_round=args.trees, callbacks=[check])
    model.save_model(str(args.output / "final.txt"))
    raw = lgb.Booster(model_file=str(args.output / "best.txt"))
    replay = raw.predict(valid.features, raw_score=True, num_threads=args.threads)
    if valid.rates(replay)["total"] != summary["best"]["total"]:
        raise ValueError("Checkpoint replay differs from the selected ranker")
    summary["weight_sha256"] = sha256((args.output / "best.txt").read_bytes()).hexdigest()
    (args.output / "study.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Selected", summary["best"], summary["weight_sha256"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--kind", choices=("rank", "soft", "binary"), default="rank")
    p.add_argument("--limit", type=int, default=128)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--readers", type=int, default=4)
    p.add_argument("--trees", type=int, default=260)
    p.add_argument("--interval", type=int, default=20)
    p.add_argument("--bins", type=int, default=95)
    p.add_argument("--leaves", type=int, default=47)
    p.add_argument("--minimum", type=int, default=160)
    p.add_argument("--rate", type=float, default=0.065)
    p.add_argument("--balance", type=float, default=0.33)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--upto", type=int)
    p.add_argument("--omit-box", action="store_true")
    p.add_argument("--core", action="store_true")
    fit(p.parse_args())
