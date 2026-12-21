"""Locate lone hits in individual score components before diversity selection."""

import argparse
import csv
from pathlib import Path
import numpy as np
from .check_panel import HERE, read

NAMES = ("network", "single", "ranked", "tree", "contacts", "mixed")


def export(root, poses, features):
    import torch
    import lightgbm as lgb
    from fixed_dock.gpu.ranking import Ranker
    from fixed_dock.gpu.contrast import describe, blend

    torch.set_num_threads(2)
    weights = HERE.parent / "weights"
    models = [
        Ranker(f)
        for f in (
            weights / "contest",
            root / "single/checkpoints",
            root / "ranked/checkpoints",
        )
    ]
    tree = lgb.Booster(model_file=str(weights / "contrast.txt"))
    rows = []
    for k, r in read(HERE / "partial.csv", "case").items():
        if r["flags"].count("1") != 1:
            continue
        with np.load(poses / (k + ".npz")) as z, np.load(features / (k + ".npz")) as f:
            data = dict(f)
            logits = [m.scores(data, prior=0) for m in models]
            trees = tree.predict(describe(data), num_threads=1)
            contacts = z["scores"] - blend(trees, logits[0])
            scores = np.stack([*logits, trees, contacts, z["scores"]])
        if scores.shape != (len(NAMES), 27) or not np.isfinite(scores).all():
            raise ValueError(k)
        idx = r["flags"].index("1")
        ranks = (
            1 + np.argsort(np.argsort(-scores, axis=1, kind="stable"), axis=1)[:, idx]
        )
        rows.append([k, *ranks])
    with (HERE / "single_components.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", *NAMES])
        writer.writerows(rows)


def check():
    rows = read(HERE / "single_components.csv", "case")
    ref = read(HERE / "partial.csv", "case")
    if rows.keys() != {k for k, r in ref.items() if r["flags"].count("1") == 1}:
        raise ValueError("Case mismatch")
    for task in ("cross", "self"):
        keys = [k for k in rows if k.startswith(task + "-")]
        print(task, len(keys))
        for name in NAMES:
            x = np.array([int(rows[k][name]) for k in keys])
            if (x < 1).any() or (x > 27).any():
                raise ValueError(name)
            print(
                name,
                "first",
                sum(x == 1),
                "nine",
                sum(x <= 9),
                "median rank",
                np.median(x),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", nargs=3, type=Path)
    args = p.parse_args()
    if args.export:
        export(*args.export)
    check()
