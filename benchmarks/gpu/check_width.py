"""Evaluate larger Contest ensembles without changing the original candidate sets."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from .check_panel import HERE, read, difference

METHODS = ("base", "wide", "slow", "all")
SEEDS = (41, 113, 997)


def history(base, root, *, raw=False, spatial=None):
    results = [
        [json.loads((folder / f"validation-{seed}.json").read_text()) for seed in SEEDS]
        for folder in (
            base,
            spatial or root / "wide/checkpoints",
            root / "slow/checkpoints",
        )
    ]
    if spatial is not None:
        for seed, run in zip(SEEDS, results[1]):
            cross = [v for k, v in run.items() if k.startswith("cross-")]
            logits = np.asarray([v["scores"] for v in cross])
            rms = np.asarray([v["rms"] for v in cross])
            hits = (rms[np.arange(len(cross)), logits.argmax(1)] < 2).sum()
            print(
                seed,
                "cross hits",
                hits,
                "median within-case logit SD",
                np.median(logits.std(1)),
            )
    for k, v in results[0][0].items():
        if any(
            seed[k]["rms"] != v["rms"] or seed[k]["protein"] != v["protein"]
            for run in results
            for seed in run
        ):
            raise ValueError(k)
        scores = [
            np.mean([seed[k]["scores"] for seed in run], axis=0) for run in results
        ]
        if np.shape(scores) != (3, 24) or not np.isfinite(scores).all():
            raise ValueError(k)
        if spatial is None:
            scores.append(np.mean(scores, axis=0))
        yield (
            k,
            np.asarray(v["rms"]) < 2,
            scores if raw else [np.argsort(-a, kind="stable") for a in scores],
        )


def extension(root, poses, features, *, spatial=None):
    import torch
    import lightgbm as lgb
    from fixed_dock.gpu.portfolio import merge
    from fixed_dock.gpu.ranking import Ranker
    from fixed_dock.gpu.contrast import blend, describe

    torch.set_num_threads(2)
    weights = HERE.parent / "weights"
    tree = lgb.Booster(model_file=str(weights / "contrast.txt"))
    models = [
        Ranker(path)
        for path in (
            weights / "contest",
            spatial or root / "wide/checkpoints",
            root / "slow/checkpoints",
        )
    ]
    for k, r in read(HERE / "partial.csv", "case").items():
        if not r["flags"]:
            yield (
                k,
                np.array([], bool),
                [[] for _ in range(4 if spatial is None else 3)],
            )
            continue
        with (
            np.load(poses / (k + ".npz")) as z,
            np.load(features / (k + ".npz")) as row,
        ):
            data = dict(row)
            logits = [model.scores(data, prior=0) for model in models]
            if spatial is None:
                logits.append(np.mean(logits, axis=0))
            trees = tree.predict(describe(data), num_threads=1)
            contacts = z["scores"] - blend(trees, logits[0])
            orders = [
                merge(
                    z["x"],
                    *np.arange(27).reshape(3, 9),
                    logits=blend(trees, a) + contacts,
                )
                for a in logits
            ]
            np.testing.assert_array_equal(orders[0], z["ix"])
            yield k, np.array([c == "1" for c in r["flags"]]), orders


def save(panel, source, methods=METHODS, prefix="width"):
    table = []
    for k, labels, orders in source:
        table.append([k, *[int(labels[ix[:n]].any()) for ix in orders for n in (1, 9)]])
    with (HERE / f"{prefix}_{panel}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", *[m + n for m in methods for n in ("1", "9")]])
        writer.writerows(table)


def check(methods=METHODS, prefix="width"):
    for panel in ("history", "extension"):
        historical = panel == "history"
        data = read(HERE / f"{prefix}_{panel}.csv", "case")
        ref = read(
            HERE / ("contrast_history.csv" if historical else "contrast_replay.csv"),
            "case",
        )
        roster = ref if historical else read(HERE / "extension_paired.csv", "case")
        if data.keys() != roster.keys():
            raise ValueError("Unexpected cases")
        if prefix.startswith("spatial"):
            original = read(HERE / f"width_{panel}.csv", "case")
            for k, r in data.items():
                if any(r["slow" + n] != original[k]["slow" + n] for n in ("1", "9")):
                    raise ValueError(f"Width-512 comparison changed for {k}")
        for k, r in data.items():
            for method in methods:
                if not 0 <= int(r[method + "1"]) <= int(r[method + "9"]) <= 1:
                    raise ValueError(k)
            for n in ("1", "9"):
                if r["base" + n] != ref[k][("network" if historical else "mix") + n]:
                    raise ValueError(k)
        for task in ("cross", "self"):
            ids = [k for k in roster if k.startswith(task + "-")]
            groups = [ref[k]["accession" if historical else "cluster"] for k in ids]
            print(panel, task, len(ids))
            for n in ("1", "9"):
                h = {m: np.array([int(data[k][m + n]) for k in ids]) for m in methods}
                print(n, {k: int(x.sum()) for k, x in h.items()})
                for m in methods[1:]:
                    x, y = h[m], h["base"]
                    print(m, sum(x > y), sum(x < y), difference(x, y, groups))
                if "spatial" in h:
                    x, y = h["spatial"], h["slow"]
                    print(
                        "spatial vs slow",
                        sum(x > y),
                        sum(x < y),
                        difference(x, y, groups),
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", type=Path, nargs=2)
    p.add_argument("--extension", type=Path, nargs=3)
    p.add_argument(
        "--spatial",
        choices=("primary", "low"),
        help="Compare spatial checkpoints with original and slow wide models",
    )
    p.add_argument(
        "--checkpoints", type=Path, help="Spatial model directory for regeneration"
    )
    args = p.parse_args()
    if bool(args.spatial) != bool(args.checkpoints) and (
        args.history or args.extension
    ):
        p.error("Spatial regeneration requires --spatial and --checkpoints together")
    config = (
        (
            ("base", "spatial", "slow"),
            "spatial" if args.spatial == "primary" else "spatial_low",
        )
        if args.spatial
        else (METHODS, "width")
    )
    if args.history:
        save("history", history(*args.history, spatial=args.checkpoints), *config)
    if args.extension:
        save("extension", extension(*args.extension, spatial=args.checkpoints), *config)
    check(*config)
