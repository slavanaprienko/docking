"""Evaluate larger Contest ensembles without changing the original candidate sets."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from .check_panel import HERE, read, difference

METHODS = ("base", "wide", "slow", "all")
SEEDS = (41, 113, 997)


def folders(base, root, spatial, extra):
    if extra:
        models = ("small", "large") if extra is True else extra
        return base, *(root / name / "checkpoints" for name in models)
    return base, spatial or root / "wide/checkpoints", root / "slow/checkpoints"


def history(base, root, *, raw=False, spatial=None, extra=False):
    results = [
        [json.loads((folder / f"validation-{seed}.json").read_text()) for seed in SEEDS]
        for folder in folders(base, root, spatial, extra)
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
        if spatial is None and not extra:
            scores.append(np.mean(scores, axis=0))
        yield (
            k,
            np.asarray(v["rms"]) < 2,
            scores if raw else [np.argsort(-a, kind="stable") for a in scores],
        )


def extension(root, poses, features, *, spatial=None, extra=False):
    import torch
    import lightgbm as lgb
    from fixed_dock.gpu.portfolio import merge
    from fixed_dock.gpu.ranking import Ranker
    from fixed_dock.gpu.contrast import blend, describe

    torch.set_num_threads(2)
    weights = HERE.parent / "weights"
    tree = lgb.Booster(model_file=str(weights / "contrast.txt"))
    models = [
        Ranker(path) for path in folders(weights / "contest", root, spatial, extra)
    ]
    for k, r in read(HERE / "partial.csv", "case").items():
        if not r["flags"]:
            yield (
                k,
                np.array([], bool),
                [[] for _ in range(4 if spatial is None and not extra else 3)],
            )
            continue
        with (
            np.load(poses / (k + ".npz")) as z,
            np.load(features / (k + ".npz")) as row,
        ):
            data = dict(row)
            logits = [model.scores(data, prior=0) for model in models]
            if spatial is None and not extra:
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
            if prefix == "single":
                control = read(HERE / f"extra_{panel}.csv", "case")
                if control.keys() != data.keys() or any(
                    control[k]["base" + n] != data[k]["base" + n]
                    for k in ids
                    for n in ("1", "9")
                ):
                    raise ValueError("Unmatched uniform control")
            if historical and prefix in ("extra", "single"):
                metrics = read(HERE / "width_metrics.csv", "case")
                for lo, hi in ((0, 0), (1, 1), (2, 4), (5, 24)):
                    part = [k for k in ids if lo <= int(metrics[k]["positives"]) <= hi]
                    print(
                        "hits in candidate pool",
                        lo,
                        hi,
                        len(part),
                        {m: sum(int(data[k][m + "1"]) for k in part) for m in methods},
                    )
            for n in ("1", "9"):
                h = {m: np.array([int(data[k][m + n]) for k in ids]) for m in methods}
                print(n, {k: int(x.sum()) for k, x in h.items()})
                for m in methods[1:]:
                    x, y = h[m], h["base"]
                    print(m, sum(x > y), sum(x < y), difference(x, y, groups))
                if prefix == "single":
                    y = np.array([int(control[k]["small" + n]) for k in ids])
                    print("uniform", y.sum())
                    for m in methods[1:]:
                        x = h[m]
                        print(
                            m,
                            "vs uniform",
                            sum(x > y),
                            sum(x < y),
                            difference(x, y, groups),
                        )
                        if historical and n == "1":
                            mask = np.array(
                                [int(metrics[k]["positives"]) == 1 for k in ids]
                            )
                            print(
                                m,
                                "one hit vs uniform",
                                x[mask].sum(),
                                y[mask].sum(),
                                difference(x[mask], y[mask], np.asarray(groups)[mask]),
                            )
                if "large" in h:
                    previous = read(HERE / f"width_{panel}.csv", "case")
                    y = np.array([int(previous[k]["slow" + n]) for k in ids])
                    x = h["large"]
                    print(
                        "large vs slow",
                        sum(x > y),
                        sum(x < y),
                        difference(x, y, groups),
                    )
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
    pools = p.add_mutually_exclusive_group()
    pools.add_argument(
        "--single", action="store_true", help="Test one-hit training lists"
    )
    pools.add_argument(
        "--extra", action="store_true", help="Test extended training pools"
    )
    args = p.parse_args()
    names = ("single", "ranked") if args.single else args.extra
    if names and (args.spatial or args.checkpoints):
        p.error("Choose one experiment")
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
    if args.extra:
        config = (("base", "small", "large"), "extra")
    if args.single:
        config = (("base", *names), "single")
    if args.history:
        save(
            "history",
            history(
                *args.history,
                spatial=args.checkpoints,
                extra=names,
            ),
            *config,
        )
    if args.extension:
        save(
            "extension",
            extension(
                *args.extension,
                spatial=args.checkpoints,
                extra=names,
            ),
            *config,
        )
    check(*config)
