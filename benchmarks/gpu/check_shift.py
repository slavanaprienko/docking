"""Compare initial-state matched shift models on two frozen candidate panels."""

import argparse
from pathlib import Path
import csv
import json
import numpy as np
from .check_panel import HERE, read, difference
from .check_verifier import scale
from fixed_dock.gpu.portfolio import merge


def historical(weights, contest):
    old = [
        json.loads((contest / f"validation-{s}.json").read_text())
        for s in (41, 113, 997)
    ]
    new = [
        json.loads((weights / f"{name}.json").read_text())
        for name in ("plain", "shift")
    ]
    for k, r in old[0].items():
        if any(
            t[k]["rms"] != r["rms"] or t[k]["protein"] != r["protein"]
            for t in old + new
        ):
            raise ValueError(k)
        base = np.mean([t[k]["scores"] for t in old], axis=0)
        a, b = [np.asarray(t[k]["scores"]) for t in new]
        scores = [base, a, b, scale(base) + scale(a), scale(base) + scale(b)]
        if not np.isfinite(scores).all():
            raise ValueError(k)
        yield (
            k,
            np.asarray(r["rms"]) < 2,
            [np.argsort(-s, kind="stable") for s in scores],
        )


def extension(weights, poses, features, pockets):
    import torch
    from fixed_dock.gpu.shift import Shift, score

    torch.set_num_threads(2)
    models = []
    for name in ("plain", "shift"):
        m = Shift()
        m.load_state_dict(
            torch.load(weights / f"{name}.pt", map_location="cpu", weights_only=True)
        )
        models.append(m.eval())
    for k, r in read(HERE / "partial.csv", "case").items():
        if not r["flags"]:
            yield k, np.array([], bool), [[]] * 5
            continue
        with (
            np.load(poses / (k + ".npz")) as z,
            np.load(features / (k + ".npz")) as row,
        ):
            p = np.load(pockets / (k + ".npy"))
            a, b = [score(m, row, p) for m in models]
            base = z["scores"]
            scores = [base, a, b, base + 0.5 * scale(a), base + 0.5 * scale(b)]
            orders = [
                merge(z["x"], *np.arange(27).reshape(3, 9), logits=s) for s in scores
            ]
            np.testing.assert_array_equal(orders[0], z["ix"])
        yield k, np.array([c == "1" for c in r["flags"]]), orders


METHODS = ("base", "plain", "shift", "plain_mix", "shift_mix")


def save(name, rows):
    table = []
    for k, labels, orders in rows:
        table.append([k, *[int(labels[ix[:n]].any()) for ix in orders for n in (1, 9)]])
    with (HERE / f"shift_{name}.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case", *[m + n for m in METHODS for n in ("1", "9")]])
        w.writerows(table)


def check():
    for name in ("history", "extension"):
        history = name == "history"
        data = read(HERE / f"shift_{name}.csv", "case")
        refs = read(
            HERE / ("contrast_history.csv" if history else "contrast_replay.csv"),
            "case",
        )
        cases = refs if history else read(HERE / "extension_paired.csv", "case")
        if data.keys() != cases.keys():
            raise ValueError("Mismatched cases")
        for k, r in data.items():
            for m in METHODS:
                if not 0 <= int(r[m + "1"]) <= int(r[m + "9"]) <= 1:
                    raise ValueError(k)
            for n in ("1", "9"):
                if r["base" + n] != refs[k][("network" if history else "mix") + n]:
                    raise ValueError(k)
        for panel in ("cross", "self"):
            ids = [k for k in data if k.startswith(panel + "-")]
            groups = [refs[k]["accession" if history else "cluster"] for k in ids]
            print(name, panel, len(ids))
            for n in ("1", "9"):
                h = {m: np.array([int(data[k][m + n]) for k in ids]) for m in METHODS}
                print(n, {k: int(v.sum()) for k, v in h.items()})
                delta = h["shift"] - h["plain"]
                per_group = np.array(
                    [delta[np.array(groups) == g].mean() for g in sorted(set(groups))]
                )
                print(
                    "group wins/losses and mean points",
                    sum(per_group > 0),
                    sum(per_group < 0),
                    round(100 * per_group.mean(), 2),
                )
                for m, b in (
                    ("shift", "plain"),
                    ("shift", "base"),
                    ("shift_mix", "base"),
                    ("shift_mix", "plain_mix"),
                ):
                    x, y = h[m], h[b]
                    print(m, b, sum(x > y), sum(x < y), difference(x, y, groups))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", nargs=2, type=Path)
    p.add_argument("--extension", nargs=4, type=Path)
    args = p.parse_args()
    if args.history:
        save("history", historical(*args.history))
    if args.extension:
        save("extension", extension(*args.extension))
    check()
