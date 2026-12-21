"""Replay paired first and shortlist hits for the independent verifier."""

import csv
import json
from pathlib import Path
import argparse
import numpy as np
from .check_panel import read, HERE, difference
from fixed_dock.gpu.portfolio import merge


def scale(x):
    return (x - x.mean()) / max(x.std(), 1e-6)


def historical(folder, validation):
    old = [
        json.loads((folder / f"validation-{s}.json").read_text())
        for s in (41, 113, 997)
    ]
    new = json.loads(validation.read_text())
    for k, v in new.items():
        a = np.mean([m[k]["scores"] for m in old], axis=0)
        b = np.asarray(v["scores"])
        rms = np.asarray(v["rms"])
        if any(m[k]["rms"] != v["rms"] or m[k]["protein"] != v["protein"] for m in old):
            raise ValueError(k)
        yield (
            k,
            [np.argsort(-s, kind="stable") for s in (a, b, scale(a) + scale(b))],
            rms < 2,
        )


def transfer(root, rows, weights):
    import torch
    from fixed_dock.gpu.verifier import Verifier, score_poses

    model = Verifier()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    torch.set_num_threads(2)
    for k, r in read(HERE / "partial.csv", "case").items():
        if not r["flags"]:
            yield k, [[]] * 3, np.array([], bool)
            continue
        with (
            np.load(rows / (k + ".npz")) as z,
            np.load(root / (k + ".npz")) as d,
            torch.inference_mode(),
        ):
            b = score_poses(model, z)
            original = d["scores"]
            orders = [
                merge(d["x"], *np.arange(27).reshape(3, 9), logits=score)
                for score in (original, b, original + 0.5 * scale(b))
            ]
            np.testing.assert_array_equal(orders[0], d["ix"])
        yield k, orders, np.array([f == "1" for f in r["flags"]])


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["case", *[m + str(n) for m in ("base", "verify", "blend") for n in (1, 9)]]
        )
        for k, orders, labels in rows:
            writer.writerow(
                [k, *[int(labels[ix[:n]].any()) for ix in orders for n in (1, 9)]]
            )


def check():
    for study in ("history", "extension"):
        history = study == "history"
        data = read(HERE / f"verifier_{study}.csv", "case")
        refs = read(
            HERE / ("contrast_history.csv" if history else "contrast_replay.csv"),
            "case",
        )
        keys = (
            refs.keys()
            if history
            else read(HERE / "extension_paired.csv", "case").keys()
        )
        if data.keys() != keys:
            raise ValueError("Mismatched cases")
        for r in data.values():
            for m in ("base", "verify", "blend"):
                if not 0 <= int(r[m + "1"]) <= int(r[m + "9"]) <= 1:
                    raise ValueError("Invalid hit flag")
        for panel in ("cross", "self"):
            ids = [k for k in data if k.startswith(panel + "-")]
            groups = [refs[k]["accession" if history else "cluster"] for k in ids]
            print(study, panel, len(ids))
            for n in ("1", "9"):
                base = np.array(
                    [int(refs[k][("network" if history else "mix") + n]) for k in ids]
                )
                for method in ("base", "verify", "blend"):
                    y = np.array([int(data[k][method + n]) for k in ids])
                    if method == "base":
                        np.testing.assert_array_equal(y, base)
                    else:
                        print(
                            n,
                            method,
                            sum(y),
                            sum(base),
                            sum(y > base),
                            sum(y < base),
                            difference(y, base, groups),
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", nargs=2, type=Path)
    p.add_argument("--extension", nargs=3, type=Path)
    args = p.parse_args()
    if args.history:
        save(HERE / "verifier_history.csv", historical(*args.history))
    if args.extension:
        save(HERE / "verifier_extension.csv", transfer(*args.extension))
    check()
